"""Milestone 2: train the causal temporal GNN, then the hybrid (GNN score/embedding -> LightGBM).

Hybrid stacking without leakage
-------------------------------
A GNN scored on its own training edges looks better than it is, and LightGBM would learn to
over-trust it. So training-set GNN outputs are produced *out of fold*: the training period is
cut into two time blocks, and a GNN trained on one block scores the other. Validation and test
use the GNN trained on the full training period. (OOF models see half the data, so their scores
are weaker than the test-time model's: the usual, conservative stacking trade-off.)

Resumable stages
----------------
Every stage writes its output to `<out>/gnn_artifacts/` and is skipped if that file exists:
    main.pt + main_info.json      GNN trained on the full training period
    main_val.npz, main_test.npz   its scores and embeddings
    oof_0.npz, oof_1.npz          out-of-fold scores/embeddings for the two training blocks
The hybrid stage runs after the graph is freed, so the GNN and LightGBM never share memory.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from .baselines import LGB_PARAMS, _matrix, _top_importance, fmt_vocab
from .data import assign_split, load_transactions, temporal_split
from .evaluate import best_f1_threshold, evaluate
from .features import B2_FEATURES
from .gnn import CausalTemporalGNN, TrainConfig, build_graph, predict, train_gnn

N_EMB = 8  # embedding dims passed to the hybrid (first principal components)


def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _save_outputs(path: Path, s: np.ndarray, z: np.ndarray) -> None:
    np.savez(path, s=s.astype(np.float32), z=z.astype(np.float16))


def _load_outputs(path: Path) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(path)
    return d["s"], d["z"].astype(np.float32)


def gnn_stages(raw_csv: Path, art: Path, cfg: TrainConfig, hybrid: bool) -> dict:
    """Train/score everything that needs the graph; returns timing info."""
    needed = [art / "main_val.npz", art / "main_test.npz"] + ([art / "oof_0.npz", art / "oof_1.npz"] if hybrid else [])
    if all(p.exists() for p in needed):
        _log("all GNN outputs cached; skipping graph stages")
        return {}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log(f"device {dev}")
    txns = load_transactions(raw_csv)
    txns = assign_split(txns, temporal_split(txns))
    g = build_graph(txns, dev)
    split = txns["split"].to_numpy()
    eids = {s: torch.as_tensor(np.flatnonzero(split == s), device=dev) for s in ("train", "val", "test")}
    del txns
    gc.collect()
    info: dict = {}

    if (art / "main.pt").exists():
        model = CausalTemporalGNN(g.edge_x.shape[1], g.n_fmt, cfg.hidden, cfg.k1, cfg.k2).to(dev)
        model.load_state_dict(torch.load(art / "main.pt", map_location=dev))
        _log("loaded main GNN")
    else:
        t0 = time.perf_counter()
        model, train_info = train_gnn(g, eids["train"], eids["val"], cfg, log=_log)
        train_info["train_s"] = time.perf_counter() - t0
        torch.save(model.state_dict(), art / "main.pt")
        (art / "main_info.json").write_text(json.dumps(train_info, indent=2, default=float))

    for s in ("val", "test"):
        path = art / f"main_{s}.npz"
        if not path.exists():
            t0 = time.perf_counter()
            score, z = predict(model, g, eids[s], return_embedding=True)
            info[f"predict_{s}_us_per_txn"] = (time.perf_counter() - t0) / len(score) * 1e6
            _save_outputs(path, score, z)
            _log(f"scored {s}")

    if hybrid:
        tr = eids["train"]
        half = len(tr) // 2  # edges are time-ordered, so this is a time cut
        blocks = [tr[:half], tr[half:]]
        for i, (fit, score_eids) in enumerate(((blocks[1], blocks[0]), (blocks[0], blocks[1]))):
            path = art / f"oof_{i}.npz"
            if path.exists():
                continue
            _log(f"OOF fold {i}: fit {len(fit):,} edges, score {len(score_eids):,}")
            m, fold_info = train_gnn(g, fit, eids["val"], cfg, log=_log)
            score, z = predict(m, g, score_eids, return_embedding=True)
            _save_outputs(path, score, z)
            (art / f"oof_{i}_info.json").write_text(json.dumps(fold_info, indent=2, default=float))
            del m
    return info


def _percentile(s: np.ndarray, ref: np.ndarray) -> np.ndarray:
    ref = np.sort(ref)
    return (np.searchsorted(ref, s, side="right") / len(ref)).astype(np.float32)


HYBRID_VARIANTS = {
    # name: (score transform, use embedding PCs)
    "M2a_hybrid_score_pcs": ("raw", True),
    "M2b_hybrid_score": ("raw", False),
    "M2c_hybrid_score_pct": ("pct", False),
}


def hybrid_stage(raw_csv: Path, art: Path, cache_dir: Path, out_dir: Path, seed: int | None = None) -> dict:
    """Stack GNN outputs onto the B2 features, in three variants.

    Lesson learned (M2a): embedding PCs are NOT comparable across the three GNNs (two OOF
    models for train, the main model for val/test), since each network's latent space is
    arbitrary, so the trees learn train-period patterns that mean nothing at test time.
    Raw scores also shift (OOF models are weaker). M2c maps every model's score to a percentile
    of that model's own reference distribution (its scored block; for the main model, the
    validation period), putting all scores on one scale. Test uses the validation reference,
    so it is servable.
    """
    import lightgbm as lgb

    s_tr0, z_tr0 = _load_outputs(art / "oof_0.npz")
    s_tr1, z_tr1 = _load_outputs(art / "oof_1.npz")
    s_tr, z_tr = np.concatenate([s_tr0, s_tr1]), np.concatenate([z_tr0, z_tr1])
    del z_tr0, z_tr1
    s_val, z_val = _load_outputs(art / "main_val.npz")
    s_test, z_test = _load_outputs(art / "main_test.npz")
    pct = {"train": np.concatenate([_percentile(s_tr0, s_tr0), _percentile(s_tr1, s_tr1)]),
           "val": _percentile(s_val, s_val), "test": _percentile(s_test, s_val)}

    mu = z_tr.mean(0)
    sample = z_tr[np.random.default_rng(0).choice(len(z_tr), min(200_000, len(z_tr)), replace=False)] - mu
    proj = np.linalg.svd(sample, full_matrices=False)[2][:N_EMB].T

    feats = pl.read_parquet(cache_dir / f"{raw_csv.stem}.features.parquet",
                            columns=["txn_id", "ts", "label"] + B2_FEATURES)
    feats = assign_split(feats, temporal_split(feats))

    def with_gnn(df: pl.DataFrame, split: str, s: np.ndarray, z: np.ndarray) -> pl.DataFrame:
        pcs = ((z - mu) @ proj).astype(np.float32)
        return df.with_columns(gnn_score=pl.Series(s.astype(np.float32)), gnn_score_pct=pl.Series(pct[split]),
                               **{f"gnn_pc{j}": pl.Series(pcs[:, j]) for j in range(N_EMB)})

    parts = {"train": with_gnn(feats.filter(pl.col("split") == "train"), "train", s_tr, z_tr),
             "val": with_gnn(feats.filter(pl.col("split") == "val"), "val", s_val, z_val),
             "test": with_gnn(feats.filter(pl.col("split") == "test"), "test", s_test, z_test)}
    del feats, z_tr, z_val, z_test
    gc.collect()

    results = {}
    y_val, y_test = parts["val"]["label"].to_numpy(), parts["test"]["label"].to_numpy()
    results["M1_causal_temporal_gnn"] = evaluate(y_test, s_test, best_f1_threshold(y_val, s_val))
    np.savez_compressed(out_dir / "M1_causal_temporal_gnn.pred.npz", p_val=s_val.astype(np.float32),
                        p_test=s_test.astype(np.float32), threshold=best_f1_threshold(y_val, s_val))
    vocab = fmt_vocab(parts["train"])

    for name, (transform, use_pcs) in HYBRID_VARIANTS.items():
        cols = B2_FEATURES + (["gnn_score"] if transform == "raw" else ["gnn_score_pct"])
        cols += [f"gnn_pc{j}" for j in range(N_EMB)] if use_pcs else []
        _log(f"training {name}")
        dtrain = lgb.Dataset(_matrix(parts["train"], cols, vocab), label=parts["train"]["label"].to_numpy(),
                             feature_name=cols, categorical_feature=[cols.index("fmt")])
        dval = lgb.Dataset(_matrix(parts["val"], cols, vocab), label=y_val, reference=dtrain)
        booster = lgb.train({**LGB_PARAMS, **({} if seed is None else {"seed": seed})}, dtrain, 2000, valid_sets=[dval],
                            callbacks=[lgb.early_stopping(100, verbose=False)])
        p_val = booster.predict(_matrix(parts["val"], cols, vocab), num_iteration=booster.best_iteration)
        p_test = booster.predict(_matrix(parts["test"], cols, vocab), num_iteration=booster.best_iteration)
        threshold = best_f1_threshold(y_val, p_val)
        res = evaluate(y_test, p_test, threshold)
        res["best_iteration"] = booster.best_iteration
        res["top_features"] = _top_importance(booster)
        results[name] = res
        np.savez_compressed(out_dir / f"{name}.pred.npz", p_val=p_val.astype(np.float32),
                            p_test=p_test.astype(np.float32), threshold=threshold)  # for bootstrap CIs
        _log(f"{name}: test F1 {res['f1']:.4f}  PR-AUC {res['pr_auc']:.4f}")
        booster.save_model(str(out_dir / f"{name}.txt"), num_iteration=booster.best_iteration)
        (out_dir / f"{name}.meta.json").write_text(json.dumps(
            {"features": cols, "fmt_vocab": vocab, "threshold": threshold, "dataset": raw_csv.name}, indent=2))
    return results


def run_gnn(raw_csv: str | Path, out_dir: str | Path, cache_dir: str | Path, cfg: TrainConfig | None = None,
            hybrid: bool = True) -> dict:
    cfg = cfg or TrainConfig()
    raw_csv, out_dir, cache_dir = Path(raw_csv), Path(out_dir), Path(cache_dir)
    art = out_dir / "gnn_artifacts"
    art.mkdir(parents=True, exist_ok=True)
    report: dict = {"dataset": raw_csv.name, "config": cfg.__dict__}
    report["timings"] = gnn_stages(raw_csv, art, cfg, hybrid)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if hybrid:
        report["results"] = hybrid_stage(raw_csv, art, cache_dir, out_dir, cfg.seed)
    else:
        s_val, _ = _load_outputs(art / "main_val.npz")
        s_test, _ = _load_outputs(art / "main_test.npz")
        lab = pl.read_parquet(cache_dir / f"{raw_csv.stem}.features.parquet", columns=["ts", "label"])
        lab = assign_split(lab, temporal_split(lab))
        y = {s: lab.filter(pl.col("split") == s)["label"].to_numpy() for s in ("val", "test")}
        report["results"] = {"M1_causal_temporal_gnn": evaluate(y["test"], s_test, best_f1_threshold(y["val"], s_val))}
        np.savez_compressed(out_dir / "M1_causal_temporal_gnn.pred.npz", p_val=s_val.astype(np.float32),
                            p_test=s_test.astype(np.float32), threshold=best_f1_threshold(y["val"], s_val))
    for f in ("main_info.json", "oof_0_info.json", "oof_1_info.json"):
        if (art / f).exists():
            report[f.removesuffix(".json")] = json.loads((art / f).read_text())
    (out_dir / f"{raw_csv.stem}.gnn.json").write_text(json.dumps(report, indent=2, default=float))
    _log(f"results: { {k: round(v['f1'], 4) for k, v in report['results'].items()} }")
    return report
