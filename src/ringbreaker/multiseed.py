"""Multi-seed runs and confidence intervals for the headline comparison.

`run_lgbm_seeds` re-trains B1 and B2 (and re-tunes ring mining on B2) for several seeds and saves
each model's validation/test predictions. `aggregate` combines those with the GNN / hybrid
predictions written by `ringbreaker gnn --seed` into seed spreads, block-bootstrap intervals and
paired differences. All thresholds are chosen on validation per model and seed, as everywhere else.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from .baselines import _matrix, fmt_vocab, train_lgbm
from .data import assign_split, temporal_split
from .evaluate import best_f1_threshold, evaluate
from .features import B1_FEATURES, B2_FEATURES
from .ring_run import tune
from .rings import EDGE_COLS, mine_rings
from .stats import Ranked, block_ids, bootstrap, prf, seed_summary

LGBM_MODELS = {"B1_lgbm_velocity": B1_FEATURES, "B2_lgbm_graph": B2_FEATURES}


def run_lgbm_seeds(features_parquet: str, out_dir: str, seeds: list[int]) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cols = EDGE_COLS + [c for c in dict.fromkeys(B1_FEATURES + B2_FEATURES) if c not in EDGE_COLS]
    feats = pl.read_parquet(features_parquet, columns=cols)
    feats = assign_split(feats, temporal_split(feats))
    train, val, test = (feats.filter(pl.col("split") == s) for s in ("train", "val", "test"))
    del feats
    vocab = fmt_vocab(train)
    y_val, y_test = val["label"].to_numpy(), test["label"].to_numpy()
    edges_val, edges_test = val.select(EDGE_COLS), test.select(EDGE_COLS)
    for seed in seeds:
        for name, fcols in LGBM_MODELS.items():
            path = out / f"{name}_s{seed}.pred.npz"
            if path.exists():
                continue
            model = train_lgbm(train, val, fcols, vocab, seed=seed)
            p_val = model.predict(_matrix(val, fcols, vocab), num_iteration=model.best_iteration)
            p_test = model.predict(_matrix(test, fcols, vocab), num_iteration=model.best_iteration)
            thr = best_f1_threshold(y_val, p_val)
            extra = {}
            if name == "B2_lgbm_graph":  # ring mining re-tuned on this seed's validation scores
                params, _ = tune(edges_val.with_columns(score=pl.Series(p_val, dtype=pl.Float32)), thr)
                mined, _ = mine_rings(edges_test.with_columns(score=pl.Series(p_test, dtype=pl.Float32)), params)
                extra = {"ring_flag": mined["ring_id"].to_numpy() >= 0,
                         "ring_params": np.array([params.edge_threshold, params.delta_h, params.min_edges])}
            np.savez_compressed(path, p_val=p_val.astype(np.float32), p_test=p_test.astype(np.float32),
                                threshold=thr, best_iteration=model.best_iteration, **extra)
            r = evaluate(y_test, p_test, thr)
            print(f"seed {seed} {name}: PR-AUC {r['pr_auc']:.4f} F1 {r['f1']:.4f}"
                  + (f"  rings F1 {prf(y_test, extra['ring_flag'], np.ones(len(y_test)))[2]:.4f}" if extra else ""), flush=True)
            del model


def _load_preds(spec: dict[str, list[Path]]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for name, paths in spec.items():
        out[name] = []
        for p in paths:
            if p.exists():
                z = np.load(p)
                out[name].append({k: z[k] for k in z.files})
    return out


def aggregate(features_parquet: str, lgbm_dir: str, gnn_dirs: list[str], seeds: list[int], out_json: str,
              n_boot: int = 1000, block_hours: float = 6.0, tail_from: str = "2022-09-11") -> dict:
    lab = pl.read_parquet(features_parquet, columns=["ts", "label"])
    lab = assign_split(lab, temporal_split(lab))
    test = lab.filter(pl.col("split") == "test")
    y = test["label"].to_numpy()
    blocks = block_ids(test["ts"].dt.epoch("s").to_numpy(), block_hours)
    from datetime import datetime

    tail = (test["ts"] >= datetime.fromisoformat(tail_from)).to_numpy()

    spec = {name: [Path(lgbm_dir) / f"{name}_s{s}.pred.npz" for s in seeds] for name in LGBM_MODELS}
    for name in ("M1_causal_temporal_gnn", "M2c_hybrid_score_pct", "M2a_hybrid_score_pcs", "M2b_hybrid_score"):
        spec[name] = [Path(d) / f"{name}.pred.npz" for d in gnn_dirs]
    preds = _load_preds(spec)

    models: dict[str, list[dict]] = {}
    per_seed: dict[str, dict] = {}
    for name, ps in preds.items():
        if not ps:
            continue
        models[name] = [{"score": p["p_test"], "flagged": p["p_test"] >= float(p["threshold"])} for p in ps]
    # rings on B2: same scores, flagged = in a ring
    if preds["B2_lgbm_graph"] and "ring_flag" in preds["B2_lgbm_graph"][0]:
        models["B2+rings"] = [{"score": None, "flagged": p["ring_flag"].astype(bool)} for p in preds["B2_lgbm_graph"]]

    one = np.ones(len(y))
    for name, ms in models.items():
        rows = []
        for m in ms:
            score = m["score"]
            ap = Ranked(y, score).ap(one) if score is not None else float("nan")
            p, r, f1 = prf(y, m["flagged"], one)
            pt, rt, ft = prf(y[tail], m["flagged"][tail], one[tail])
            pb, rb, fb = prf(y[~tail], m["flagged"][~tail], one[~tail])
            rows.append({"pr_auc": ap, "precision": p, "recall": r, "f1": f1, "f1_busy": fb, "f1_tail": ft,
                         "precision_busy": pb, "precision_tail": pt})
        per_seed[name] = {k: seed_summary([r[k] for r in rows]) for k in rows[0] if not np.isnan(rows[0][k])}
        per_seed[name]["per_seed_f1"] = [round(r["f1"], 4) for r in rows]

    pairs = [("B2_lgbm_graph", "B1_lgbm_velocity"), ("M1_causal_temporal_gnn", "B2_lgbm_graph"),
             ("M2c_hybrid_score_pct", "B2_lgbm_graph"), ("B2+rings", "B2_lgbm_graph")]
    pairs = [(a, b) for a, b in pairs if a in models and b in models]
    boot = bootstrap(y, blocks, models, pairs, n_boot=n_boot,
                     metrics=("pr_auc", "f1", "precision", "recall"))
    report = {
        "test_rows": int(len(y)), "test_positives": int(y.sum()), "seeds": {"lgbm": seeds, "gnn_dirs": gnn_dirs},
        "bootstrap": {"block_hours": block_hours, **boot},
        "seed_spread": per_seed,
        "test_period": {"tail_from": tail_from, "tail_rows": int(tail.sum()), "tail_positives": int(y[tail].sum()),
                        "busy_rows": int((~tail).sum()), "busy_positives": int(y[~tail].sum())},
    }
    Path(out_json).write_text(json.dumps(report, indent=2))
    return report
