"""Milestone 1: train and compare B0 (rules), B1 (LightGBM, own-role velocity) and
B2 (LightGBM + graph/relational features) on a strict temporal split."""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from .data import assign_split, load_transactions, temporal_split
from .evaluate import best_f1_threshold, evaluate
from .features import B1_FEATURES, B2_FEATURES, build_features
from .rules import fit_rule_thresholds, rule_score

LGB_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "metric": "average_precision",
    "verbosity": -1,
    "seed": 7,
    "deterministic": True,
    "num_threads": 0,
}


def fmt_vocab(train: pl.DataFrame) -> list[str]:
    """Explicit, persisted code for the payment format. Never use polars' internal category ids
    as model inputs: they depend on process history and would silently change at serving time."""
    return sorted(train["fmt"].cast(pl.Utf8).unique().to_list())


def _matrix(df: pl.DataFrame, cols: list[str], vocab: list[str]) -> np.ndarray:
    """float32 feature matrix; `fmt` becomes its index in `vocab` (unseen formats -> len(vocab))."""
    codes = {v: float(i) for i, v in enumerate(vocab)}
    return df.select(
        [pl.col(c).cast(pl.Utf8).replace_strict(codes, default=float(len(vocab)), return_dtype=pl.Float32)
         if c == "fmt" else pl.col(c).cast(pl.Float32) for c in cols]
    ).to_numpy()


def train_lgbm(train: pl.DataFrame, val: pl.DataFrame, cols: list[str], vocab: list[str],
               seed: int | None = None) -> lgb.Booster:
    cat = [cols.index("fmt")] if "fmt" in cols else []
    dtrain = lgb.Dataset(_matrix(train, cols, vocab), label=train["label"].to_numpy(), feature_name=cols,
                         categorical_feature=cat)
    dval = lgb.Dataset(_matrix(val, cols, vocab), label=val["label"].to_numpy(), reference=dtrain)
    return lgb.train(
        {**LGB_PARAMS, **({} if seed is None else {"seed": seed})}, dtrain, num_boost_round=2000, valid_sets=[dval],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )


def _top_importance(model: lgb.Booster, n: int = 12) -> list[tuple[str, float]]:
    gain = model.feature_importance("gain")
    order = np.argsort(-gain)[:n]
    total = gain.sum() or 1.0
    return [(model.feature_name()[i], round(float(gain[i] / total), 4)) for i in order]


def run_baselines(raw_csv: str | Path, out_dir: str | Path, cache_dir: str | Path | None = None) -> dict:
    raw_csv, out_dir = Path(raw_csv), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    cache = Path(cache_dir) / f"{raw_csv.stem}.features.parquet" if cache_dir else None
    if cache and cache.exists():
        feats = pl.read_parquet(cache)
    else:
        feats = build_features(load_transactions(raw_csv))
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            feats.write_parquet(cache)
    timings["features_s"] = time.perf_counter() - t0

    feats = assign_split(feats, temporal_split(feats))
    train, val, test = (feats.filter(pl.col("split") == s) for s in ("train", "val", "test"))
    y_val, y_test = val["label"].to_numpy(), test["label"].to_numpy()

    results: dict[str, dict] = {}

    # B0 rules: thresholds from train percentiles, alert cut-off chosen on val like the models
    thresholds = fit_rule_thresholds(train)
    s_val, s_test = rule_score(val, thresholds), rule_score(test, thresholds)
    results["B0_rules"] = evaluate(y_test, s_test, best_f1_threshold(y_val, s_val))

    vocab = fmt_vocab(train)
    for name, cols in (("B1_lgbm_velocity", B1_FEATURES), ("B2_lgbm_graph", B2_FEATURES)):
        t0 = time.perf_counter()
        model = train_lgbm(train, val, cols, vocab)
        timings[f"{name}_train_s"] = time.perf_counter() - t0
        p_val = model.predict(_matrix(val, cols, vocab), num_iteration=model.best_iteration)
        t0 = time.perf_counter()
        p_test = model.predict(_matrix(test, cols, vocab), num_iteration=model.best_iteration)
        timings[f"{name}_predict_us_per_txn"] = (time.perf_counter() - t0) / len(test) * 1e6
        threshold = best_f1_threshold(y_val, p_val)
        res = evaluate(y_test, p_test, threshold)
        res["best_iteration"] = model.best_iteration
        res["n_features"] = len(cols)
        res["top_features"] = _top_importance(model)
        results[name] = res
        model.save_model(str(out_dir / f"{name}.txt"), num_iteration=model.best_iteration)
        # everything a server needs to reproduce inputs and decisions
        (out_dir / f"{name}.meta.json").write_text(json.dumps(
            {"features": cols, "fmt_vocab": vocab, "threshold": threshold, "dataset": raw_csv.name}, indent=2))

    report = {
        "dataset": raw_csv.name,
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "laundering_rate": {s: float(d["label"].mean()) for s, d in (("train", train), ("val", val), ("test", test))},
        "rule_thresholds": thresholds,
        "results": results,
        "timings": timings,
    }
    (out_dir / f"{raw_csv.stem}.baselines.json").write_text(json.dumps(report, indent=2))
    (out_dir / f"{raw_csv.stem}.baselines.md").write_text(to_markdown(report))
    return report


def to_markdown(report: dict) -> str:
    lines = [
        f"### Baselines on `{report['dataset']}`",
        "",
        f"Rows train/val/test: {report['rows']['train']:,} / {report['rows']['val']:,} / {report['rows']['test']:,}  ·  "
        f"test laundering rate {report['laundering_rate']['test']:.3%}",
        "",
        "| Model | PR-AUC | Minority F1 | Precision | Recall | Precision@k | ROC-AUC | Alerts |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in report["results"].items():
        lines.append(
            f"| {name} | {r['pr_auc']:.3f} | {r['f1']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | "
            f"{r['precision_at_k']:.3f} | {r['roc_auc']:.3f} | {r['alerts']:,} |"
        )
    lines += ["", "Threshold for F1/precision/recall chosen on validation, applied unchanged to test. "
              "k = number of test positives."]
    return "\n".join(lines) + "\n"
