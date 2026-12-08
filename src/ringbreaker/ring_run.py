"""End-to-end ring pipeline: tune on validation, report on test, write investigator case files."""

from __future__ import annotations

import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from .baselines import _matrix
from .explain import contributions, top_reasons
from .rings import (RingParams, describe_ring, evaluate_ops, evaluate_rings, mine_rings, score_splits,
                    shape_confusion)

GRID_EDGE = (0.01, 0.03, 0.1)  # plus the alert threshold itself
GRID_DELTA_H = (6, 24, 72)
GRID_MIN_EDGES = (2, 3)


def tune(val: pl.DataFrame, alert_thr: float) -> tuple[RingParams, list[dict]]:
    """Pick ring parameters by edge-level F1 on validation (ties: fewer rings = less review work)."""
    rows = []
    for te, d, me in itertools.product(GRID_EDGE + (alert_thr,), GRID_DELTA_H, GRID_MIN_EDGES):
        if te > alert_thr:
            continue
        r = evaluate_rings(val, RingParams(te, d, me, alert_thr))
        rows.append({"edge_threshold": te, "delta_h": d, "min_edges": me, "f1": r["rings"]["f1"],
                     "precision": r["rings"]["precision"], "recall": r["rings"]["recall"], "n_rings": r["n_rings"]})
    best = max(rows, key=lambda x: (round(x["f1"], 3), -x["n_rings"]))
    return RingParams(best["edge_threshold"], best["delta_h"], best["min_edges"], alert_thr), rows


def build_cases(mined: pl.DataFrame, features_parquet: str, model_dir: str, name: str, top: int) -> tuple[list[dict], dict]:
    """Case files for the `top` rings: shape, nodes, edges, and TreeSHAP reasons per edge."""
    meta = json.loads((Path(model_dir) / f"{name}.meta.json").read_text())
    booster = lgb.Booster(model_file=str(Path(model_dir) / f"{name}.txt"))
    names, vocab = meta["features"], meta["fmt_vocab"]
    rings = mined.filter(pl.col("ring_id") >= 0)
    desc = {int(rid): describe_ring(g) for rid, g in rings.partition_by("ring_id", as_dict=True, maintain_order=True).items()
            for rid in [rid[0]]}
    ranked = sorted(desc, key=lambda r: -desc[r]["top3_score"])
    keep = ranked[:top]
    sel = rings.filter(pl.col("ring_id").is_in(keep))
    feats = (pl.scan_parquet(features_parquet).filter(pl.col("txn_id").is_in(sel["txn_id"].implode()))
             .select(["txn_id"] + [c for c in names if c != "txn_id"]).collect())
    sel = sel.join(feats.select(["txn_id"] + names), on="txn_id", how="left", suffix="_f").sort("ring_id", "ts")
    X = _matrix(sel, names, vocab)
    C = contributions(booster, X)
    cases = []
    pos = {t: i for i, t in enumerate(sel["txn_id"].to_list())}
    for rid in keep:
        g = sel.filter(pl.col("ring_id") == rid)
        edges = []
        for row in g.iter_rows(named=True):
            i = pos[row["txn_id"]]
            edges.append({"txn_id": int(row["txn_id"]), "ts": row["ts"].isoformat(), "src": int(row["src"]),
                          "dst": int(row["dst"]), "amount": round(float(row["amount"]), 2),
                          "score": round(float(row["score"]), 4), "label": int(row["label"]),
                          "reasons": top_reasons(C[i], X[i], names, vocab)})
        out_amt: dict[int, float] = {}
        in_amt: dict[int, float] = {}
        for e in edges:
            out_amt[e["src"]] = out_amt.get(e["src"], 0) + e["amount"]
            in_amt[e["dst"]] = in_amt.get(e["dst"], 0) + e["amount"]
        nodes = []
        for a in sorted(set(out_amt) | set(in_amt)):
            role = "relay" if a in out_amt and a in in_amt else ("source" if a in out_amt else "sink")
            nodes.append({"id": a, "role": role, "sent": round(out_amt.get(a, 0), 2), "received": round(in_amt.get(a, 0), 2)})
        cases.append({"id": rid, **desc[rid], "edges": edges, "nodes": nodes})
    return cases, {r: d["shape"] for r, d in desc.items()}


def run(features_parquet: str, model_dir: str, out_dir: str, dataset: str, ops_csv: str | None = None,
        name: str = "B2_lgbm_graph", top: int = 300, report_dir: str = "reports") -> dict:
    meta = json.loads((Path(model_dir) / f"{name}.meta.json").read_text())
    thr = float(meta["threshold"])
    df = score_splits(features_parquet, model_dir, name)
    val, test = df.filter(pl.col("split") == "val"), df.filter(pl.col("split") == "test")
    params, grid = tune(val, thr)
    res = evaluate_rings(test, params)
    mined, _ = mine_rings(test, params)
    cases, shapes = build_cases(mined, features_parquet, model_dir, name, top)
    report: dict = {
        "dataset": dataset, "model": name, "alert_threshold": thr,
        "params": {"edge_threshold": params.edge_threshold, "delta_h": params.delta_h, "min_edges": params.min_edges},
        "tuning": "edge-level F1 of ring-flagged transactions on the validation split",
        "test": res,
        "review_workload": {"alerts": int((test["score"] >= thr).sum()), "rings": res["n_rings"]},
        "shapes": {k: sum(1 for v in shapes.values() if v == k) for k in sorted(set(shapes.values()))},
        "grid_top5": sorted(grid, key=lambda x: -x["f1"])[:5],
    }
    if ops_csv:
        ops = pl.read_csv(ops_csv)
        report["operations"] = evaluate_ops(mined, ops, thr)
        report["shape_confusion"] = shape_confusion(mined, ops, shapes)
    Path(report_dir).mkdir(parents=True, exist_ok=True)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(report_dir) / f"rings_{dataset}.json").write_text(json.dumps(report, indent=2))
    (Path(out_dir) / f"{dataset}.cases.json").write_text(json.dumps({
        "dataset": dataset, "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "params": report["params"], "alert_threshold": thr, "summary": {k: report[k] for k in ("test", "review_workload", "shapes")},
        "rings": cases}))
    return report
