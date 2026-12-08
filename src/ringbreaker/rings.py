"""Ring mining: from per-transaction scores to laundering *operations*.

A transaction score says "this payment looks like laundering". An investigator needs the whole
operation: who funded it, how the money was split, where it ended. This module groups
suspicious transactions into candidate rings and describes their shape.

Grouping rule (temporal edge components): two suspicious transactions are linked if they share
an account and happened within `delta` of each other. Plain connected components would merge
unrelated activity through any busy account over months; the time gap keeps operations apart.
A ring is a linked group with at least one alert (score >= alert threshold) and at least
`min_edges` transactions. Weaker neighbours (score >= edge threshold) are pulled in because mule
chains usually contain hops that look unremarkable on their own.

Everything is vectorised or bounded: linking is a sort plus scipy connected components, and the
cycle search has a hard node budget per ring so one dense component cannot stall the run.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .baselines import _matrix
from .data import assign_split, temporal_split

EDGE_COLS = ["txn_id", "ts", "src", "dst", "amount", "label"]


@dataclass(frozen=True)
class RingParams:
    edge_threshold: float  # include a transaction in ring candidates at this score or above
    delta_h: float  # max gap between two linked transactions sharing an account
    min_edges: int = 3
    alert_threshold: float = 0.5  # a ring needs at least one transaction at this score or above


def score_splits(features_parquet: str, model_dir: str, name: str = "B2_lgbm_graph",
                 splits: tuple[str, ...] = ("val", "test")) -> pl.DataFrame:
    """Score every transaction of the chosen splits with the saved LightGBM model."""
    import json
    from pathlib import Path

    meta = json.loads((Path(model_dir) / f"{name}.meta.json").read_text())
    booster = lgb.Booster(model_file=str(Path(model_dir) / f"{name}.txt"))
    lf = pl.scan_parquet(features_parquet)
    ts = lf.select("ts").collect()["ts"]
    split = temporal_split(ts.to_frame())
    first = split.train_end if "val" in splits else split.val_end
    df = lf.filter(pl.col("ts") >= first).select(EDGE_COLS + [c for c in meta["features"] if c not in EDGE_COLS]).collect()
    df = assign_split(df, split).filter(pl.col("split").is_in(list(splits)))
    X = _matrix(df, meta["features"], meta["fmt_vocab"])
    score = booster.predict(X, num_threads=4)
    return df.select(EDGE_COLS + ["split"]).with_columns(score=pl.Series(score, dtype=pl.Float32))


def link_edges(src: np.ndarray, dst: np.ndarray, t: np.ndarray, delta_s: float) -> np.ndarray:
    """Component id per edge; edges are linked when they share an account within `delta_s`."""
    n = len(src)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    acct = np.concatenate([src, dst])
    idx = np.concatenate([np.arange(n), np.arange(n)])
    tt = np.concatenate([t, t])
    order = np.lexsort((tt, acct))
    acct, idx, tt = acct[order], idx[order], tt[order]
    same = (acct[1:] == acct[:-1]) & ((tt[1:] - tt[:-1]) <= delta_s)
    a, b = idx[:-1][same], idx[1:][same]
    g = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def mine_rings(edges: pl.DataFrame, p: RingParams) -> tuple[pl.DataFrame, np.ndarray]:
    """Return (edges with ring_id, -1 = in no ring) for `edges` having columns EDGE_COLS + score."""
    cand = edges.with_row_index("row").filter(pl.col("score") >= p.edge_threshold)
    if cand.height == 0:
        return edges.with_columns(ring_id=pl.lit(-1, dtype=pl.Int64)), np.empty(0)
    t = cand["ts"].dt.epoch("s").to_numpy()
    comp = link_edges(cand["src"].to_numpy(), cand["dst"].to_numpy(), t, p.delta_h * 3600)
    c = cand.with_columns(comp=pl.Series(comp)).with_columns(
        n=pl.len().over("comp"), seeds=(pl.col("score") >= p.alert_threshold).sum().over("comp"))
    c = c.filter((pl.col("n") >= p.min_edges) & (pl.col("seeds") >= 1))
    # dense, stable ring ids ordered by first appearance
    ids = c["comp"].unique(maintain_order=True)
    remap = pl.DataFrame({"comp": ids, "ring_id": np.arange(len(ids), dtype=np.int64)})
    c = c.join(remap, on="comp").select(["row", "ring_id"])
    out = edges.with_row_index("row").join(c, on="row", how="left").with_columns(
        pl.col("ring_id").fill_null(-1)).drop("row")
    return out, ids.to_numpy()


# --------------------------------------------------------------------------- ring description
def _temporal_cycles(src, dst, t, max_len: int = 6, budget: int = 20_000, keep: int = 3) -> list[list[int]]:
    """Time-respecting cycles: account sequences a->b->...->a with non-decreasing timestamps.

    DFS from every edge looking for a path back to its source, depth <= max_len, over edges in
    time order. `budget` caps total node expansions per ring. Returns up to `keep` shortest cycles.
    """
    order = np.argsort(t, kind="stable")
    src, dst, t = src[order], dst[order], t[order]
    out_edges: dict[int, list[int]] = {}
    for i, u in enumerate(src):
        out_edges.setdefault(int(u), []).append(i)
    found: list[list[int]] = []
    seen: set[tuple] = set()
    spent = 0
    for e in range(len(src)):
        start = int(src[e])
        stack = [(e, [start, int(dst[e])])]
        while stack and spent < budget:
            last, path = stack.pop()
            spent += 1
            for nxt in out_edges.get(path[-1], ()):
                if nxt <= last or t[nxt] < t[last]:
                    continue
                v = int(dst[nxt])
                if v == start and len(path) >= 2:
                    key = tuple(sorted(path))
                    if key not in seen:
                        seen.add(key)
                        found.append(path[:])
                elif v not in path and len(path) < max_len:
                    stack.append((nxt, path + [v]))
        if spent >= budget:
            break
    found.sort(key=len)
    return found[:keep]


def describe_ring(g: pl.DataFrame) -> dict:
    """Shape and summary of one ring (a frame of its edges)."""
    g = g.sort("ts")
    src, dst = g["src"].to_numpy(), g["dst"].to_numpy()
    t = g["ts"].dt.epoch("s").to_numpy()
    score = g["score"].to_numpy()
    uniq_out = {}
    uniq_in = {}
    for u, v in zip(src, dst):
        uniq_out.setdefault(int(u), set()).add(int(v))
        uniq_in.setdefault(int(v), set()).add(int(u))
    fan_out = max(len(s) for s in uniq_out.values())
    fan_in = max(len(s) for s in uniq_in.values())
    best_into: dict[int, int] = {}
    longest = 0
    for u, v in zip(src, dst):  # time-ordered: longest time-respecting path
        length = 1 + best_into.get(int(u), 0)
        if length > best_into.get(int(v), 0):
            best_into[int(v)] = length
        longest = max(longest, length)
    cycles = _temporal_cycles(src, dst, t) if len(src) <= 400 else []
    if cycles:
        shape = "cycle"
    elif fan_out >= 3 and fan_in >= 3:
        shape = "scatter-gather"
    elif fan_out >= 3:
        shape = "fan-out"
    elif fan_in >= 3:
        shape = "fan-in"
    elif longest >= 3:
        shape = "chain"
    else:
        shape = "small"
    top3 = np.sort(score)[-3:]
    return {
        "n_edges": int(len(g)), "n_accounts": int(len(set(src.tolist()) | set(dst.tolist()))),
        "start": g["ts"][0].isoformat(), "end": g["ts"][-1].isoformat(),
        "duration_h": float((t[-1] - t[0]) / 3600), "total_amount": float(g["amount"].sum()),
        "max_score": float(score.max()), "mean_score": float(score.mean()), "top3_score": float(top3.mean()),
        "n_alerts": int((score >= 0.5).sum()),
        "shape": shape, "longest_path": int(longest), "fan_out": int(fan_out), "fan_in": int(fan_in),
        "cycles": cycles, "purity": float(g["label"].mean()),
    }


# --------------------------------------------------------------------------- evaluation
def ground_truth_ops(edges: pl.DataFrame, delta_h: float, min_edges: int = 1) -> pl.DataFrame:
    """Laundering operations proxy: temporal edge components among the *true* laundering transactions.

    The raw AMLworld patterns file would be the exact ground truth; this proxy needs only the
    transaction labels. It can merge two operations that touch within `delta_h`.
    """
    pos = edges.filter(pl.col("label") == 1)
    if pos.height == 0:
        return pos.with_columns(op=pl.lit(0, dtype=pl.Int64)).clear()
    comp = link_edges(pos["src"].to_numpy(), pos["dst"].to_numpy(), pos["ts"].dt.epoch("s").to_numpy(), delta_h * 3600)
    pos = pos.with_columns(op=pl.Series(comp)).with_columns(op_n=pl.len().over("op"))
    return pos.filter(pl.col("op_n") >= min_edges)


def edge_prf(y: np.ndarray, flagged: np.ndarray) -> dict[str, float]:
    tp = int((flagged & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    fn = int((~flagged & (y == 1)).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-12), "flagged": int(flagged.sum())}


def evaluate_rings(edges: pl.DataFrame, p: RingParams, gt_delta_h: float = 24.0) -> dict:
    """Edge-level and operation-level quality of mined rings on `edges` (needs label and score)."""
    mined, _ = mine_rings(edges, p)
    y = mined["label"].to_numpy()
    in_ring = mined["ring_id"].to_numpy() >= 0
    alerts = mined["score"].to_numpy() >= p.alert_threshold
    res = {"alerts_only": edge_prf(y, alerts), "rings": edge_prf(y, in_ring)}
    ops = ground_truth_ops(mined, gt_delta_h)
    if ops.height:
        ops = ops.with_columns(
            in_ring=(pl.col("ring_id") >= 0), alerted=(pl.col("score") >= p.alert_threshold))
        per = ops.group_by("op").agg(n=pl.len(), ring_cov=pl.col("in_ring").mean(), alert_cov=pl.col("alerted").mean())
        res["operations"] = {
            "n_ops": per.height, "median_size": float(per["n"].median()),
            "alerts_cover_ge50": float((per["alert_cov"] >= 0.5).mean()),
            "rings_cover_ge50": float((per["ring_cov"] >= 0.5).mean()),
            "alerts_touch": float((per["alert_cov"] > 0).mean()),
            "rings_touch": float((per["ring_cov"] > 0).mean()),
        }
    rings = mined.filter(pl.col("ring_id") >= 0).group_by("ring_id").agg(
        n=pl.len(), purity=pl.col("label").mean(), mx=pl.col("score").max(), mean=pl.col("score").mean())
    res["n_rings"] = rings.height
    if rings.height:
        res["ring_purity_ge50"] = float((rings["purity"] >= 0.5).mean())
        res["ring_any_laundering"] = float((rings["purity"] > 0).mean())
        res["median_ring_edges"] = float(rings["n"].median())
        res["largest_ring_edges"] = int(rings["n"].max())
    return res


def evaluate_ops(mined: pl.DataFrame, ops: pl.DataFrame, alert_threshold: float) -> dict:
    """Exact operation-level evaluation when the data carries operation ids (the simulator does).

    `ops` has txn_id, op_id, op_type. For each operation present in `mined`'s split:
      coverage = share of its transactions inside any ring (or alerted, for the baseline);
      shape accuracy = the ring holding most of the operation's transactions, its predicted shape
      versus the operation's true type.
    """
    j = mined.join(ops, on="txn_id", how="inner").with_columns(
        in_ring=(pl.col("ring_id") >= 0), alerted=(pl.col("score") >= alert_threshold))
    if j.height == 0:
        return {}
    per = j.group_by("op_id", "op_type").agg(n=pl.len(), ring_cov=pl.col("in_ring").mean(),
                                            alert_cov=pl.col("alerted").mean())
    out: dict = {"n_ops": per.height, "by_type": {}}
    for kind in per["op_type"].unique().sort():
        q = per.filter(pl.col("op_type") == kind)
        out["by_type"][kind] = {
            "n": q.height, "median_txns": float(q["n"].median()),
            "alerts_cover_ge50": float((q["alert_cov"] >= 0.5).mean()),
            "rings_cover_ge50": float((q["ring_cov"] >= 0.5).mean()),
            "rings_touch": float((q["ring_cov"] > 0).mean()),
        }
    out["alerts_cover_ge50"] = float((per["alert_cov"] >= 0.5).mean())
    out["rings_cover_ge50"] = float((per["ring_cov"] >= 0.5).mean())
    out["rings_touch"] = float((per["ring_cov"] > 0).mean())
    return out


def shape_confusion(mined: pl.DataFrame, ops: pl.DataFrame, shapes: dict[int, str]) -> dict:
    """For rings dominated by one operation (>=50% of the ring's txns), predicted shape vs true type."""
    j = mined.filter(pl.col("ring_id") >= 0).join(ops, on="txn_id", how="left")
    rows = j.group_by("ring_id", "op_type").len().sort("len", descending=True).unique("ring_id", keep="first")
    tot = j.group_by("ring_id").len().rename({"len": "total"})
    rows = rows.join(tot, on="ring_id").filter(pl.col("len") >= 0.5 * pl.col("total"))
    conf: dict[str, dict[str, int]] = {}
    for rid, kind in zip(rows["ring_id"], rows["op_type"]):
        conf.setdefault(kind if kind is not None else "(not laundering)", {}).setdefault(shapes[rid], 0)
        conf[kind if kind is not None else "(not laundering)"][shapes[rid]] += 1
    return conf
