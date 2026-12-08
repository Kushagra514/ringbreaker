"""Uncertainty for imbalanced-detection metrics: seed spread and block-bootstrap confidence intervals.

Two different sources of uncertainty, kept separate on purpose:
  * training randomness: re-train with different seeds (mean, sd, range across seeds);
  * test-set sampling: resample the test period in contiguous time blocks. Transactions of one
    laundering operation arrive close together, so resampling single rows would understate the
    variance; whole blocks keep that dependence.
`bootstrap` resamples blocks once per draw and applies the SAME draw to every model, so differences
between models are paired (much tighter than comparing two independent intervals).

Metrics are computed from per-row weights (how often the row's block was drawn), so each draw costs
one cumulative sum over a pre-sorted array instead of a fresh sort.
"""

from __future__ import annotations

import numpy as np


def block_ids(ts_epoch_s: np.ndarray, hours: float) -> np.ndarray:
    """Contiguous time-block id per row (0..B-1)."""
    b = ((ts_epoch_s - ts_epoch_s.min()) // (hours * 3600)).astype(np.int64)
    return np.unique(b, return_inverse=True)[1]


class Ranked:
    """A score vector prepared for fast weighted average precision."""

    def __init__(self, y: np.ndarray, score: np.ndarray):
        self.order = np.argsort(-score, kind="stable")
        self.y = y[self.order].astype(np.float64)

    def ap(self, w: np.ndarray) -> float:
        ws = w[self.order]
        tp = np.cumsum(ws * self.y)
        seen = np.cumsum(ws)
        pos = (ws * self.y)
        total = tp[-1]
        if total <= 0:
            return float("nan")
        return float((pos * (tp / np.maximum(seen, 1e-12))).sum() / total)


def prf(y: np.ndarray, flagged: np.ndarray, w: np.ndarray) -> tuple[float, float, float]:
    """Weighted precision, recall, F1 of a boolean `flagged` vector."""
    tp = float((w * (flagged & (y == 1))).sum())
    fp = float((w * (flagged & (y == 0))).sum())
    fn = float((w * (~flagged & (y == 1))).sum())
    p = tp / max(tp + fp, 1e-12)
    r = tp / max(tp + fn, 1e-12)
    return p, r, 2 * p * r / max(p + r, 1e-12)


def bootstrap(y: np.ndarray, blocks: np.ndarray, models: dict[str, list[dict]], pairs: list[tuple[str, str]],
              n_boot: int = 1000, seed: int = 0, metrics: tuple[str, ...] = ("pr_auc", "f1")) -> dict:
    """Block bootstrap over the test period.

    `models[name]` is a list (one entry per training seed) of {"score": array or None, "flagged": bool array}.
    Per draw, a model's metric is the MEAN over its seeds, so the interval covers test sampling for the
    seed-averaged result. `pairs` are (a, b) model names; the reported difference is a - b, paired per draw.
    """
    rng = np.random.default_rng(seed)
    n_blocks = int(blocks.max()) + 1
    ranked = {n: [Ranked(y, m["score"]) if m.get("score") is not None else None for m in ms] for n, ms in models.items()}
    draws: dict[str, dict[str, list[float]]] = {n: {k: [] for k in metrics} for n in models}
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, n_blocks, n_blocks), minlength=n_blocks).astype(np.float64)
        w = counts[blocks]
        for name, ms in models.items():
            vals: dict[str, list[float]] = {k: [] for k in metrics}
            for i, m in enumerate(ms):
                if "pr_auc" in metrics and ranked[name][i] is not None:
                    vals["pr_auc"].append(ranked[name][i].ap(w))
                p, r, f1 = prf(y, m["flagged"], w)
                for k, v in (("precision", p), ("recall", r), ("f1", f1)):
                    if k in vals:
                        vals[k].append(v)
            for k in metrics:
                draws[name][k].append(float(np.nanmean(vals[k])) if vals[k] else float("nan"))

    def ci(a) -> dict:
        a = np.asarray(a, dtype=float)
        a = a[~np.isnan(a)]
        return {"mean": float(a.mean()), "lo": float(np.percentile(a, 2.5)), "hi": float(np.percentile(a, 97.5))} if len(a) else {}

    out: dict = {"n_boot": n_boot, "n_blocks": n_blocks,
                 "models": {n: {k: ci(v) for k, v in d.items()} for n, d in draws.items()}, "differences": {}}
    for a, b in pairs:
        diff = {}
        for k in metrics:
            d = np.asarray(draws[a][k]) - np.asarray(draws[b][k])
            if not np.isnan(d).all():  # e.g. PR-AUC is undefined for a ring-flagged set
                diff[k] = {**ci(d), "p_le_0": float((d[~np.isnan(d)] <= 0).mean())}
        out["differences"][f"{a} - {b}"] = diff
    return out


def seed_summary(values: list[float]) -> dict:
    """Mean, sample sd, min, max and a t-based 95% interval for the mean across training seeds."""
    from scipy import stats

    v = np.asarray(values, dtype=float)
    n = len(v)
    sd = float(v.std(ddof=1)) if n > 1 else float("nan")
    half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else float("nan")
    return {"n": n, "mean": float(v.mean()), "sd": sd, "min": float(v.min()), "max": float(v.max()),
            "ci95_mean": [float(v.mean() - half), float(v.mean() + half)]}
