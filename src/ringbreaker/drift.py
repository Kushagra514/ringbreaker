"""Label-free drift monitoring for the scorer, and an experiment that checks it works.

In production the labels arrive weeks late, so a model that quietly degrades looks fine on every
dashboard until then. What *is* visible immediately is the score distribution. We keep a reference
histogram of the model's scores on the validation period and compare the live stream to it:

    PSI = sum_b (cur_b - ref_b) * ln(cur_b / ref_b)        (population stability index)

Common reading: < 0.1 stable, 0.1 to 0.25 watch, > 0.25 shifted. We also track the alert rate
relative to the reference alert rate. `DriftMonitor` is what the worker runs; `run_experiment`
perturbs the real test stream, rebuilds features with the real pipeline, and measures whether
the monitor notices and what the shift costs in F1 (which the monitor cannot see, labels being late).
"""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

EPS = 1e-4
WARN, ALARM = 0.10, 0.25
UNSEEN_ALARM = 0.01  # more than 1% of payments in a format never seen in training
_QUANTILES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99, 0.999)


def _props(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
    return counts / max(counts.sum(), 1)


def psi_from_props(ref: np.ndarray, cur: np.ndarray) -> float:
    ref, cur = np.clip(ref, EPS, None), np.clip(cur, EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def make_edges(ref_values: np.ndarray) -> np.ndarray:
    """Bin edges from reference quantiles: the deciles plus the 99th percentile. Scores are extremely
    skewed (most are ~0), so the top 1% gets its own bin: that is where alerts happen. The slice drops
    the first and last entries of _QUANTILES (0 and 0.999), so there is no separate top-0.1% bin.
    Duplicate edges collapse."""
    v = ref_values[~np.isnan(ref_values)]
    return np.unique(np.quantile(v, _QUANTILES)[1:-1] if len(v) else np.array([]))


def psi(ref_values: np.ndarray, cur_values: np.ndarray) -> float:
    edges = make_edges(ref_values)
    return psi_from_props(_props(ref_values[~np.isnan(ref_values)], edges), _props(cur_values[~np.isnan(cur_values)], edges))


@dataclass
class ScoreReference:
    edges: list[float]
    props: list[float]
    alert_rate: float
    threshold: float
    n: int
    inputs: dict = field(default_factory=dict)   # name -> {"edges": [...], "props": [...]} for stable input features
    formats: list = field(default_factory=list)  # payment formats seen in training

    @classmethod
    def fit(cls, ref_scores: np.ndarray, threshold: float, inputs: dict[str, np.ndarray] | None = None,
            formats: list[str] | None = None) -> "ScoreReference":
        edges = make_edges(ref_scores)
        ins = {}
        for name, v in (inputs or {}).items():
            e = make_edges(v)
            ins[name] = {"edges": e.tolist(), "props": _props(v[~np.isnan(v)], e).tolist()}
        return cls(edges.tolist(), _props(ref_scores, edges).tolist(), float((ref_scores >= threshold).mean()),
                   float(threshold), int(len(ref_scores)), ins, list(formats or []))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.__dict__, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "ScoreReference":
        return cls(**json.loads(Path(path).read_text()))

    def psi(self, scores: np.ndarray) -> float:
        return psi_from_props(np.asarray(self.props), _props(scores, np.asarray(self.edges)))

    def input_psi(self, name: str, values: np.ndarray) -> float:
        r = self.inputs[name]
        v = values[~np.isnan(values)]
        return psi_from_props(np.asarray(r["props"]), _props(v, np.asarray(r["edges"]))) if len(v) else float("nan")


class DriftMonitor:
    """Rolling window of the most recent `window` transactions compared to the reference.

    Tracks four label-free signals: PSI of the score, the alert rate relative to the reference alert
    rate, PSI of the log-amount input, and the share of payments in a format never seen in training.
    The last two exist because the score alone is blind to shifts that mostly touch the rare class
    (see the drift experiment in the README)."""

    def __init__(self, ref: ScoreReference, window: int = 5000, min_samples: int = 1000):
        self.ref, self.min_samples = ref, min_samples
        self.known = set(ref.formats)
        self.scores, self.amount, self.unseen = deque(maxlen=window), deque(maxlen=window), deque(maxlen=window)

    def update(self, scores, feats: list[dict] | None = None) -> None:
        self.scores.extend(float(x) for x in scores)
        if feats is not None:
            self.amount.extend(float(f["log_amount"]) for f in feats)
            self.unseen.extend(float(bool(self.known) and f["fmt"] not in self.known) for f in feats)

    def ready(self) -> bool:
        return len(self.scores) >= self.min_samples

    def stats(self) -> dict[str, float]:
        nan = float("nan")
        if not self.ready():
            return {"psi": nan, "alert_rate_ratio": nan, "amount_psi": nan, "unseen_format_share": nan}
        s = np.fromiter(self.scores, dtype=np.float64, count=len(self.scores))
        out = {"psi": self.ref.psi(s),
               "alert_rate_ratio": float((s >= self.ref.threshold).mean()) / max(self.ref.alert_rate, 1e-9),
               "amount_psi": nan, "unseen_format_share": nan}
        if self.amount and "log_amount" in self.ref.inputs:
            out["amount_psi"] = self.ref.input_psi("log_amount", np.fromiter(self.amount, dtype=np.float64, count=len(self.amount)))
        if self.unseen:
            out["unseen_format_share"] = float(np.mean(self.unseen))
        return out


# ---------------------------------------------------------------------------------------------
# Experiment: perturb the test stream, rebuild features, score, and see what the monitor says.
# ---------------------------------------------------------------------------------------------

def _onset_mask(df: pl.DataFrame, onset) -> np.ndarray:
    return (df["ts"] >= onset).to_numpy()


def amount_x3(df: pl.DataFrame, onset, rng) -> pl.DataFrame:
    """Every payment after the onset is 3x larger (inflation, a currency move, a new product)."""
    m = pl.Series(_onset_mask(df, onset))
    return df.with_columns(amount=pl.when(m).then(pl.col("amount") * 3).otherwise(pl.col("amount")),
                           amount_raw=pl.when(m).then(pl.col("amount_raw") * 3).otherwise(pl.col("amount_raw")))


def new_format(df: pl.DataFrame, onset, rng) -> pl.DataFrame:
    """40% of payments after the onset use a payment format the model never saw in training."""
    m = pl.Series(_onset_mask(df, onset) & (rng.random(len(df)) < 0.4))
    return df.with_columns(fmt=pl.when(m).then(pl.lit("Mobile Wallet")).otherwise(pl.col("fmt")))


def account_churn(df: pl.DataFrame, onset, rng) -> pl.DataFrame:
    """After the onset, 30% of payers appear as brand-new accounts (migration, an onboarding
    wave): their history is gone, so velocity and pass-through features collapse."""
    m = _onset_mask(df, onset) & (rng.random(len(df)) < 0.3)
    start = int(max(df["src"].max(), df["dst"].max())) + 1
    fresh = np.where(m, start + np.arange(len(df)), df["src"].to_numpy())
    return df.with_columns(src=pl.Series(fresh))


SCENARIOS = {
    "amount_x3": (amount_x3, "all payments 3x larger from the onset"),
    "new_format": (new_format, "40% of payments use an unseen payment format"),
    "account_churn": (account_churn, "30% of payers become brand-new accounts"),
}


def _matrix_for(model, df: pl.DataFrame) -> np.ndarray:
    from .baselines import _matrix
    vocab = sorted(model._fmt, key=model._fmt.get)
    return _matrix(df, model.features, vocab)


def _windows(ts: np.ndarray, scores: np.ndarray, ref: ScoreReference, onset, hours: int, min_rows: int,
             log_amount: np.ndarray, unseen: np.ndarray) -> list[dict]:
    """PSI and alert-rate ratio per `hours`-long window (windows with fewer than `min_rows` are skipped)."""
    h = ts.astype("datetime64[h]").astype(np.int64)
    starts = h - h % hours
    out = []
    for b in np.unique(starts):
        s = scores[starts == b]
        if len(s) < min_rows:
            continue
        t0 = np.datetime64(int(b), "h")
        m = starts == b
        out.append({"window": str(t0), "n": int(len(s)), "psi": ref.psi(s),
                    "amount_psi": ref.input_psi("log_amount", log_amount[m]), "unseen_format_share": float(unseen[m].mean()),
                    "alert_rate_ratio": float((s >= ref.threshold).mean() / max(ref.alert_rate, 1e-9)),
                    "post_onset": bool(t0 >= np.datetime64(onset, "h"))})
    return out


def run_experiment(raw_csv: str | Path, features_cache: str | Path, model_dir: str | Path, out: str | Path,
                   seed: int = 7, onset_hours: int = 0, window_hours: int = 6, min_rows: int = 5000, scenarios=None) -> dict:
    from .baselines import _matrix  # noqa: F401  (imported for _matrix_for)
    from .data import assign_split, load_transactions, temporal_split
    from .evaluate import evaluate
    from .features import build_features
    from .model import ModelBundle

    model = ModelBundle(model_dir, "B2_lgbm_graph")
    txns = load_transactions(raw_csv)
    split = temporal_split(txns)
    # the shift starts at the first midnight after the test start (+ onset_hours)
    onset = (np.datetime64(split.val_end, "D") + np.timedelta64(1, "D") + np.timedelta64(onset_hours, "h")).astype("datetime64[us]").astype(object)
    tail_from = np.datetime64(json.loads(Path("reports/multiseed_HI-Small.json").read_text())["test_period"]["tail_from"])

    feats = assign_split(pl.read_parquet(features_cache), split)
    val = feats.filter(pl.col("split") == "val")
    ref_scores = model.booster.predict(_matrix_for(model, val))
    la_col, fmt_col = model.features.index("log_amount"), model.features.index("fmt")
    unseen_mask = lambda codes: codes >= len(model._fmt)  # noqa: E731  (unseen formats map to len(vocab))
    X_val = _matrix_for(model, val)
    ref = ScoreReference.fit(ref_scores, model.threshold, {"log_amount": X_val[:, la_col].astype(np.float64)}, sorted(model._fmt))
    ref.save(Path(model_dir) / "B2_lgbm_graph.drift_ref.json")
    del feats

    results = {"onset": str(onset), "window_hours": window_hours, "tail_from": str(tail_from), "thresholds": {"warn": WARN, "alarm": ALARM},
               "reference": {"alert_rate": ref.alert_rate, "n": ref.n}, "scenarios": {}}
    plan = [("control", None, "no perturbation (false-alarm check)")] + \
           [(k, SCENARIOS[k][0], SCENARIOS[k][1]) for k in (scenarios or SCENARIOS)]
    for name, fn, desc in plan:
        t0 = time.perf_counter()
        d = txns if fn is None else fn(txns, onset, np.random.default_rng(seed))
        f = build_features(d)
        test = f.filter(pl.col("ts") >= split.val_end)
        X = _matrix_for(model, test)
        s = model.booster.predict(X)
        ts, y = test["ts"].to_numpy(), test["label"].to_numpy()
        post = ts >= np.datetime64(onset)
        busy = post & (ts < tail_from)
        windows = _windows(ts, s, ref, onset, window_hours, min_rows, X[:, la_col], unseen_mask(X[:, fmt_col]))
        alarm = {"score_psi": lambda r: r["psi"] > ALARM, "amount_psi": lambda r: r["amount_psi"] > ALARM,
                 "unseen_format": lambda r: r["unseen_format_share"] > UNSEEN_ALARM}
        any_alarm = lambda r: any(f(r) for f in alarm.values())  # noqa: E731
        flagged = [r for r in windows if r["post_onset"] and any_alarm(r)]
        pre_alarms = [r for r in windows if not r["post_onset"] and any_alarm(r)]
        pre = ~post
        feat_psi = {}
        for j, col in enumerate(model.features):
            a, b = X_val[:, j], X[busy][:, j]
            feat_psi[col] = psi(a, b) if len(b) else float("nan")
        if name == "control":
            control_feat = feat_psi
        excess = {k: v - control_feat[k] for k, v in feat_psi.items()}  # shift beyond ordinary non-stationarity
        top = sorted(excess.items(), key=lambda kv: -(kv[1] if kv[1] == kv[1] else -1))[:5]
        results["scenarios"][name] = {
            "description": desc,
            "post_onset_busy": {"rows": int(busy.sum()), "positives": int(y[busy].sum()),
                                **{k: v for k, v in evaluate(y[busy], s[busy], model.threshold).items()
                                   if k in ("precision", "recall", "f1")},
                                "psi": ref.psi(s[busy]) if busy.any() else None,
                                "alert_rate_ratio": float((s[busy] >= ref.threshold).mean() / max(ref.alert_rate, 1e-9)) if busy.any() else None},
            "pre_onset": {"rows": int(pre.sum()), "psi": ref.psi(s[pre]) if pre.any() else None},
            "first_alarm_window": flagged[0]["window"] if flagged else None,
            "hours_to_alarm": (int((np.datetime64(flagged[0]["window"]) - np.datetime64(onset, "h")).astype(int)) if flagged else None),
            "alarms_by_monitor_post_onset": {k: f"{sum(1 for r in windows if r['post_onset'] and f(r))}/{sum(r['post_onset'] for r in windows)}" for k, f in alarm.items()},
            "windows_in_alarm_post_onset": f"{len(flagged)}/{sum(r['post_onset'] for r in windows)}",
            "windows_in_alarm_pre_onset": f"{len(pre_alarms)}/{sum(not r['post_onset'] for r in windows)}",
            "top_feature_psi_over_control": [{"feature": k, "psi_over_control": v, "psi": feat_psi[k]} for k, v in top],
            "windows": windows,
            "seconds": round(time.perf_counter() - t0, 1),
        }
        print(f"{name:14s} post-onset busy F1={results['scenarios'][name]['post_onset_busy']['f1']:.3f} "
              f"PSI={results['scenarios'][name]['post_onset_busy']['psi']} alarm_after_h={results['scenarios'][name]['hours_to_alarm']}", flush=True)
        del d, f, test, X
    Path(out).write_text(json.dumps(results, indent=2))
    return results
