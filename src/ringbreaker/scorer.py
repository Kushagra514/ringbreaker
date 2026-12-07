"""Real-time scorer: online features -> LightGBM -> calibrated-threshold decision.

This is the hot path a payment switch would call per transaction. `benchmark` replays a
transaction stream through it and reports per-transaction latency percentiles, which is the
number that matters for UPI-style instant payments (the decision budget is tens of ms).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .data import load_transactions
from .online import OnlineFeatureEngine


class Scorer:
    def __init__(self, model_dir: str | Path, name: str = "B2_lgbm_graph"):
        model_dir = Path(model_dir)
        self.booster = lgb.Booster(model_file=str(model_dir / f"{name}.txt"))
        meta = json.loads((model_dir / f"{name}.meta.json").read_text())
        self.features: list[str] = meta["features"]
        self.fmt_codes = {v: float(i) for i, v in enumerate(meta["fmt_vocab"])}
        self.unknown_fmt = float(len(meta["fmt_vocab"]))
        self.threshold: float = meta["threshold"]
        self.engine = OnlineFeatureEngine()

    def _vector(self, f: dict) -> np.ndarray:
        row = np.empty(len(self.features), dtype=np.float32)
        for i, name in enumerate(self.features):
            v = f[name]
            if name == "fmt":
                v = self.fmt_codes.get(v, self.unknown_fmt)
            row[i] = np.nan if v is None else v
        return row

    def score_batch(self, batch: list[dict]) -> list[dict]:
        """Score all transactions sharing one timestamp (then they enter the state)."""
        feats = self.engine.process(batch)
        x = np.stack([self._vector(f) for f in feats])
        p = self.booster.predict(x)
        return [{"txn_id": t.get("txn_id"), "score": float(s), "alert": bool(s >= self.threshold)}
                for t, s in zip(batch, p)]


def benchmark(raw_csv: str | Path, model_dir: str | Path, name: str = "B2_lgbm_graph", limit: int = 200_000) -> dict:
    """Replay the first `limit` transactions, timing every transaction as its own request.

    Each transaction is scored on its own (a batch of one), which is the request pattern of a
    payment switch. Same-minute transactions therefore see each other in this benchmark, unlike in
    the offline-parity replay: that changes feature values very slightly but not the work done
    per request, so the timings are representative. (An earlier version scored whole timestamps
    as batches and charged the batch time to each row; with minute-resolution data that made
    p50 look like hundreds of ms. Throughput was right, latency was not.)
    """
    txns = load_transactions(raw_csv).head(limit)
    scorer = Scorer(model_dir, name)
    latencies_ms = np.empty(len(txns))
    alerts = 0
    t_start = time.perf_counter()
    for i, txn in enumerate(txns.iter_rows(named=True)):
        t0 = time.perf_counter()
        out = scorer.score_batch([txn])
        latencies_ms[i] = (time.perf_counter() - t0) * 1e3
        alerts += out[0]["alert"]
    wall = time.perf_counter() - t_start
    lat = latencies_ms[1_000:] if len(latencies_ms) > 5_000 else latencies_ms  # drop warm-up
    return {
        "transactions": len(latencies_ms),
        "throughput_tps": len(latencies_ms) / wall,
        "latency_ms": {p: float(np.percentile(lat, q)) for p, q in (("p50", 50), ("p95", 95), ("p99", 99), ("p99.9", 99.9))},
        "latency_ms_max": float(lat.max()),
        "alerts": int(alerts),
        "note": "single process, one request per transaction, in-process state (no network/Redis), "
                "LightGBM predict called per request; first 1,000 requests excluded as warm-up",
    }
