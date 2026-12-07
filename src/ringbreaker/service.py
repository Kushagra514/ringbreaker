"""FastAPI scoring service: POST /score -> risk score and alert decision.

Request path: one Redis round trip for all features (see store.py), one LightGBM call.
Timestamps are naive and must share one fixed zone (e.g. IST), as in the training data;
timezone-aware inputs are converted to UTC and made naive, so mixed zones will be wrong.
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import redis.asyncio as aredis
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram, make_asgi_app
from pydantic import BaseModel, Field, field_validator

from .model import ModelBundle
from .store import RedisFeatureStore

SCORE_LATENCY = Histogram("rb_api_score_seconds", "Time inside /score (features + model)",
                          buckets=(.0002, .0005, .001, .002, .005, .01, .025, .05, .1, .25, 1))
TXNS = Counter("rb_api_txns_total", "Transactions scored by the API")
ALERTS = Counter("rb_api_alerts_total", "Transactions at or above the alert threshold")


class TxnIn(BaseModel):
    txn_id: str = Field(min_length=1, max_length=64)
    ts: datetime
    src: str = Field(min_length=1, max_length=64)
    dst: str = Field(min_length=1, max_length=64)
    amount: float = Field(gt=0, description="amount in the reference currency")
    amount_raw: float | None = Field(default=None, gt=0, description="amount as paid; defaults to `amount`")
    src_bank: str = ""
    dst_bank: str = ""
    pay_ccy: str = "INR"
    recv_ccy: str = "INR"
    fmt: str = "UPI"

    @field_validator("ts")
    @classmethod
    def naive_utc(cls, v: datetime) -> datetime:
        return v.astimezone(timezone.utc).replace(tzinfo=None) if v.tzinfo else v

    def as_event(self) -> dict:
        d = self.model_dump()
        d["amount_raw"] = self.amount_raw if self.amount_raw is not None else self.amount
        return d


class ScoreOut(BaseModel):
    txn_id: str
    score: float
    alert: bool
    threshold: float
    model: str
    latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = ModelBundle(os.environ.get("MODEL_DIR", "reports"), os.environ.get("MODEL_NAME", "B2_lgbm_graph"))
    app.state.redis = aredis.Redis.from_url(os.environ.get("REDIS_URL", "redis://127.0.0.1:6379/0"),
                                            decode_responses=True)
    app.state.store = RedisFeatureStore(os.environ.get("REDIS_NAMESPACE", "rb"))
    await app.state.store.aload(app.state.redis)
    yield
    await app.state.redis.aclose()


app = FastAPI(title="RingBreaker scoring API", version="0.1.0", lifespan=lifespan)
app.mount("/metrics", make_asgi_app())


@app.get("/health")
async def health():
    try:
        await app.state.redis.ping()
    except Exception as exc:  # noqa: BLE001 - report any backend failure as unhealthy
        raise HTTPException(503, f"redis unavailable: {exc.__class__.__name__}") from exc
    return {"status": "ok", "model": app.state.model.name, "threshold": app.state.model.threshold}


@app.post("/score", response_model=ScoreOut)
async def score(txn: TxnIn) -> ScoreOut:
    t0 = time.perf_counter()
    event = txn.as_event()
    try:
        feats = await app.state.store.afeatures(app.state.redis, event)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(503, f"feature store unavailable: {exc.__class__.__name__}") from exc
    model: ModelBundle = app.state.model
    p = float(model.predict([feats])[0])
    dt = time.perf_counter() - t0
    SCORE_LATENCY.observe(dt)
    TXNS.inc()
    alert = p >= model.threshold
    ALERTS.inc(alert)
    return ScoreOut(txn_id=txn.txn_id, score=p, alert=alert, threshold=model.threshold,
                    model=model.name, latency_ms=dt * 1e3)


