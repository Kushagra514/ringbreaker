"""Kafka scoring worker: topic `txns` -> features (Redis) -> model -> topics `scores`, `alerts`.

Delivery is at-least-once: offsets are committed only after the outputs are flushed. The feature
store is idempotent (store.py), so a redelivered message cannot corrupt state; downstream
consumers of `scores` must tolerate the occasional duplicate (keyed by txn_id).

One ordered partition per topic is required: features depend on every earlier transaction.
Messages are scored in batches, with ONE Redis pipeline and one LightGBM call per batch. This is
safe because Redis executes a pipeline in order, so transaction k+1's reads see k's writes.
"""

from __future__ import annotations

import json
import os
import signal
import time
from datetime import datetime
from pathlib import Path

import redis
from confluent_kafka import Consumer, KafkaError, Producer
from prometheus_client import Counter, Gauge, Histogram, start_http_server

from .drift import DriftMonitor, ScoreReference
from .model import ModelBundle
from .store import RedisFeatureStore

TXNS = Counter("rb_worker_txns_total", "Transactions scored by the worker")
ALERTS = Counter("rb_worker_alerts_total", "Alerts raised by the worker")
BATCH_SECONDS = Histogram("rb_worker_batch_seconds", "Feature fetch + scoring time per batch",
                          buckets=(.001, .002, .005, .01, .02, .05, .1, .25, .5, 1, 2.5))
E2E_SECONDS = Histogram("rb_worker_e2e_seconds", "Message produced to `txns` -> score delivered to `scores`",
                        buckets=(.005, .01, .02, .03, .04, .05, .075, .1, .15, .25, .5, 1, 2.5, 10))
LAG = Gauge("rb_worker_lag_messages", "Messages behind the head of the topic")
BAD = Counter("rb_worker_bad_messages_total", "Messages that could not be parsed or scored")
# Label-free drift signals over the last ~5,000 transactions (see drift.py). NaN until enough have been seen.
SCORE_PSI = Gauge("rb_worker_score_psi", "Population stability index of recent scores vs the validation reference")
ALERT_RATIO = Gauge("rb_worker_alert_rate_ratio", "Recent alert rate / reference alert rate")
AMOUNT_PSI = Gauge("rb_worker_amount_psi", "Population stability index of recent log-amounts vs the reference")
UNSEEN_FMT = Gauge("rb_worker_unseen_format_share", "Share of recent payments in a format never seen in training")


def parse_message(raw: bytes) -> dict:
    d = json.loads(raw)
    d["ts"] = datetime.fromisoformat(d["ts"])
    d.setdefault("amount_raw", d["amount"])
    d["txn_id"] = str(d["txn_id"])
    return d


class Worker:
    def __init__(self) -> None:
        env = os.environ.get
        self.brokers = env("KAFKA_BROKERS", "127.0.0.1:19092")
        self.in_topic, self.score_topic, self.alert_topic = env("TOPIC_TXNS", "txns"), env("TOPIC_SCORES", "scores"), env("TOPIC_ALERTS", "alerts")
        self.batch = int(env("BATCH_SIZE", "500"))
        # Max time to wait for more messages once some have arrived. Low load: a message waits at
        # most this long; high load: batches fill up first. (Waiting to fill a fixed batch cost
        # ~125 ms average at 2,000 msg/s: do not do that.)
        self.linger_s = float(env("BATCH_LINGER_MS", "5")) / 1e3
        self.commit_every_s = float(env("COMMIT_INTERVAL_S", "1.0"))
        self.model = ModelBundle(env("MODEL_DIR", "reports"), env("MODEL_NAME", "B2_lgbm_graph"))
        ref_path = Path(env("MODEL_DIR", "reports")) / f"{self.model.name}.drift_ref.json"
        self.drift = DriftMonitor(ScoreReference.load(ref_path)) if ref_path.exists() else None  # optional
        self._last_drift = 0.0
        self.redis = redis.Redis.from_url(env("REDIS_URL", "redis://127.0.0.1:6379/0"), decode_responses=True)
        self.store = RedisFeatureStore(env("REDIS_NAMESPACE", "rb"))
        self.store.load(self.redis)
        self.consumer = Consumer({"bootstrap.servers": self.brokers, "group.id": env("GROUP_ID", "ringbreaker"),
                                  "enable.auto.commit": False, "auto.offset.reset": "earliest",
                                  "fetch.wait.max.ms": 20})
        self.producer = Producer({"bootstrap.servers": self.brokers, "linger.ms": 5, "enable.idempotence": True})
        self.running = True

    def _features(self, events: list[dict]) -> list[dict]:
        for attempt in (0, 1):
            pipe = self.redis.pipeline(transaction=False)
            for e in events:
                self.store.queue(pipe, e)
            try:
                res = pipe.execute()
                break
            except redis.exceptions.NoScriptError:
                if attempt:
                    raise
                self.store.load(self.redis)
        return [self.store.parse(e, res[i]) for i, e in enumerate(events)]  # one script call per txn

    def handle(self, msgs) -> None:
        events, sources = [], []
        for m in msgs:
            try:
                events.append(parse_message(m.value()))
                sources.append(m)
            except Exception:  # noqa: BLE001 - a poison message must not stop the stream
                BAD.inc()
        if not events:
            return
        t0 = time.perf_counter()
        feats = self._features(events)
        scores = self.model.predict(feats)
        BATCH_SECONDS.observe(time.perf_counter() - t0)
        self._track_drift(scores, feats)
        for e, m, s in zip(events, sources, scores):
            alert = bool(s >= self.model.threshold)
            out = json.dumps({"txn_id": e["txn_id"], "score": float(s), "alert": alert, "model": self.model.name})
            t_in = m.timestamp()[1] / 1e3 if m.timestamp()[0] != 0 else None  # 0 = no timestamp available
            self.producer.produce(self.score_topic, out, key=e["txn_id"], on_delivery=self._delivered(t_in))
            if alert:
                # alerts also carry the transaction itself so a consumer (the console's live view) can
                # group them into rings without a second lookup
                full = json.dumps({"txn_id": e["txn_id"], "score": float(s), "alert": True, "model": self.model.name,
                                   "ts": e["ts"].isoformat(), "src": str(e["src"]), "dst": str(e["dst"]),
                                   "amount": e["amount"], "fmt": e["fmt"]})
                self.producer.produce(self.alert_topic, full, key=e["txn_id"])
                ALERTS.inc()
        self.producer.poll(0)
        TXNS.inc(len(events))

    def _track_drift(self, scores, feats) -> None:
        if self.drift is None:
            return
        self.drift.update(scores, feats)
        now = time.time()
        if now - self._last_drift >= 0.5:  # a histogram of 5,000 values twice a second is negligible
            self._last_drift = now
            st = self.drift.stats()
            SCORE_PSI.set(st["psi"])
            ALERT_RATIO.set(st["alert_rate_ratio"])
            AMOUNT_PSI.set(st["amount_psi"])
            UNSEEN_FMT.set(st["unseen_format_share"])

    @staticmethod
    def _delivered(t_in):
        def cb(err, _msg):
            if err is None and t_in is not None:
                E2E_SECONDS.observe(max(time.time() - t_in, 0.0))
        return cb

    def update_lag(self) -> None:
        for tp in self.consumer.assignment():
            _, high = self.consumer.get_watermark_offsets(tp, cached=True)
            pos = self.consumer.position([tp])[0].offset
            if high >= 0 and pos >= 0:
                LAG.set(high - pos)

    def run(self) -> None:
        self.consumer.subscribe([self.in_topic])
        last_lag = last_commit = time.time()
        dirty = False
        while self.running:
            self.producer.poll(0)  # serve delivery callbacks (they time the end-to-end latency)
            # Take the first message the moment it arrives, then grab whatever else shows up within
            # `linger_s`. (consume(n, big_timeout) would instead wait to FILL a batch: ~250 ms at
            # 2,000 msg/s, which is exactly the latency bug this replaced.)
            first = self.consumer.poll(0.005 if len(self.producer) else 0.2)
            msgs = []
            if first is not None:
                msgs = [first]
                if self.batch > 1:
                    msgs += self.consumer.consume(num_messages=self.batch - 1, timeout=self.linger_s)
            good = []
            for m in msgs:
                if m.error():
                    if m.error().code() != KafkaError._PARTITION_EOF:
                        BAD.inc()
                    continue
                good.append(m)
            if good:
                self.handle(good)
                dirty = True
            now = time.time()
            if dirty and now - last_commit >= self.commit_every_s:
                # Outputs are delivered BEFORE offsets are committed (at-least-once). A crash replays
                # at most `commit_every_s` of input; the idempotent store makes that harmless.
                self.producer.flush(10)
                self.consumer.commit(asynchronous=False)
                last_commit, dirty = now, False
            if now - last_lag > 2:
                self.update_lag()
                last_lag = now
        self.producer.flush(10)
        if dirty:
            self.consumer.commit(asynchronous=False)
        self.consumer.close()

    def stop(self, *_) -> None:
        self.running = False


def main() -> None:
    start_http_server(int(os.environ.get("METRICS_PORT", "9100")))
    w = Worker()
    signal.signal(signal.SIGTERM, w.stop)
    signal.signal(signal.SIGINT, w.stop)
    w.run()


