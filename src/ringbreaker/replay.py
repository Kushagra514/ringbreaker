"""Replay a transaction CSV into Kafka at a chosen rate (a stand-in for the payment switch)."""

from __future__ import annotations

import json
import time
from pathlib import Path

from confluent_kafka import Producer

from .data import load_transactions


def to_message(t: dict) -> dict:
    return {"txn_id": str(t["txn_id"]), "ts": t["ts"].isoformat(), "src": str(t["src"]), "dst": str(t["dst"]),
            "src_bank": t["src_bank"], "dst_bank": t["dst_bank"], "amount": t["amount"],
            "amount_raw": t["amount_raw"], "pay_ccy": t["pay_ccy"], "recv_ccy": t["recv_ccy"], "fmt": t["fmt"]}


def replay(raw_csv: str | Path, brokers: str, topic: str = "txns", rate: float = 0.0, limit: int = 100_000) -> dict:
    """rate = transactions/second; 0 means as fast as the broker accepts."""
    txns = load_transactions(raw_csv).head(limit)
    p = Producer({"bootstrap.servers": brokers, "linger.ms": 5, "enable.idempotence": True,
                  "queue.buffering.max.messages": 200_000})
    t0 = time.perf_counter()
    for i, t in enumerate(txns.iter_rows(named=True)):
        while True:
            try:
                p.produce(topic, json.dumps(to_message(t)), key=str(t["txn_id"]))
                break
            except BufferError:
                p.poll(0.05)
        if i % 1000 == 0:
            p.poll(0)
        if rate:
            wait = t0 + (i + 1) / rate - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
    p.flush(60)
    wall = time.perf_counter() - t0
    return {"sent": len(txns), "seconds": wall, "tps": len(txns) / wall}
