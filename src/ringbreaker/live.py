"""Live alert feed for the investigator console.

The batch pipeline (`ringbreaker rings`) mines rings from a finished test period. This is the
streaming counterpart: it reads the worker's `alerts` topic and groups recent alerts that share
accounts into *emerging* rings, so an investigator sees a cluster forming while it is still
growing. Grouping is deliberately simple (connected components of alert edges inside a time
window, over event time); ring shape reuses `describe_ring` from the batch miner.

Alerts carry only a score, not per-transaction reasons: TreeSHAP needs the full feature row and
the worker does not publish it. Live clusters therefore show scores, not explanations.
"""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from datetime import datetime, timedelta

import polars as pl

from .rings import describe_ring


def _find(parent: dict, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def cluster_alerts(alerts: list[dict], window_h: float = 24.0, min_edges: int = 2) -> list[dict]:
    """Group alerts into clusters: accounts linked by an alert in the last `window_h` hours of
    event time (measured back from the newest alert). Returns ring-shaped dicts, highest risk first."""
    if not alerts:
        return []
    rows = [{**a, "_t": datetime.fromisoformat(a["ts"])} for a in alerts]
    cutoff = max(r["_t"] for r in rows) - timedelta(hours=window_h)
    rows = sorted((r for r in rows if r["_t"] >= cutoff), key=lambda r: r["_t"])
    parent: dict = {}
    for r in rows:
        parent.setdefault(r["src"], r["src"])
        parent.setdefault(r["dst"], r["dst"])
        parent[_find(parent, r["src"])] = _find(parent, r["dst"])
    groups: dict = {}
    for r in rows:
        groups.setdefault(_find(parent, r["src"]), []).append(r)
    out = []
    for g in groups.values():
        if len(g) < min_edges:
            continue
        accounts = sorted({a for r in g for a in (r["src"], r["dst"])})
        dense = {a: i for i, a in enumerate(accounts)}
        frame = pl.DataFrame({"src": [dense[r["src"]] for r in g], "dst": [dense[r["dst"]] for r in g],
                              "ts": [r["_t"] for r in g], "score": [float(r["score"]) for r in g],
                              "amount": [float(r["amount"]) for r in g], "label": [0] * len(g)})
        d = describe_ring(frame)
        d.pop("purity", None)  # labels are unknown on a live stream
        back = {i: a for a, i in dense.items()}
        d["cycles"] = [[back[i] for i in c] for c in d["cycles"]]
        sent, got = {a: 0.0 for a in accounts}, {a: 0.0 for a in accounts}
        for r in g:
            sent[r["src"]] += float(r["amount"])
            got[r["dst"]] += float(r["amount"])
        degree = {a: 0 for a in accounts}
        for r in g:
            degree[r["src"]] += 1
            degree[r["dst"]] += 1
        d.update(
            key=accounts[0],
            hub=max(accounts, key=lambda a: (degree[a], sent[a])),  # busiest account: the natural title of the cluster
            nodes=[{"id": a, "sent": sent[a], "received": got[a],
                    "role": "source" if got[a] == 0 else "sink" if sent[a] == 0 else "relay"} for a in accounts],
            edges=[{"txn_id": r["txn_id"], "ts": r["ts"], "src": r["src"], "dst": r["dst"], "amount": float(r["amount"]),
                    "score": float(r["score"]), "reasons": []} for r in g],
            live=True)
        out.append(d)
    return sorted(out, key=lambda c: -c["top3_score"])


class LiveFeed:
    """Rolling buffer of recent alerts, optionally fed by a Kafka consumer thread."""

    def __init__(self, brokers: str | None = None, topic: str = "alerts", window_h: float = 24.0,
                 max_alerts: int = 5000, from_start: bool = False):
        self.brokers, self.topic, self.window_h, self.from_start = brokers, topic, window_h, from_start
        self.max_alerts = max_alerts
        self._alerts: OrderedDict[str, dict] = OrderedDict()  # keyed by txn_id: at-least-once delivery repeats messages
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.seen = 0
        self._cache: tuple[float, int, list[dict] | None] = (0.0, 0, None)

    # ---- buffer
    def ingest(self, alert: dict) -> bool:
        """Add one alert message; ignore duplicates and messages without a transaction (older workers)."""
        if not all(k in alert for k in ("txn_id", "ts", "src", "dst", "amount", "score")):
            return False
        with self._lock:
            if alert["txn_id"] in self._alerts:
                return False
            self._alerts[alert["txn_id"]] = alert
            self.seen += 1
            while len(self._alerts) > self.max_alerts:
                self._alerts.popitem(last=False)
        return True

    def recent(self, limit: int = 50) -> list[dict]:
        with self._lock:
            return list(self._alerts.values())[-limit:][::-1]

    def clusters(self, min_edges: int = 2, max_age_s: float = 1.0) -> list[dict]:
        now = time.monotonic()
        with self._lock:
            if self._cache[2] is not None and self._cache[1] == min_edges and now - self._cache[0] < max_age_s:
                return self._cache[2]
            snapshot = list(self._alerts.values())
        result = cluster_alerts(snapshot, self.window_h, min_edges)
        with self._lock:
            self._cache = (now, min_edges, result)
        return result

    def status(self) -> dict:
        with self._lock:
            last = max((a["ts"] for a in self._alerts.values()), default=None)
            return {"enabled": True, "alerts_seen": self.seen, "buffered": len(self._alerts), "latest_event_time": last,
                    "window_h": self.window_h, "topic": self.topic, "connected": self._thread is not None and self._thread.is_alive()}

    # ---- kafka
    def start(self) -> "LiveFeed":
        self._thread = threading.Thread(target=self._run, name="live-alerts", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        from confluent_kafka import Consumer

        # No consumer group state worth keeping: the console is a viewer and must not steal or
        # commit offsets from anything else, so it uses a throwaway group and never commits.
        c = Consumer({"bootstrap.servers": self.brokers, "group.id": f"console-{int(time.time())}",
                      "enable.auto.commit": False, "auto.offset.reset": "earliest" if self.from_start else "latest"})
        c.subscribe([self.topic])
        try:
            while not self._stop.is_set():
                m = c.poll(0.5)
                if m is None or m.error():
                    continue
                try:
                    self.ingest(json.loads(m.value()))
                except Exception:  # noqa: BLE001 - a bad message must not kill the feed
                    continue
        finally:
            c.close()
