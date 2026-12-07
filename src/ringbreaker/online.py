"""Online (streaming) feature engine: the serving-time twin of `features.py`.

Offline, features are computed in bulk with prefix sums and as-of joins. Online, a scorer sees
one transaction at a time and must produce *the same numbers* from incrementally maintained
per-account state, or the model is served inputs it was never trained on (training/serving
skew, one of the most common silent failures in production ML). `tests/test_online_parity.py`
replays a stream through this engine and checks every feature against the offline pipeline.

Semantics (identical to offline):
  * window features of a transaction at time t use events in [t - W, t): events in the same
    minute are not visible to each other. The engine therefore buffers a timestamp's
    transactions, scores them all against the state *before* t, then commits them.
  * account age is measured from the account's first event, which may be the current one.

State per (account, role): one deque and running count/sum per window, plus a counter of
counterparties for the distinct-count windows. Expired events are evicted lazily on access.
Everything here is in-process; milestone 3 moves the same state into Redis.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from .features import UNIQ_WINDOWS, WINDOWS

ROLE_NAMES = ("out", "in")


@dataclass
class _Window:
    span: timedelta
    track_distinct: bool
    events: deque = field(default_factory=deque)  # (ts, amount_cents, cpty)
    cnt: int = 0
    total: int = 0  # exact integer hundredths, like the offline pipeline: no float drift
    cpty: Counter = field(default_factory=Counter)

    def evict(self, now: datetime) -> None:
        horizon = now - self.span
        while self.events and self.events[0][0] < horizon:
            _, amt, c = self.events.popleft()
            self.cnt -= 1
            self.total -= amt
            if self.track_distinct:
                self.cpty[c] -= 1
                if not self.cpty[c]:
                    del self.cpty[c]

    def add(self, ts: datetime, amount: int, cpty) -> None:
        self.events.append((ts, amount, cpty))
        self.cnt += 1
        self.total += amount
        if self.track_distinct:
            self.cpty[cpty] += 1


class _AccountRole:
    def __init__(self) -> None:
        self.windows = {name: _Window(span, name in UNIQ_WINDOWS) for name, span in WINDOWS.items()}

    def snapshot(self, now: datetime, role: str) -> dict[str, float]:
        out = {}
        for name, w in self.windows.items():
            w.evict(now)
            out[f"{role}_cnt_{name}"] = w.cnt
            out[f"{role}_sum_{name}"] = w.total / 100.0
            if w.track_distinct:
                out[f"{role}_uniq_{name}"] = len(w.cpty)
        return out

    def add(self, ts: datetime, amount: float, cpty) -> None:
        cents = round(amount * 100)  # same rounding as features.to_cents (half-to-even)
        for w in self.windows.values():
            w.add(ts, cents, cpty)


def derive_features(txn: dict, windows: dict[str, float], first_src: datetime, first_dst: datetime,
                    pair_prior_cnt: int, last_reverse_ts: datetime | None) -> dict[str, float]:
    """Everything that is not a raw window aggregate, as one pure function.

    Shared by every engine (in-memory, Redis), so the derived features (ratios, ages, reverse-edge
    signals, transaction-level fields) cannot drift apart between them. `windows` holds the
    already-aggregated src_/dst_ window columns; the rest is arithmetic on the transaction.
    """
    ts, amount = txn["ts"], txn["amount"]
    f = dict(windows)
    f["src_age_h"] = (ts - first_src).total_seconds() / 3600.0
    f["dst_age_h"] = (ts - first_dst).total_seconds() / 3600.0
    f["pair_prior_cnt"] = pair_prior_cnt
    f["has_reverse"] = int(last_reverse_ts is not None)
    f["hours_since_reverse"] = (ts - last_reverse_ts).total_seconds() / 3600.0 if last_reverse_ts is not None else None
    eps = 1.0
    f["log_amount"] = math.log1p(amount)
    f["src_passthrough_24h"] = (f["src_out_sum_24h"] + amount) / (f["src_in_sum_24h"] + eps)
    f["src_passthrough_1h"] = (f["src_out_sum_1h"] + amount) / (f["src_in_sum_1h"] + eps)
    f["amount_vs_src_in_24h"] = amount / (f["src_in_sum_24h"] + eps)
    f["amount_vs_src_avg_out_7d"] = amount / (f["src_out_sum_7d"] / max(f["src_out_cnt_7d"], 1) + eps)
    f["is_round_100"] = int(txn["amount_raw"] % 100 == 0)
    f["hour"] = ts.hour
    f["weekday"] = ts.isoweekday()
    f["same_bank"] = int(txn["src_bank"] == txn["dst_bank"])
    f["cross_ccy"] = int(txn["pay_ccy"] != txn["recv_ccy"])
    f["fmt"] = txn["fmt"]
    return f


class OnlineFeatureEngine:
    """Feed transactions in time order with `process(batch)`; each batch = one timestamp."""

    def __init__(self) -> None:
        self.state: dict[tuple, _AccountRole] = defaultdict(_AccountRole)  # (account, role) -> state
        self.first_seen: dict = {}
        self.pair_count: Counter = Counter()  # (src, dst) -> prior payments
        self.last_pair_ts: dict = {}  # (src, dst) -> last payment time
        self._pending: list[dict] = []
        self._pending_ts: datetime | None = None

    # ------------------------------------------------------------------ public API
    def score_features(self, txn: dict) -> dict[str, float]:
        """Features for one transaction against the state *before* its timestamp."""
        ts, src, dst = txn["ts"], txn["src"], txn["dst"]
        windows: dict[str, float] = {}
        for role, acct, prefix in (("out", src, "src"), ("in", src, "src"), ("out", dst, "dst"), ("in", dst, "dst")):
            for k, v in self.state[(acct, role)].snapshot(ts, role).items():
                windows[f"{prefix}_{k}"] = v
        return derive_features(txn, windows, self.first_seen.get(src, ts), self.first_seen.get(dst, ts),
                               self.pair_count[(src, dst)], self.last_pair_ts.get((dst, src)))

    def process(self, batch: list[dict]) -> list[dict[str, float]]:
        """Score every transaction of one timestamp, then commit them to state."""
        # First-seen applies to the current event too (offline: min over all of the account's events).
        for txn in batch:
            self.first_seen.setdefault(txn["src"], txn["ts"])
            self.first_seen.setdefault(txn["dst"], txn["ts"])
        feats = [self.score_features(t) for t in batch]
        for t in batch:
            self.state[(t["src"], "out")].add(t["ts"], t["amount"], t["dst"])
            self.state[(t["dst"], "in")].add(t["ts"], t["amount"], t["src"])
            self.pair_count[(t["src"], t["dst"])] += 1
            self.last_pair_ts[(t["src"], t["dst"])] = t["ts"]
        return feats

    def stream(self, txns):
        """Yield (txn, features) for an iterable of time-ordered transactions."""
        batch: list[dict] = []
        for txn in txns:
            if batch and txn["ts"] != batch[0]["ts"]:
                yield from zip(batch, self.process(batch))
                batch = []
            batch.append(txn)
        if batch:
            yield from zip(batch, self.process(batch))
