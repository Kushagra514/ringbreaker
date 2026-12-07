"""Redis-backed online feature store.

State model
-----------
There is no mutable running total anywhere. State is a set of *timestamped events*, and every
feature is a query "events with time strictly before t":

    ev:out:{acct}   ZSET  score = event time (epoch s)  member = "{txn_id}|{cents}|{counterparty}"
    ev:in:{acct}    ZSET  same, for money received
    pair:{src}:{dst} ZSET score = time, member = txn_id      (all-time, for pair history)
    first           HASH  account -> time of first event (HSETNX)

Consequences, all deliberate:
  * Idempotent. Re-delivering a Kafka message re-adds the same member at the same score, so
    at-least-once delivery cannot double-count (a running counter would).
  * Same-minute events do not see each other, because every read has an exclusive upper
    bound "(t". This reproduces the offline pipeline exactly, with no buffering of a
    timestamp's transactions.
  * Late events get correct point-in-time features, as long as they are inside the 7-day
    retention (older entries are trimmed on write).

One transaction = ONE Lua script call (one command, one round trip, atomic): it aggregates the
four account windows server-side (event lists never cross the network), reads first-seen and pair
history, then writes the transaction's own events. Reads happen before writes inside the script,
so a transaction never sees itself. Because Redis runs scripts one at a time, a batch of
transactions pipelined together is applied strictly in order, so transaction k+1 sees k.
(An earlier version sent ~15 separate commands per transaction: it was 2.5x slower on the worker.)

Scaling note: this keeps all state in one Redis, with one ordered consumer. Account-sharded
state would need a two-phase lookup because every transaction touches two accounts.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import redis

from .features import WINDOWS
from .online import derive_features

EPOCH = datetime(1970, 1, 1)
RETENTION_S = int(max(WINDOWS.values()).total_seconds())  # 7 days, the longest window

# One script per transaction. KEYS: ev:out:src, ev:in:src, ev:out:dst, ev:in:dst, first, pair:src:dst,
# pair:dst:src. ARGV: now, window seconds (1h, 24h, 7d), txn_id, src, dst, cents, retention seconds.
# Returns 36 numbers: 4 x [cnt1h,sum1h, cnt24h,sum24h,uniq24h, cnt7d,sum7d,uniq7d] (sums are integer
# cents, exact in a Lua double below 2^53), then first_src, first_dst, pair_prior_cnt, last_reverse_ts (-1: none).
TXN_LUA = """
local now = tonumber(ARGV[1])
local h1, h24, d7 = now - tonumber(ARGV[2]), now - tonumber(ARGV[3]), now - tonumber(ARGV[4])
local out = {}
local function agg(key)
  local items = redis.call('ZRANGEBYSCORE', key, d7, '(' .. ARGV[1], 'WITHSCORES')
  local c1, s1, c24, s24, c7, s7 = 0, 0, 0, 0, 0, 0
  local u24, u7, n24, n7 = {}, {}, 0, 0
  for i = 1, #items, 2 do
    local m, ts = items[i], tonumber(items[i + 1])
    local a = string.find(m, '|', 1, true)
    local b = string.find(m, '|', a + 1, true)
    local cents = tonumber(string.sub(m, a + 1, b - 1))
    local cp = string.sub(m, b + 1)
    c7 = c7 + 1; s7 = s7 + cents
    if not u7[cp] then u7[cp] = true; n7 = n7 + 1 end
    if ts >= h24 then
      c24 = c24 + 1; s24 = s24 + cents
      if not u24[cp] then u24[cp] = true; n24 = n24 + 1 end
      if ts >= h1 then c1 = c1 + 1; s1 = s1 + cents end
    end
  end
  for _, v in ipairs({c1, s1, c24, s24, n24, c7, s7, n7}) do out[#out + 1] = v end
end
agg(KEYS[1]); agg(KEYS[2]); agg(KEYS[3]); agg(KEYS[4])
local src, dst = ARGV[6], ARGV[7]
redis.call('HSETNX', KEYS[5], src, ARGV[1])
redis.call('HSETNX', KEYS[5], dst, ARGV[1])
out[#out + 1] = tonumber(redis.call('HGET', KEYS[5], src))
out[#out + 1] = tonumber(redis.call('HGET', KEYS[5], dst))
out[#out + 1] = redis.call('ZCOUNT', KEYS[6], '-inf', '(' .. ARGV[1])
local rev = redis.call('ZREVRANGEBYSCORE', KEYS[7], '(' .. ARGV[1], '-inf', 'WITHSCORES', 'LIMIT', 0, 1)
out[#out + 1] = (#rev > 0) and tonumber(rev[2]) or -1
-- writes (idempotent: same member, same score)
local tid, cents = ARGV[5], ARGV[8]
redis.call('ZADD', KEYS[1], ARGV[1], tid .. '|' .. cents .. '|' .. dst)
redis.call('ZADD', KEYS[4], ARGV[1], tid .. '|' .. cents .. '|' .. src)
redis.call('ZADD', KEYS[6], ARGV[1], tid)
local cutoff = '(' .. (now - tonumber(ARGV[9]))
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', cutoff)
redis.call('ZREMRANGEBYSCORE', KEYS[4], '-inf', cutoff)
return out
"""
_WINDOW_SECONDS = [int(WINDOWS[k].total_seconds()) for k in ("1h", "24h", "7d")]
_WINDOW_NAMES = ["cnt_1h", "sum_1h", "cnt_24h", "sum_24h", "uniq_24h", "cnt_7d", "sum_7d", "uniq_7d"]


def epoch(ts: datetime) -> int:
    """Seconds since 1970 for a naive timestamp (all timestamps share one fixed zone)."""
    return int((ts - EPOCH).total_seconds())


def from_epoch(seconds: float) -> datetime:
    return EPOCH + timedelta(seconds=float(seconds))


def _window_dict(raw: list, role: str, prefix: str) -> dict[str, float]:
    out = {}
    for name, value in zip(_WINDOW_NAMES, raw):
        v = value / 100.0 if name.startswith("sum") else int(value)
        out[f"{prefix}_{role}_{name}"] = v
    return out


class RedisFeatureStore:
    """Queue-then-parse API, so the same logic serves the sync and the asyncio redis clients.

        pipe = client.pipeline(transaction=False)
        store.queue(pipe, txn)
        features = store.parse(txn, results_of(pipe.execute()))
    """

    def __init__(self, namespace: str = "rb"):
        self.ns = namespace
        self._sha: str | None = None

    # ---- script management (EVALSHA, reloaded if Redis restarted and forgot it)
    def load(self, client: redis.Redis) -> None:
        self._sha = client.script_load(TXN_LUA)

    async def aload(self, client) -> None:
        self._sha = await client.script_load(TXN_LUA)

    # ---- keys
    def _k(self, *parts) -> str:
        return ":".join((self.ns, *map(str, parts)))

    # ---- core
    CMDS_PER_TXN = 1  # one EVALSHA per transaction, so results[i] belongs to txn i of a batch

    def queue(self, pipe, txn: dict) -> None:
        """Queue the single script call for `txn` (reads, then writes). See `parse` for the result."""
        if self._sha is None:
            raise RuntimeError("call load()/aload() first")
        t = epoch(txn["ts"])
        src, dst = str(txn["src"]), str(txn["dst"])
        keys = (self._k("ev", "out", src), self._k("ev", "in", src), self._k("ev", "out", dst),
                self._k("ev", "in", dst), self._k("first"), self._k("pair", src, dst), self._k("pair", dst, src))
        pipe.evalsha(self._sha, len(keys), *keys, t, *_WINDOW_SECONDS, txn["txn_id"], src, dst,
                     round(txn["amount"] * 100), RETENTION_S)

    def parse(self, txn: dict, r: list) -> dict[str, float]:
        windows: dict[str, float] = {}
        for i, (role, prefix) in enumerate((("out", "src"), ("in", "src"), ("out", "dst"), ("in", "dst"))):
            windows.update(_window_dict(r[i * 8:(i + 1) * 8], role, prefix))
        return derive_features(txn, windows, from_epoch(r[32]), from_epoch(r[33]), int(r[34]),
                               from_epoch(r[35]) if r[35] >= 0 else None)

    # ---- sync convenience
    def features(self, client: redis.Redis, txn: dict) -> dict[str, float]:
        for attempt in (0, 1):
            pipe = client.pipeline(transaction=False)
            self.queue(pipe, txn)
            try:
                res = pipe.execute()[0]
                break
            except redis.exceptions.NoScriptError:
                if attempt:
                    raise
                self.load(client)
        return self.parse(txn, res)

    async def afeatures(self, client, txn: dict) -> dict[str, float]:
        for attempt in (0, 1):
            pipe = client.pipeline(transaction=False)
            self.queue(pipe, txn)
            try:
                res = (await pipe.execute())[0]
                break
            except redis.exceptions.NoScriptError:
                if attempt:
                    raise
                await self.aload(client)
        return self.parse(txn, res)
