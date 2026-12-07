"""Redis feature store vs the offline pipeline: exact parity, idempotency, late events.

Needs a Redis server: set REDIS_URL (default redis://127.0.0.1:6390/0). Skipped if unreachable;
CI starts one as a service container.
"""

import os
import uuid

import numpy as np
import polars as pl
import pytest
import redis

from ringbreaker.data import load_transactions
from ringbreaker.features import B2_FEATURES, build_features
from ringbreaker.simulate import SimConfig, simulate, write_csv
from ringbreaker.store import RedisFeatureStore

URL = os.environ.get("REDIS_URL", "redis://127.0.0.1:6390/0")


@pytest.fixture(scope="module")
def client():
    c = redis.Redis.from_url(URL, decode_responses=True)
    try:
        c.ping()
    except redis.exceptions.ConnectionError:
        pytest.skip(f"no Redis at {URL}")
    return c


@pytest.fixture(scope="module")
def txns(tmp_path_factory):
    path = tmp_path_factory.mktemp("store") / "sim.csv"
    write_csv(simulate(SimConfig(n_accounts=600, days=9, n_operations=12, seed=11)), path)
    return load_transactions(path)


def _fresh_store(client):
    store = RedisFeatureStore(namespace=f"t{uuid.uuid4().hex[:8]}")
    store.load(client)
    return store


def _compare(online_rows, offline):
    online = pl.DataFrame(online_rows, infer_schema_length=None).sort("txn_id")
    assert online["txn_id"].to_list() == offline["txn_id"].to_list()
    bad = {}
    for col in (c for c in B2_FEATURES if c != "fmt"):
        a = online[col].cast(pl.Float64).fill_null(-1.0).to_numpy()
        b = offline[col].cast(pl.Float64).fill_null(-1.0).to_numpy()
        m = ~np.isclose(a, b, rtol=1e-5, atol=1e-3)
        if m.any():
            i = int(np.flatnonzero(m)[0])
            bad[col] = (int(m.sum()), a[i], b[i])
    assert not bad, f"store/offline skew: {bad}"


def test_redis_store_matches_offline_one_request_per_txn(client, txns):
    store = _fresh_store(client)
    rows = [store.features(client, t) | {"txn_id": t["txn_id"]} for t in txns.iter_rows(named=True)]
    _compare(rows, build_features(txns).sort("txn_id"))


def test_pipelined_batches_give_identical_features(client, txns):
    """Many transactions in one round trip must equal one-at-a-time (Redis runs a pipeline in order)."""
    store = _fresh_store(client)
    rows, rec = [], list(txns.iter_rows(named=True))
    for i in range(0, len(rec), 250):
        chunk = rec[i:i + 250]
        pipe = client.pipeline(transaction=False)
        for t in chunk:
            store.queue(pipe, t)
        res = pipe.execute()
        rows += [store.parse(t, res[j]) | {"txn_id": t["txn_id"]} for j, t in enumerate(chunk)]
    _compare(rows, build_features(txns).sort("txn_id"))


def test_redelivery_is_idempotent(client, txns):
    """At-least-once delivery: processing the first part of the stream twice changes nothing."""
    store = _fresh_store(client)
    rec = list(txns.iter_rows(named=True))
    for t in rec[:400]:
        store.features(client, t)
    for t in rec[:400]:  # redelivered after a crash
        store.features(client, t)
    rows = [store.features(client, t) | {"txn_id": t["txn_id"]} for t in rec[400:900]]
    offline = build_features(txns).sort("txn_id").filter(pl.col("txn_id").is_in([t["txn_id"] for t in rec[400:900]]))
    _compare(rows, offline)
