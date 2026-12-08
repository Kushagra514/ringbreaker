"""Ring mining, shape detection, explanations and the console API."""

import json
from datetime import datetime, timedelta

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

from ringbreaker.console import create_app
from ringbreaker.explain import contributions, describe, top_reasons
from ringbreaker.rings import RingParams, describe_ring, link_edges, mine_rings

T0 = datetime(2026, 1, 1)


def edges(rows):
    """rows: (src, dst, hours_from_start, score, label)"""
    return pl.DataFrame({
        "txn_id": list(range(len(rows))), "ts": [T0 + timedelta(hours=r[2]) for r in rows],
        "src": [r[0] for r in rows], "dst": [r[1] for r in rows], "amount": [100.0 * (i + 1) for i, _ in enumerate(rows)],
        "label": [r[4] for r in rows], "score": [r[3] for r in rows],
    }).with_columns(pl.col("score").cast(pl.Float32))


def test_link_edges_needs_shared_account_and_small_gap():
    src = np.array([1, 2, 7, 3]); dst = np.array([2, 3, 8, 4]); t = np.array([0, 3600, 0, 100 * 3600])
    c = link_edges(src, dst, t, delta_s=3 * 3600)
    assert c[0] == c[1]  # share account 2, 1h apart
    assert c[2] not in (c[0], c[1])  # no shared account
    assert c[3] != c[1]  # shares account 3 but 99h later


def test_mine_rings_requires_alert_and_min_size():
    df = edges([(1, 2, 0, 0.9, 1), (2, 3, 1, 0.2, 1), (3, 4, 2, 0.2, 1),  # ring with an alert + weak hops
                (10, 11, 0, 0.2, 0), (11, 12, 1, 0.2, 0), (12, 13, 2, 0.2, 0),  # weak only: no alert
                (20, 21, 0, 0.9, 0)])  # lone alert: below min_edges
    mined, _ = mine_rings(df, RingParams(edge_threshold=0.1, delta_h=6, min_edges=3, alert_threshold=0.5))
    rid = mined["ring_id"].to_list()
    assert rid[:3] == [0, 0, 0] and set(rid[3:]) == {-1}


def test_describe_ring_finds_time_respecting_cycle_only():
    cyc = describe_ring(edges([(1, 2, 0, .9, 1), (2, 3, 1, .9, 1), (3, 1, 2, .9, 1)]))
    assert cyc["shape"] == "cycle" and sorted(cyc["cycles"][0]) == [1, 2, 3]
    backwards = describe_ring(edges([(1, 2, 3, .9, 1), (2, 3, 2, .9, 1), (3, 1, 1, .9, 1)]))
    assert backwards["shape"] != "cycle"  # the loop exists on paper but money cannot flow that way in time


def test_describe_ring_shapes():
    chain = describe_ring(edges([(1, 2, 0, .9, 1), (2, 3, 1, .9, 1), (3, 4, 2, .9, 1)]))
    fan_in = describe_ring(edges([(i, 99, i, .9, 1) for i in range(1, 6)]))
    sg = describe_ring(edges([(0, i, 0, .9, 1) for i in range(1, 5)] + [(i, 9, 2, .9, 1) for i in range(1, 5)]))
    assert (chain["shape"], chain["longest_path"]) == ("chain", 3)
    assert fan_in["shape"] == "fan-in" and fan_in["fan_in"] == 5
    assert sg["shape"] == "scatter-gather"


def test_treeshap_contributions_add_up_to_the_raw_score():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 4)).astype(np.float32); y = (X[:, 0] + X[:, 1] > 0.5).astype(int)
    m = lgb.train({"objective": "binary", "verbose": -1, "num_leaves": 7}, lgb.Dataset(X, y), 30)
    C = contributions(m, X[:50])
    assert np.allclose(C.sum(axis=1), m.predict(X[:50], raw_score=True), atol=1e-5)
    r = top_reasons(C[0], X[0], ["a", "b", "c", "d"], None, k=2)
    assert len(r) <= 2 and all(x["contribution"] > 0 for x in r)


def test_describe_is_safe_for_every_template():
    for name in ("weekday", "hour", "fmt", "src_passthrough_1h", "dst_in_uniq_24h", "src_out_sum_7d", "src_age_h",
                 "amount_vs_src_in_24h", "pair_prior_cnt", "something_new"):
        assert isinstance(describe(name, 3.0, ["UPI", "NEFT", "Card", "IMPS", "x"]), str)
    assert "not available" in describe("hour", float("nan"))


@pytest.fixture()
def client(tmp_path):
    ring = describe_ring(edges([(1, 2, 0, .9, 1), (2, 3, 1, .8, 1), (3, 1, 2, .7, 1)]))
    cases = {"dataset": "t", "generated": "now", "params": {}, "alert_threshold": 0.5, "summary": {},
             "rings": [{"id": 0, **ring, "edges": [], "nodes": []}, {"id": 1, **ring, "shape": "chain", "edges": [], "nodes": []}]}
    p = tmp_path / "c.json"; p.write_text(json.dumps(cases))
    return TestClient(create_app(str(p)))


def test_console_api(client):
    assert client.get("/api/summary").json()["n_rings"] == 2
    assert client.get("/api/rings?shape=chain").json()["total"] == 1
    assert client.get("/api/rings/0").json()["shape"] == "cycle"
    assert client.get("/api/rings/99").status_code == 404
    assert client.get("/api/rings?sort=bogus").status_code == 422
    assert "RingBreaker" in client.get("/").text
