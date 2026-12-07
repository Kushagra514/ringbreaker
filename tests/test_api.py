"""API end to end against a real Redis: scores equal offline batch scores; bad input is rejected."""

import os
import uuid

import lightgbm as lgb
import json
import numpy as np
import pytest
import redis
from fastapi.testclient import TestClient

from ringbreaker.baselines import _matrix, run_baselines
from ringbreaker.data import load_transactions
from ringbreaker.features import build_features
from ringbreaker.replay import to_message
from ringbreaker.simulate import SimConfig, simulate, write_csv

URL = os.environ.get("REDIS_URL", "redis://127.0.0.1:6390/0")


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    try:
        redis.Redis.from_url(URL).ping()
    except redis.exceptions.ConnectionError:
        pytest.skip(f"no Redis at {URL}")
    root = tmp_path_factory.mktemp("api")
    csv = root / "sim.csv"
    write_csv(simulate(SimConfig(n_accounts=1200, days=10, n_operations=30, seed=9)), csv)
    run_baselines(csv, root / "models", root / "cache")
    return csv, root / "models"


@pytest.fixture()
def client(trained, monkeypatch):
    _, models = trained
    monkeypatch.setenv("MODEL_DIR", str(models))
    monkeypatch.setenv("REDIS_URL", URL)
    monkeypatch.setenv("REDIS_NAMESPACE", f"api{uuid.uuid4().hex[:8]}")
    from ringbreaker.service import app

    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_api_scores_equal_offline_scores(client, trained):
    csv, models = trained
    meta = json.loads((models / "B2_lgbm_graph.meta.json").read_text())
    booster = lgb.Booster(model_file=str(models / "B2_lgbm_graph.txt"))
    txns = load_transactions(csv).head(1500)
    full = build_features(load_transactions(csv)).sort("txn_id").head(1500)
    offline = booster.predict(_matrix(full, meta["features"], meta["fmt_vocab"]))
    online = []
    for t in txns.iter_rows(named=True):
        r = client.post("/score", json=to_message(t))
        assert r.status_code == 200, r.text
        online.append(r.json()["score"])
    np.testing.assert_allclose(online, offline, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("patch", [{"amount": -5}, {"amount": 0}, {"ts": "not-a-date"}, {"src": ""}, {"txn_id": ""}])
def test_bad_input_is_rejected(client, trained, patch):
    csv, _ = trained
    msg = to_message(next(load_transactions(csv).head(1).iter_rows(named=True))) | patch
    assert client.post("/score", json=msg).status_code == 422


def test_timezone_aware_timestamps_are_normalised(client, trained):
    csv, _ = trained
    msg = to_message(next(load_transactions(csv).head(1).iter_rows(named=True)))
    msg["ts"] = msg["ts"] + "+05:30"
    assert client.post("/score", json=msg).status_code == 200


def test_metrics_exposed(client):
    assert "rb_api_score_seconds" in client.get("/metrics/").text
