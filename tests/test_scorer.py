"""End-to-end serving parity: real-time scores must equal offline batch scores."""

import json
from datetime import datetime

import lightgbm as lgb
import numpy as np
import pytest

from ringbreaker.baselines import _matrix, run_baselines
from ringbreaker.data import load_transactions
from ringbreaker.features import build_features
from ringbreaker.scorer import Scorer, benchmark
from ringbreaker.simulate import SimConfig, simulate, write_csv


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("serve")
    csv = root / "sim.csv"
    write_csv(simulate(SimConfig(n_accounts=1500, days=12, n_operations=40, seed=5)), csv)
    run_baselines(csv, root / "models", root / "cache")
    return csv, root / "models"


def test_realtime_scores_equal_offline_scores(trained):
    csv, models = trained
    meta = json.loads((models / "B2_lgbm_graph.meta.json").read_text())
    booster = lgb.Booster(model_file=str(models / "B2_lgbm_graph.txt"))
    txns = load_transactions(csv)
    offline = booster.predict(_matrix(build_features(txns).sort("txn_id"), meta["features"], meta["fmt_vocab"]))

    scorer = Scorer(models, "B2_lgbm_graph")
    online = {}
    batch = []
    for t in txns.iter_rows(named=True):
        if batch and t["ts"] != batch[0]["ts"]:
            online.update({o["txn_id"]: o["score"] for o in scorer.score_batch(batch)})
            batch = []
        batch.append(t)
    online.update({o["txn_id"]: o["score"] for o in scorer.score_batch(batch)})

    online_arr = np.array([online[i] for i in txns["txn_id"].to_list()])
    np.testing.assert_allclose(online_arr, offline, rtol=1e-4, atol=1e-6)


def test_benchmark_reports_latency(trained):
    csv, models = trained
    r = benchmark(csv, models, limit=5_000)
    assert r["transactions"] == 5_000
    assert 0 < r["latency_ms"]["p50"] <= r["latency_ms"]["p99"]
    assert r["throughput_tps"] > 0


def test_unknown_payment_format_does_not_crash(trained):
    _, models = trained
    scorer = Scorer(models, "B2_lgbm_graph")
    txn = {"txn_id": 0, "ts": datetime(2026, 1, 1),
           "src": 1, "dst": 2, "src_bank": "001", "dst_bank": "002", "amount": 1000.0, "amount_raw": 1000.0,
           "pay_ccy": "Indian Rupee", "recv_ccy": "Indian Rupee", "fmt": "CarrierPigeon"}
    out = scorer.score_batch([txn])
    assert 0.0 <= out[0]["score"] <= 1.0
