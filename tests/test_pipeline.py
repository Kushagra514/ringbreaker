from datetime import timedelta

import numpy as np
import polars as pl
import pytest

from ringbreaker.data import assign_split, load_transactions, temporal_split
from ringbreaker.evaluate import best_f1_threshold, evaluate, precision_at_k
from ringbreaker.features import B2_FEATURES, build_features
from ringbreaker.simulate import SimConfig, simulate, write_csv


@pytest.fixture(scope="module")
def txns(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "sim.csv"
    write_csv(simulate(SimConfig(n_accounts=800, days=10, n_operations=15, seed=3)), path)
    return load_transactions(path)


@pytest.fixture(scope="module")
def feats(txns):
    return build_features(txns)


def test_loader_roundtrip(txns):
    assert txns["txn_id"].to_list() == list(range(len(txns)))
    assert txns["ts"].is_sorted()
    assert txns["label"].sum() > 0
    assert txns["src"].str.contains("_").all()  # account keys are bank-qualified


def test_every_transaction_gets_all_features(txns, feats):
    assert len(feats) == len(txns)
    missing = [c for c in B2_FEATURES if c not in feats.columns]
    assert not missing


def test_features_match_brute_force(txns, feats):
    """Recompute a few window features the slow, obvious way for random transactions."""
    rng = np.random.default_rng(0)
    for txn_id in rng.choice(len(txns), size=40, replace=False):
        row = txns.row(int(txn_id), named=True)
        f = feats.filter(pl.col("txn_id") == int(txn_id)).row(0, named=True)
        past = txns.filter((pl.col("ts") < row["ts"]) & (pl.col("ts") >= row["ts"] - timedelta(hours=24)))
        src_out = past.filter(pl.col("src") == row["src"])
        src_in = past.filter(pl.col("dst") == row["src"])
        dst_in = past.filter(pl.col("dst") == row["dst"])
        assert f["src_out_cnt_24h"] == len(src_out)
        assert f["src_out_sum_24h"] == pytest.approx(src_out["amount"].sum())
        assert f["src_in_sum_24h"] == pytest.approx(src_in["amount"].sum())
        assert f["dst_in_uniq_24h"] == dst_in["src"].n_unique()
        prior_pair = txns.filter(
            (pl.col("src") == row["src"]) & (pl.col("dst") == row["dst"]) & (pl.col("ts") < row["ts"])
        )
        assert f["pair_prior_cnt"] == len(prior_pair)


def test_no_future_leakage(txns, feats):
    """Features of early transactions must not change when all later data is removed."""
    cut = txns["ts"][len(txns) // 2]
    truncated = build_features(txns.filter(pl.col("ts") < cut))
    full = feats.filter(pl.col("ts") < cut)
    cols = [c for c in B2_FEATURES if c != "fmt"]
    a = truncated.select(cols).fill_null(-1).to_numpy()
    b = full.select(cols).fill_null(-1).to_numpy()
    np.testing.assert_allclose(a, b, rtol=1e-9)


def test_temporal_split_is_ordered(txns):
    df = assign_split(txns, temporal_split(txns))
    last = {s: df.filter(pl.col("split") == s)["ts"] for s in ("train", "val", "test")}
    assert last["train"].max() < last["val"].min()
    assert last["val"].max() < last["test"].min()


def test_metrics():
    y = np.array([0, 0, 1, 0, 1, 0, 0, 0])
    s = np.array([0.1, 0.2, 0.9, 0.3, 0.8, 0.85, 0.0, 0.05])
    assert precision_at_k(y, s, 2) == 0.5
    t = best_f1_threshold(y, s)
    r = evaluate(y, s, t)
    assert r["recall"] == 1.0 and r["precision"] == pytest.approx(2 / 3)
