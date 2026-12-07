"""Training/serving parity: the streaming engine must reproduce the offline features exactly."""

import numpy as np
import polars as pl
import pytest

from ringbreaker.data import load_transactions
from ringbreaker.features import B2_FEATURES, build_features
from ringbreaker.online import OnlineFeatureEngine
from ringbreaker.simulate import SimConfig, simulate, write_csv


@pytest.fixture(scope="module")
def txns(tmp_path_factory):
    path = tmp_path_factory.mktemp("parity") / "sim.csv"
    write_csv(simulate(SimConfig(n_accounts=600, days=9, n_operations=12, seed=11)), path)
    return load_transactions(path)


def test_online_features_match_offline(txns):
    offline = build_features(txns).sort("txn_id")
    engine = OnlineFeatureEngine()
    online_rows = [f | {"txn_id": t["txn_id"]} for t, f in engine.stream(txns.iter_rows(named=True))]
    online = pl.DataFrame(online_rows, infer_schema_length=None).sort("txn_id")
    assert online["txn_id"].to_list() == offline["txn_id"].to_list()

    numeric = [c for c in B2_FEATURES if c != "fmt"]
    mismatches = {}
    for col in numeric:
        a = online[col].cast(pl.Float64).fill_null(-1.0).to_numpy()
        b = offline[col].cast(pl.Float64).fill_null(-1.0).to_numpy()
        # offline stores sums/ratios as float32, so compare at float32 precision
        bad = ~np.isclose(a, b, rtol=1e-5, atol=1e-3)
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            mismatches[col] = (int(bad.sum()), a[i], b[i])
    assert not mismatches, f"online/offline skew: {mismatches}"
    assert (online["fmt"] == offline["fmt"].cast(pl.Utf8)).all()
