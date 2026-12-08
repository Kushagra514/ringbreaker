import numpy as np
from sklearn.metrics import average_precision_score

from ringbreaker.stats import Ranked, block_ids, bootstrap, prf, seed_summary


def _data(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.05).astype(int)
    score = rng.normal(size=n) + 2.0 * y
    return y, score


def test_weighted_ap_matches_sklearn_with_unit_weights():
    y, s = _data()
    assert abs(Ranked(y, s).ap(np.ones(len(y))) - average_precision_score(y, s)) < 1e-9


def test_integer_weights_equal_repeating_rows():
    y, s = _data(1000)
    w = np.random.default_rng(1).integers(0, 4, len(y)).astype(float)
    rep = np.repeat(np.arange(len(y)), w.astype(int))
    assert abs(Ranked(y, s).ap(w) - average_precision_score(y[rep], s[rep])) < 1e-9
    flagged = s > 1.0
    p, r, f1 = prf(y, flagged, w)
    tp = (flagged[rep] & (y[rep] == 1)).sum()
    assert abs(p - tp / flagged[rep].sum()) < 1e-12 and abs(r - tp / y[rep].sum()) < 1e-12


def test_block_ids_are_contiguous_and_dense():
    t = np.array([0, 10, 3600 * 7, 3600 * 7 + 5, 3600 * 30])
    assert block_ids(t, 6).tolist() == [0, 0, 1, 1, 2]


def test_paired_difference_is_zero_for_identical_models_and_positive_for_a_better_one():
    y, s = _data(6000)
    blocks = np.arange(len(y)) // 100
    good = {"score": s, "flagged": s > 1.0}
    same = {"score": s, "flagged": s > 1.0}
    worse = {"score": s - 2.0 * y * 0.8, "flagged": (s - 2.0 * y * 0.8) > 1.0}
    out = bootstrap(y, blocks, {"a": [good], "b": [same], "c": [worse]}, [("a", "b"), ("a", "c")], n_boot=200)
    assert out["differences"]["a - b"]["pr_auc"]["lo"] == out["differences"]["a - b"]["pr_auc"]["hi"] == 0.0
    d = out["differences"]["a - c"]["f1"]
    assert d["lo"] > 0 and d["p_le_0"] == 0.0


def test_seed_summary_interval_contains_mean():
    s = seed_summary([0.60, 0.64, 0.62, 0.66, 0.58])
    assert s["n"] == 5 and abs(s["mean"] - 0.62) < 1e-12
    assert s["ci95_mean"][0] < s["mean"] < s["ci95_mean"][1]
