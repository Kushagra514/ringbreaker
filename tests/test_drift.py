import numpy as np

from ringbreaker.drift import ALARM, DriftMonitor, ScoreReference, psi


def _scores(rng, n, a=0.3, b=40):
    """Skewed like real fraud scores: almost everything near 0, a thin tail near 1."""
    return rng.beta(a, b, n)


def test_psi_is_near_zero_for_the_same_distribution():
    rng = np.random.default_rng(0)
    assert psi(_scores(rng, 50_000), _scores(rng, 50_000)) < 0.02


def test_psi_alarms_on_a_shifted_distribution():
    rng = np.random.default_rng(1)
    assert psi(_scores(rng, 50_000), _scores(rng, 50_000, a=1.0, b=15)) > ALARM


def test_reference_roundtrip_and_alert_rate(tmp_path):
    rng = np.random.default_rng(2)
    ref_scores = _scores(rng, 20_000)
    ref = ScoreReference.fit(ref_scores, threshold=0.2)
    ref.save(tmp_path / "ref.json")
    again = ScoreReference.load(tmp_path / "ref.json")
    assert again.edges == ref.edges and again.alert_rate == ref.alert_rate
    assert abs(again.alert_rate - float((ref_scores >= 0.2).mean())) < 1e-12


def test_monitor_is_silent_until_it_has_enough_samples_then_detects_drift():
    rng = np.random.default_rng(3)
    ref_scores = _scores(rng, 50_000)
    ref = ScoreReference.fit(ref_scores, threshold=float(np.quantile(ref_scores, 0.99)))  # ~1% alert rate
    mon = DriftMonitor(ref, window=5000, min_samples=1000)
    mon.update(_scores(rng, 500))
    assert np.isnan(mon.stats()["psi"])
    mon.update(_scores(rng, 4500))
    ok = mon.stats()
    assert ok["psi"] < 0.1 and 0.5 < ok["alert_rate_ratio"] < 2
    mon.update(_scores(rng, 5000, a=1.0, b=15))  # the window now holds only drifted scores
    bad = mon.stats()
    assert bad["psi"] > ALARM and bad["alert_rate_ratio"] > 2
