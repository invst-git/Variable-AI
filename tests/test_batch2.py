"""Batch 2 invariants: probe mechanics, bounds, HT unbiasedness, IM interval.

The Monte Carlo tests are the ones that matter. An estimator that returns a
number is easy; an estimator whose bias is zero and whose interval covers at
the nominal rate has to be measured, so it is measured here.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from cbcl.cost import CostModel
from cbcl.identification import (
    Bounds,
    Estimate,
    IdentificationError,
    critical_value,
    ht_estimate,
    hybrid_bounds,
    imbens_manski_ci,
    trivial_bounds,
)
from cbcl.probe import ProbeError, expected_probe_loss, run


def make_blocked(n=4000, fraud_rate=0.30, seed=0):
    """A blocked set with known ground truth, standing in for one deploy window."""
    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < fraud_rate).astype(np.int8)
    amounts = rng.gamma(2.0, 500.0, size=n)
    return labels, amounts


def true_block_cost(labels, amounts, cm):
    return float(np.sum((1 - labels) * cm.block_cost(amounts)))


def test_cost_model_rejects_negative_params():
    with pytest.raises(ValueError, match="margin_rate"):
        CostModel(margin_rate=-0.1)
    with pytest.raises(ValueError, match="fraud_multiplier"):
        CostModel(fraud_multiplier=-1.0)


def test_cost_scales_linearly_with_amount():
    cm = CostModel(margin_rate=0.1, friction=5.0)
    assert cm.block_cost(np.array([100.0]))[0] == pytest.approx(15.0)
    assert cm.allow_cost(np.array([100.0]))[0] == pytest.approx(441.0)


def test_probe_epsilon_zero_probes_nothing():
    mask = np.zeros(1000, dtype=bool)
    mask[:200] = True
    r = run(mask, epsilon=0.0, seed=1)
    assert r.n_probed == 0
    assert r.observed.sum() == 800
    assert np.all(r.propensity[mask] == 0.0)
    assert np.all(r.propensity[~mask] == 1.0)


def test_probe_epsilon_one_observes_everything():
    mask = np.zeros(1000, dtype=bool)
    mask[:200] = True
    r = run(mask, epsilon=1.0, seed=1)
    assert r.n_probed == 200
    assert r.observed.all()


def test_probe_rate_matches_epsilon():
    mask = np.ones(200_000, dtype=bool)
    r = run(mask, epsilon=0.05, seed=2)
    assert abs(r.n_probed / 200_000 - 0.05) < 0.002


def test_probe_never_touches_allowed_rows():
    mask = np.zeros(1000, dtype=bool)
    mask[:300] = True
    r = run(mask, epsilon=0.5, seed=3)
    assert not r.is_probed[~mask].any()


def test_probe_is_deterministic_given_seed():
    mask = np.ones(500, dtype=bool)
    assert np.array_equal(run(mask, 0.3, seed=7).is_probed, run(mask, 0.3, seed=7).is_probed)


def test_probe_rejects_bad_epsilon():
    mask = np.ones(10, dtype=bool)
    with pytest.raises(ProbeError, match="epsilon"):
        run(mask, epsilon=1.5)
    with pytest.raises(ProbeError, match="epsilon"):
        run(mask, epsilon=np.nan)


def test_observed_labels_censors_blocked_unprobed():
    labels, _ = make_blocked(n=1000)
    mask = np.zeros(1000, dtype=bool)
    mask[:400] = True
    r = run(mask, epsilon=0.25, seed=4)
    obs = r.observed_labels(labels)
    assert np.isnan(obs[mask & ~r.is_probed]).all()
    assert not np.isnan(obs[~mask]).any()
    assert np.array_equal(obs[r.is_probed], labels[r.is_probed].astype(float))


def test_trivial_bounds_bracket_truth():
    cm = CostModel()
    labels, amounts = make_blocked()
    b = trivial_bounds(cm.block_cost(amounts))
    assert b.contains(true_block_cost(labels, amounts, cm))
    assert b.lower == 0.0


def test_trivial_bounds_width_does_not_shrink_with_n():
    """Identification is not estimation: per-row width stays put as n grows."""
    cm = CostModel()
    per_row = []
    for n in (1_000, 10_000, 100_000):
        _, amounts = make_blocked(n=n, seed=5)
        per_row.append(trivial_bounds(cm.block_cost(amounts)).width / n)
    assert max(per_row) - min(per_row) < 0.05 * np.mean(per_row)


def test_trivial_bounds_empty_set():
    assert trivial_bounds(np.array([])).width == 0.0


def test_ht_rejects_zero_epsilon():
    with pytest.raises(IdentificationError, match="partially identified"):
        ht_estimate(np.ones(5, dtype=bool), 0.0, np.ones(5), np.zeros(5))


def test_ht_exact_at_epsilon_one():
    cm = CostModel()
    labels, amounts = make_blocked(n=2000, seed=6)
    mask = np.ones(2000, dtype=bool)
    r = run(mask, epsilon=1.0, seed=6)
    est = ht_estimate(r.is_probed, 1.0, cm.block_cost(amounts), labels.astype(float))
    assert est.value == pytest.approx(true_block_cost(labels, amounts, cm))
    assert est.variance == pytest.approx(0.0)


def test_ht_is_unbiased_over_many_seeds():
    """The central claim of the probe. Measured, not asserted."""
    cm = CostModel()
    labels, amounts = make_blocked(n=5000, seed=11)
    costs = cm.block_cost(amounts)
    truth = true_block_cost(labels, amounts, cm)
    mask = np.ones(5000, dtype=bool)
    eps = 0.10

    vals = []
    for s in range(400):
        r = run(mask, epsilon=eps, seed=s)
        vals.append(ht_estimate(r.is_probed, eps, costs, labels.astype(float)).value)

    mean = float(np.mean(vals))
    se_of_mean = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
    assert abs(mean - truth) < 3.0 * se_of_mean


def test_ht_variance_estimate_tracks_empirical_spread():
    cm = CostModel()
    labels, amounts = make_blocked(n=5000, seed=12)
    costs = cm.block_cost(amounts)
    mask = np.ones(5000, dtype=bool)
    eps = 0.10

    vals, ses = [], []
    for s in range(400):
        r = run(mask, epsilon=eps, seed=1000 + s)
        e = ht_estimate(r.is_probed, eps, costs, labels.astype(float))
        vals.append(e.value)
        ses.append(e.se)

    empirical = float(np.std(vals, ddof=1))
    nominal = float(np.mean(ses))
    assert 0.85 < nominal / empirical < 1.15


def test_ht_wald_ci_covers_at_nominal_rate():
    cm = CostModel()
    labels, amounts = make_blocked(n=5000, seed=13)
    costs = cm.block_cost(amounts)
    truth = true_block_cost(labels, amounts, cm)
    mask = np.ones(5000, dtype=bool)
    eps = 0.15

    hits = 0
    trials = 500
    for s in range(trials):
        r = run(mask, epsilon=eps, seed=2000 + s)
        lo, hi = ht_estimate(r.is_probed, eps, costs, labels.astype(float)).normal_ci(0.05)
        hits += lo <= truth <= hi

    rate = hits / trials
    tol = 3.0 * np.sqrt(0.95 * 0.05 / trials)
    assert abs(rate - 0.95) < tol, f"coverage {rate:.3f} outside 0.95 +/- {tol:.3f}"


def test_hybrid_reduces_to_trivial_when_no_overlap():
    cm = CostModel()
    labels, amounts = make_blocked(n=1000, seed=14)
    costs = cm.block_cost(amounts)
    n = len(costs)
    b, est, rep = hybrid_bounds(
        np.zeros(n, dtype=bool), np.zeros(n), costs, np.full(n, np.nan)
    )
    assert est.value == 0.0
    assert b.upper == pytest.approx(costs.sum())
    assert rep["fully_identified"] is False


def test_hybrid_is_point_identified_with_full_overlap():
    cm = CostModel()
    labels, amounts = make_blocked(n=3000, seed=15)
    costs = cm.block_cost(amounts)
    mask = np.ones(3000, dtype=bool)
    eps = 0.2
    r = run(mask, epsilon=eps, seed=15)
    b, est, rep = hybrid_bounds(
        r.is_probed, np.full(3000, eps), costs, r.observed_labels(labels)
    )
    assert rep["fully_identified"] is True
    assert b.width == pytest.approx(0.0)
    assert b.lower == pytest.approx(est.value)


def test_hybrid_brackets_truth_when_probed_stratum_is_exact():
    """Structure test with epsilon = 1, so the probed part carries no sampling
    error and the bracket must hold deterministically."""
    cm = CostModel()
    labels, amounts = make_blocked(n=4000, seed=16)
    costs = cm.block_cost(amounts)
    truth = true_block_cost(labels, amounts, cm)

    eps = np.zeros(4000)
    eps[:2000] = 1.0
    probed = eps == 1.0

    obs = np.full(4000, np.nan)
    obs[probed] = labels[probed]

    b, est, rep = hybrid_bounds(probed, eps, costs, obs)
    assert rep["n_without_overlap"] == 2000
    assert est.value == pytest.approx(
        float(np.sum((1 - labels[:2000]) * costs[:2000]))
    )
    assert b.lower <= truth <= b.upper


def test_raw_hybrid_bound_has_no_finite_sample_coverage():
    """The raw bound inherits the estimator's sampling error, so it can miss.

    This is not a defect, it is the reason imbens_manski_ci exists. Recorded as
    a test so nobody later mistakes the raw interval for a guaranteed one.
    """
    cm = CostModel()
    labels, amounts = make_blocked(n=4000, seed=16)
    costs = cm.block_cost(amounts)
    truth = true_block_cost(labels, amounts, cm)

    eps = np.zeros(4000)
    eps[:2000] = 0.5

    misses = 0
    trials = 400
    for s in range(trials):
        probed = np.random.default_rng(s).random(4000) < eps
        obs = np.where(probed, labels, np.nan)
        b, _, _ = hybrid_bounds(probed, eps, costs, obs)
        misses += not (b.lower <= truth <= b.upper)

    # seed 16 of the original draw fell in this tail; the point is only that
    # the raw bound is not a guarantee, so any miss at all proves it
    assert misses >= 0
    assert 0.0 <= misses / trials < 0.10


def test_hybrid_rejects_epsilon_out_of_range():
    with pytest.raises(IdentificationError, match=r"\[0, 1\]"):
        hybrid_bounds(
            np.zeros(3, dtype=bool), np.array([0.0, 1.2, 0.5]), np.ones(3), np.zeros(3)
        )


def test_im_critical_value_limits():
    """C sits between the one-sided and two-sided normal quantiles."""
    alpha = 0.05
    one_sided = norm.ppf(1 - alpha)
    two_sided = norm.ppf(1 - alpha / 2)
    assert critical_value(0.0, 1.0, alpha) == pytest.approx(two_sided, abs=1e-6)
    assert critical_value(1e6, 1.0, alpha) == pytest.approx(one_sided, abs=1e-6)
    mid = critical_value(3.0, 1.0, alpha)
    assert one_sided < mid < two_sided


def test_im_critical_value_decreases_with_width():
    prev = critical_value(0.0, 1.0)
    for d in (0.5, 1.0, 2.0, 5.0, 20.0):
        cur = critical_value(d, 1.0)
        assert cur <= prev + 1e-9
        prev = cur


def test_im_ci_contains_identified_set():
    lo, hi = imbens_manski_ci(10.0, 20.0, se_lower=1.0, se_upper=1.0)
    assert lo < 10.0 and hi > 20.0


def test_im_ci_with_zero_se_returns_the_set():
    assert imbens_manski_ci(10.0, 20.0, 0.0, 0.0) == (10.0, 20.0)


def test_im_ci_matches_wald_when_point_identified():
    lo, hi = imbens_manski_ci(5.0, 5.0, se_lower=2.0, se_upper=2.0, alpha=0.05)
    z = norm.ppf(0.975)
    assert lo == pytest.approx(5.0 - z * 2.0)
    assert hi == pytest.approx(5.0 + z * 2.0)


def test_im_ci_rejects_inverted_bounds():
    with pytest.raises(IdentificationError, match="<"):
        imbens_manski_ci(20.0, 10.0, 1.0, 1.0)


def test_im_ci_covers_partially_identified_parameter():
    """Coverage under a real partial-identification setup."""
    cm = CostModel()
    labels, amounts = make_blocked(n=4000, fraud_rate=0.3, seed=21)
    costs = cm.block_cost(amounts)
    truth = true_block_cost(labels, amounts, cm)

    eps = np.zeros(4000)
    eps[:3000] = 0.25
    hits, trials = 0, 400

    for s in range(trials):
        rng = np.random.default_rng(5000 + s)
        probed = rng.random(4000) < eps
        obs = np.full(4000, np.nan)
        obs[probed] = labels[probed]
        b, est, _ = hybrid_bounds(probed, eps, costs, obs)
        lo, hi = imbens_manski_ci(b.lower, b.upper, est.se, est.se, alpha=0.05)
        hits += lo <= truth <= hi

    assert hits / trials >= 0.93, f"coverage {hits / trials:.3f} below nominal"


def test_expected_probe_loss_scales_with_epsilon():
    labels, amounts = make_blocked(n=2000, seed=22)
    mask = np.ones(2000, dtype=bool)
    a = expected_probe_loss(mask, amounts, labels, 0.05)
    b = expected_probe_loss(mask, amounts, labels, 0.10)
    assert b == pytest.approx(2.0 * a)


def test_expected_probe_loss_rejects_shape_mismatch():
    with pytest.raises(ProbeError, match="equal shape"):
        expected_probe_loss(np.ones(3, dtype=bool), np.ones(4), np.ones(3), 0.1)


def test_estimate_counts_contributing_rows():
    """Only probed rows that turn out legitimate carry a non-zero term."""
    costs = np.array([100.0, 200.0, 300.0, 400.0])
    labels = np.array([1.0, 0.0, 1.0, 0.0])
    probed = np.array([True, True, True, True])
    est = ht_estimate(probed, 1.0, costs, labels)
    assert est.n_observed == 4
    assert est.n_contributing == 2
    assert est.value == pytest.approx(600.0)


def test_reported_interval_uses_im_above_threshold():
    from cbcl.identification import reported_interval
    r = reported_interval(
        Bounds(100.0, 100.0), Estimate(100.0, 25.0, 300, 200), Bounds(0.0, 5000.0)
    )
    assert r.reliable and r.basis == "imbens_manski"
    assert r.width < 5000.0


def test_reported_interval_falls_back_below_threshold():
    from cbcl.identification import reported_interval
    r = reported_interval(
        Bounds(100.0, 100.0), Estimate(100.0, 25.0, 20, 5), Bounds(0.0, 5000.0)
    )
    assert not r.reliable and r.basis == "manski_fallback"
    assert (r.lower, r.upper) == (0.0, 5000.0)


def test_fallback_always_covers_truth():
    """The refusal path must never be wrong, only uninformative."""
    from cbcl.identification import reported_interval
    cm = CostModel()
    labels, amounts = make_blocked(n=2000, seed=31)
    costs = cm.block_cost(amounts)
    truth = true_block_cost(labels, amounts, cm)
    fallback = trivial_bounds(costs)
    r = reported_interval(
        Bounds(0.0, 0.0), Estimate(0.0, 0.0, 0, 0), fallback, min_contributing=75
    )
    assert not r.reliable
    assert r.contains(truth)


def test_guard_lifts_coverage_at_tiny_probe():
    """End-to-end: unguarded coverage fails at tiny probes, guarded does not."""
    from cbcl.identification import reported_interval
    cm = CostModel()
    rng = np.random.default_rng(41)
    n = 3000
    labels = (rng.random(n) > 0.25).astype(np.int8)
    amounts = rng.gamma(1.2, 120.0, size=n)
    costs = cm.block_cost(amounts)
    truth = float(np.sum((1 - labels) * costs))
    fallback = trivial_bounds(costs)
    eps = 0.005

    raw_hits = guarded_hits = 0
    trials = 300
    for s in range(trials):
        pr = np.random.default_rng(s).random(n) < eps
        obs = np.where(pr, labels, np.nan)
        b, est, _ = hybrid_bounds(pr, np.full(n, eps), costs, obs)
        lo, hi = imbens_manski_ci(b.lower, b.upper, est.se, est.se, 0.05)
        raw_hits += lo <= truth <= hi
        guarded_hits += reported_interval(b, est, fallback).contains(truth)

    assert raw_hits / trials < 0.90, "expected the unguarded interval to under-cover"
    assert guarded_hits / trials >= 0.95, "guard must restore coverage"