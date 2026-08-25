"""Batch 4 invariants: cost weights, calibration, Bayes rule, F1 matching.

The load-bearing test is test_bayes_threshold_minimises_cost_numerically. It
checks the derived rule against a brute-force sweep over thresholds. If the
derivation of p_star is wrong, some other threshold achieves a lower expected
cost and the test fails.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cbcl.cost import CostModel
from cbcl.costsens import (
    CostSensitiveError,
    bayes_mask,
    bayes_threshold,
    cost_weights,
    expected_cost,
    f1_of,
    fit,
    realized_cost,
    savings,
    mask_at_rate,
    rate_for_f1,
)
from cbcl.schema import AMOUNT, LABEL, TIME, TXN_ID, finalize


def make_dataset(n=6000, seed=0, fraud_rate=0.05, amount_scale=500.0):
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    noise = rng.normal(size=n)
    score = 2.0 * signal + noise
    cut = np.quantile(score, 1.0 - fraud_rate)
    frame = pd.DataFrame({
        TXN_ID: np.arange(n),
        TIME: np.sort(rng.uniform(0, 1000, size=n)),
        AMOUNT: rng.gamma(1.5, amount_scale, size=n),
        LABEL: (score >= cut).astype(np.int8),
        "f_signal": signal,
        "f_noise": noise,
    })
    return finalize(frame, name="synthetic", time_unit="unit")


def test_bayes_threshold_constant_without_friction():
    """A cancels when both costs are proportional, so p_star is flat."""
    cm = CostModel(margin_rate=0.10, friction=0.0, fraud_multiplier=4.41)
    amounts = np.array([1.0, 100.0, 10_000.0, 1e6])
    p = bayes_threshold(amounts, cm)
    assert np.allclose(p, p[0])
    assert p[0] == pytest.approx(0.10 / (4.41 + 0.10))


def test_bayes_threshold_rises_at_small_amounts_with_friction():
    """A fixed per-customer cost makes blocking small transactions a bad trade."""
    cm = CostModel(margin_rate=0.10, friction=50.0, fraud_multiplier=4.41)
    p = bayes_threshold(np.array([1.0, 100.0, 10_000.0, 1e6]), cm)
    assert np.all(np.diff(p) < 0), "p_star must fall as amount rises"
    assert p[-1] == pytest.approx(0.10 / (4.41 + 0.10), abs=1e-3)


def test_bayes_threshold_handles_zero_cost():
    cm = CostModel(margin_rate=0.0, friction=0.0, fraud_multiplier=0.0)
    assert np.all(bayes_threshold(np.array([0.0, 100.0]), cm) == 1.0)


def test_bayes_threshold_minimises_cost_numerically():
    """The derivation, checked against a brute-force sweep of flat thresholds.

    Scored on expected cost, which is deterministic given p. A grid searched
    against realised cost fits the noise in one draw of labels and beats the
    optimal rule by a fraction of a percent, which says nothing about the rule.
    """
    rng = np.random.default_rng(11)
    n = 200_000
    cm = CostModel(margin_rate=0.10, friction=0.0, fraud_multiplier=4.41)
    p = rng.beta(0.4, 8.0, size=n)
    amounts = rng.gamma(1.5, 400.0, size=n)

    derived = float(bayes_threshold(amounts, cm)[0])
    cost_at = lambda t: expected_cost(p >= t, p, amounts, cm)

    best_grid = min(cost_at(t) for t in np.linspace(0.001, 0.5, 300))
    assert cost_at(derived) <= best_grid * (1.0 + 1e-9)


def test_bayes_rule_optimal_on_expected_cost_with_friction():
    """Amount-dependent rule must beat every flat threshold on expected cost."""
    rng = np.random.default_rng(14)
    n = 100_000
    cm = CostModel(margin_rate=0.10, friction=80.0, fraud_multiplier=4.41)
    p = rng.beta(0.4, 8.0, size=n)
    amounts = rng.gamma(1.1, 300.0, size=n)

    bayes = expected_cost(bayes_mask(p, amounts, cm), p, amounts, cm)
    flat = min(
        expected_cost(p >= t, p, amounts, cm)
        for t in np.linspace(0.001, 0.9, 400)
    )
    assert bayes <= flat * (1.0 + 1e-9)


def test_bayes_rule_beats_flat_threshold_with_friction():
    """With friction the amount-dependent rule must beat every flat threshold."""
    rng = np.random.default_rng(12)
    n = 200_000
    cm = CostModel(margin_rate=0.10, friction=80.0, fraud_multiplier=4.41)
    p = rng.beta(0.4, 8.0, size=n)
    amounts = rng.gamma(1.1, 300.0, size=n)
    labels = (rng.random(n) < p).astype(np.float64)

    bayes = realized_cost(bayes_mask(p, amounts, cm), labels, amounts, cm)["total_cost"]
    flat = min(
        realized_cost(p >= t, labels, amounts, cm)["total_cost"]
        for t in np.linspace(0.001, 0.9, 400)
    )
    assert bayes <= flat * (1.0 + 1e-9)


def test_bayes_mask_scale_monotone():
    cm = CostModel(friction=10.0)
    rng = np.random.default_rng(13)
    p = rng.random(5000)
    amounts = rng.gamma(1.5, 300.0, size=5000)
    low = bayes_mask(p, amounts, cm, scale=0.5).sum()
    mid = bayes_mask(p, amounts, cm, scale=1.0).sum()
    high = bayes_mask(p, amounts, cm, scale=2.0).sum()
    assert low >= mid >= high


def test_bayes_mask_rejects_bad_scale():
    cm = CostModel()
    with pytest.raises(CostSensitiveError, match="scale"):
        bayes_mask(np.array([0.5]), np.array([100.0]), cm, scale=0.0)


def test_cost_weights_normalised_and_ordered():
    cm = CostModel(margin_rate=0.10, friction=0.0, fraud_multiplier=4.41)
    labels = np.array([1.0, 0.0, 1.0, 0.0])
    amounts = np.array([100.0, 100.0, 200.0, 200.0])
    w = cost_weights(labels, amounts, cm)
    assert w.mean() == pytest.approx(1.0)
    # a fraud example costs 4.41x the amount, a legit one only 0.10x
    assert w[0] > w[1]
    assert w[2] > w[0]


def test_cost_weights_reject_all_zero():
    cm = CostModel(margin_rate=0.0, friction=0.0, fraud_multiplier=0.0)
    with pytest.raises(CostSensitiveError, match="all costs are zero"):
        cost_weights(np.array([1.0, 0.0]), np.array([10.0, 10.0]), cm)


def test_cost_weights_reject_shape_mismatch():
    with pytest.raises(CostSensitiveError, match="shape mismatch"):
        cost_weights(np.ones(3), np.ones(4), CostModel())


def test_fit_produces_calibrated_probabilities():
    data = make_dataset(n=8000)
    m = fit(data)
    p = m.probability(data)
    assert p.min() >= 0.0 and p.max() <= 1.0
    # calibrated mean should land near the base rate
    assert abs(float(p.mean()) - data.fraud_rate) < 0.03


def test_calibration_improves_brier_score():
    train = make_dataset(n=8000, seed=20)
    test = make_dataset(n=4000, seed=21)
    m = fit(train)
    assert m.calibrator is not None

    y = test.labels().astype(float)
    raw_brier = float(np.mean((m.raw_score(test) - y) ** 2))
    cal_brier = float(np.mean((m.probability(test) - y) ** 2))
    assert cal_brier <= raw_brier * 1.05


def test_cost_weighted_fit_runs_and_differs():
    data = make_dataset(n=8000, seed=22)
    cm = CostModel(friction=25.0)
    blind = fit(data)
    aware = fit(data, cost_model=cm)
    assert aware.cost_weighted and not blind.cost_weighted
    # different training weights must produce a different ranking
    assert not np.allclose(blind.raw_score(data), aware.raw_score(data))


def test_fit_rejects_bad_calibration_frac():
    data = make_dataset(n=2000)
    with pytest.raises(CostSensitiveError, match="calibration_frac"):
        fit(data, calibration_frac=0.8)


def test_realized_cost_components_sum():
    cm = CostModel()
    labels = np.array([1.0, 0.0, 1.0, 0.0])
    amounts = np.array([100.0, 200.0, 300.0, 400.0])
    mask = np.array([True, True, False, False])
    r = realized_cost(mask, labels, amounts, cm)
    assert r["block_cost"] == pytest.approx(cm.block_cost(np.array([200.0]))[0])
    assert r["allow_cost"] == pytest.approx(cm.allow_cost(np.array([300.0]))[0])
    assert r["total_cost"] == pytest.approx(r["block_cost"] + r["allow_cost"])


def test_savings_zero_when_blocking_nothing():
    cm = CostModel()
    labels = np.array([1.0, 0.0, 1.0])
    amounts = np.array([100.0, 200.0, 300.0])
    assert savings(np.zeros(3, dtype=bool), labels, amounts, cm) == pytest.approx(0.0)


def test_savings_can_be_negative():
    """A policy that blocks everything is worse than having no policy."""
    cm = CostModel(margin_rate=0.5, friction=1000.0)
    labels = np.array([1.0, 0.0, 0.0, 0.0])
    amounts = np.array([10.0, 500.0, 500.0, 500.0])
    assert savings(np.ones(4, dtype=bool), labels, amounts, cm) < 0.0


def test_f1_matching_finds_close_rate():
    data = make_dataset(n=8000, seed=30)
    m = fit(data)
    p = m.probability(data)
    y = data.labels()
    target = f1_of(mask_at_rate(p, 0.05), y)
    rate, achieved = rate_for_f1(p, y, target)
    assert abs(achieved - target) < 0.02


def test_mask_at_rate_is_tie_safe():
    """Calibration ties scores at one value; a quantile threshold then blocks all."""
    scores = np.zeros(1000)
    scores[:20] = np.linspace(1.0, 2.0, 20)
    assert mask_at_rate(scores, 0.05).sum() == 50
    assert (scores >= np.quantile(scores, 0.95)).sum() == 1000


def test_mask_at_rate_selects_highest_scores():
    scores = np.arange(100, dtype=float)
    mask = mask_at_rate(scores, 0.10)
    assert mask.sum() == 10
    assert scores[mask].min() == 90.0


def test_mask_at_rate_rejects_bad_rate():
    with pytest.raises(CostSensitiveError, match="rate"):
        mask_at_rate(np.arange(10.0), 0.0)
    with pytest.raises(CostSensitiveError, match="rate"):
        mask_at_rate(np.arange(10.0), 1.5)


def test_f1_of_edge_cases():
    labels = np.array([1, 0, 1, 0])
    assert f1_of(np.zeros(4, dtype=bool), labels) == 0.0
    assert f1_of(np.array([True, False, True, False]), labels) == pytest.approx(1.0)


def test_rate_for_f1_rejects_bad_grid():
    with pytest.raises(CostSensitiveError, match="n_grid"):
        rate_for_f1(np.array([0.1, 0.9]), np.array([0, 1]), 0.5, n_grid=1)
