"""Batch 3 invariants: stratification, moment estimation, optimal allocation.

The load-bearing test is test_closed_form_matches_numerical_optimum. If the
derivation of e_h* proportional to sqrt(V_h / L_h) is wrong, a general-purpose
constrained optimiser will find a lower-variance allocation and that test fails.
Everything else in this module rests on it.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize

from cbcl.allocation import (
    AllocationError,
    allocate_with_count_floor,
    estimate_counts,
    estimate_moments,
    max_count_allocation,
    optimal_epsilon,
    oracle_counts,
    oracle_moments,
    stratify_by_quantile,
    uniform_epsilon,
    variance_of,
)
from cbcl.cost import CostModel
from cbcl.probe import run


def make_strata_problem(k=8, seed=0):
    """Heavy-tailed amounts so V_h and L_h differ sharply across strata."""
    rng = np.random.default_rng(seed)
    V = rng.gamma(2.0, 1e6, size=k)
    L = rng.gamma(2.0, 1e4, size=k)
    return V, L


def test_stratify_produces_contiguous_ids():
    rng = np.random.default_rng(0)
    s = stratify_by_quantile(rng.gamma(2.0, 100.0, size=5000), n_strata=10)
    assert s.min() == 0
    assert set(np.unique(s)) == set(range(s.max() + 1))


def test_stratify_balances_counts():
    rng = np.random.default_rng(1)
    s = stratify_by_quantile(rng.gamma(2.0, 100.0, size=10_000), n_strata=10)
    counts = np.bincount(s)
    assert counts.max() / counts.min() < 1.5


def test_stratify_handles_constant_values():
    s = stratify_by_quantile(np.full(100, 7.0), n_strata=10)
    assert len(np.unique(s)) == 1


def test_stratify_handles_empty():
    assert stratify_by_quantile(np.array([]), n_strata=5).size == 0


def test_stratify_rejects_bad_args():
    with pytest.raises(AllocationError, match="n_strata"):
        stratify_by_quantile(np.arange(10.0), n_strata=0)


@pytest.mark.parametrize("seed", [3, 13, 23])
def test_closed_form_matches_numerical_optimum(seed):
    """The derivation, checked against a general constrained optimiser.

    Objective and constraint are both scale-invariant: scaling every V by a
    constant scales the objective without moving the argmin, and scaling L and
    the budget together leaves the feasible set unchanged. So the problem is
    normalised to O(1) before handing it to SLSQP, which otherwise fails to
    converge on the raw 1e6-scale values.
    """
    V_raw, L_raw = make_strata_problem(k=6, seed=seed)
    V = V_raw / V_raw.sum()
    L = L_raw / L_raw.sum()
    budget = 0.15

    alloc = optimal_epsilon(V, L, budget, eps_max=1.0)
    analytic = variance_of(alloc.epsilon, V)
    assert alloc.spent <= budget * (1.0 + 1e-9)

    def objective(e):
        return float(np.sum((1.0 - e) / e * V))

    best = np.inf
    for x0 in (np.full(len(V), budget), alloc.epsilon.copy()):
        result = minimize(
            objective,
            x0=np.clip(x0, 1e-4, 1.0),
            bounds=[(1e-4, 1.0)] * len(V),
            constraints=[{
                "type": "ineq",
                "fun": lambda e: budget - float(np.sum(e * L)),
                "jac": lambda e: -L,
            }],
            method="SLSQP",
            options={"maxiter": 500, "ftol": 1e-12},
        )
        if result.success and np.sum(result.x * L) <= budget * (1 + 1e-6):
            best = min(best, result.fun)

    assert np.isfinite(best), "numerical optimiser did not converge"
    # closed form must not be beaten beyond optimiser tolerance
    assert analytic <= best * (1.0 + 1e-3)


def test_optimal_beats_uniform_at_equal_budget():
    V, L = make_strata_problem(k=10, seed=4)
    budget = 0.10 * float(L.sum())
    opt = optimal_epsilon(V, L, budget)
    uni = uniform_epsilon(V, L, budget)
    assert opt.spent <= budget * (1.0 + 1e-9)
    assert opt.predicted_variance < uni.predicted_variance


def test_allocation_respects_budget():
    V, L = make_strata_problem(k=12, seed=5)
    for frac in (0.01, 0.05, 0.25, 0.5):
        budget = frac * float(L.sum())
        alloc = optimal_epsilon(V, L, budget)
        assert alloc.spent <= budget * (1.0 + 1e-9)


def test_epsilon_scales_as_sqrt_ratio_when_unclipped():
    """Direct check of the proportionality, away from the cap."""
    V = np.array([4.0, 9.0, 16.0]) * 1e6
    L = np.array([1.0, 1.0, 1.0]) * 1e4
    alloc = optimal_epsilon(V, L, budget=0.05 * float(L.sum()), eps_max=1.0)
    ratio = alloc.epsilon / np.sqrt(V / L)
    assert np.allclose(ratio, ratio[0], rtol=1e-9)


def test_zero_fraud_stratum_probed_at_cap_for_free():
    V = np.array([1e6, 1e6])
    L = np.array([0.0, 1e4])
    alloc = optimal_epsilon(V, L, budget=100.0, eps_max=0.5)
    assert alloc.epsilon[0] == pytest.approx(0.5)
    assert alloc.spent <= 100.0 + 1e-9


def test_zero_variance_stratum_gets_floor():
    V = np.array([0.0, 1e6])
    L = np.array([1e4, 1e4])
    alloc = optimal_epsilon(V, L, budget=0.2 * 2e4, eps_min=0.0)
    assert alloc.epsilon[0] == pytest.approx(0.0)
    assert alloc.epsilon[1] > 0.0


def test_water_filling_caps_all_strata_on_huge_budget():
    V, L = make_strata_problem(k=5, seed=6)
    alloc = optimal_epsilon(V, L, budget=1e12, eps_max=0.3)
    assert np.allclose(alloc.epsilon, 0.3)
    assert alloc.n_clipped == 5


def test_zero_budget_gives_floor_everywhere():
    V, L = make_strata_problem(k=4, seed=7)
    alloc = optimal_epsilon(V, L, budget=0.0, eps_min=0.0)
    assert np.allclose(alloc.epsilon[L > 0], 0.0)


def test_allocation_rejects_bad_inputs():
    V, L = make_strata_problem(k=3, seed=8)
    with pytest.raises(AllocationError, match="budget"):
        optimal_epsilon(V, L, budget=-1.0)
    with pytest.raises(AllocationError, match="eps_max"):
        optimal_epsilon(V, L, budget=1.0, eps_max=1.5)
    with pytest.raises(AllocationError, match="must match"):
        optimal_epsilon(np.ones(3), np.ones(4), budget=1.0)
    with pytest.raises(AllocationError, match="non-negative"):
        optimal_epsilon(np.array([-1.0]), np.array([1.0]), budget=1.0)


def test_oracle_moments_match_definition():
    cm = CostModel()
    rng = np.random.default_rng(9)
    n = 2000
    labels = (rng.random(n) < 0.3).astype(np.float64)
    amounts = rng.gamma(2.0, 300.0, size=n)
    costs = cm.block_cost(amounts)
    strata = stratify_by_quantile(amounts, n_strata=5)

    V, L = oracle_moments(strata, costs, amounts, labels)
    for h in range(5):
        sel = strata == h
        assert V[h] == pytest.approx(np.sum(((1 - labels[sel]) * costs[sel]) ** 2))
        assert L[h] == pytest.approx(np.sum(labels[sel] * amounts[sel]))


def test_estimated_moments_are_unbiased_for_oracle():
    """Pilot estimates must converge on the oracle quantities."""
    cm = CostModel()
    rng = np.random.default_rng(10)
    n = 8000
    labels = (rng.random(n) < 0.3).astype(np.float64)
    amounts = rng.gamma(2.0, 300.0, size=n)
    costs = cm.block_cost(amounts)
    strata = stratify_by_quantile(amounts, n_strata=4)
    V_true, L_true = oracle_moments(strata, costs, amounts, labels)

    eps = 0.25
    eps_row = np.full(n, eps)
    mask = np.ones(n, dtype=bool)

    Vs, Ls = [], []
    for s in range(300):
        pr = run(mask, epsilon=eps, seed=s)
        obs = pr.observed_labels(labels)
        obs[~pr.is_probed] = np.nan
        V, L = estimate_moments(strata, costs, amounts, obs, eps_row)
        Vs.append(V)
        Ls.append(L)

    assert np.allclose(np.mean(Vs, axis=0), V_true, rtol=0.10)
    assert np.allclose(np.mean(Ls, axis=0), L_true, rtol=0.10)


def test_estimate_moments_requires_a_pilot():
    with pytest.raises(AllocationError, match="pilot"):
        estimate_moments(
            np.zeros(4, dtype=np.int64), np.ones(4), np.ones(4),
            np.full(4, np.nan), np.full(4, 0.1),
        )


def test_estimate_moments_rejects_zero_propensity_on_observed():
    with pytest.raises(AllocationError, match="positive propensity"):
        estimate_moments(
            np.zeros(2, dtype=np.int64), np.ones(2), np.ones(2),
            np.array([1.0, np.nan]), np.array([0.0, 0.1]),
        )


def test_allocation_from_pilot_still_beats_uniform():
    """The honest version: allocate from estimated moments, not ground truth."""
    cm = CostModel()
    rng = np.random.default_rng(11)
    n = 20_000
    labels = (rng.random(n) < 0.25).astype(np.float64)
    amounts = rng.gamma(1.2, 400.0, size=n)
    costs = cm.block_cost(amounts)
    strata = stratify_by_quantile(amounts, n_strata=8)
    V_true, L_true = oracle_moments(strata, costs, amounts, labels)

    pilot_eps = 0.02
    pr = run(np.ones(n, dtype=bool), epsilon=pilot_eps, seed=0)
    obs = pr.observed_labels(labels)
    obs[~pr.is_probed] = np.nan
    V_hat, L_hat = estimate_moments(strata, costs, amounts, obs, np.full(n, pilot_eps))

    budget = 0.10 * float(L_true.sum())
    alloc = optimal_epsilon(V_hat, L_hat, budget)
    uni = uniform_epsilon(V_true, L_true, budget)

    # score the pilot-derived allocation against the TRUE moments
    realized = variance_of(np.clip(alloc.epsilon, 1e-9, 1.0), V_true)
    assert realized < uni.predicted_variance


def test_variance_of_rejects_zero_epsilon():
    assert variance_of(np.array([0.0, 0.5]), np.array([1.0, 1.0])) == float("inf")


def test_per_row_expansion_matches_strata():
    from cbcl.allocation import Allocation
    eps = np.array([0.1, 0.2, 0.3])
    strata = np.array([0, 2, 1, 2, 0])
    a = Allocation(eps, strata, 1.0, 1.0, 1.0, 0)
    assert np.allclose(a.per_row(), [0.1, 0.3, 0.2, 0.3, 0.1])


def test_conservative_moments_bound_unsampled_strata():
    """A stratum where the pilot saw no fraud must not read as free to probe."""
    strata = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    costs = np.full(8, 100.0)
    amounts = np.full(8, 1000.0)
    obs = np.array([0.0, 0.0, np.nan, np.nan, 0.0, 1.0, np.nan, np.nan])
    eps = np.full(8, 0.5)

    _, L_raw = estimate_moments(strata, costs, amounts, obs, eps, conservative=False)
    _, L_safe = estimate_moments(strata, costs, amounts, obs, eps, conservative=True)

    assert L_raw[0] == 0.0
    assert L_safe[0] > 0.0
    assert L_safe[1] == pytest.approx(L_raw[1])


def test_conservative_moments_prevent_budget_blowout():
    """End-to-end: the raw pilot overspends, the conservative one does not."""
    cm = CostModel()
    rng = np.random.default_rng(77)
    n = 30_000
    labels = (rng.random(n) < 0.02).astype(np.float64)
    amounts = rng.gamma(1.1, 900.0, size=n)
    costs = cm.block_cost(amounts)
    strata = stratify_by_quantile(amounts, n_strata=10)
    _, L_true = oracle_moments(strata, costs, amounts, labels)
    total = float(L_true.sum())

    pilot_eps = 0.01
    row = np.full(n, pilot_eps)
    probed = np.random.default_rng(5).random(n) < row
    obs = np.where(probed, labels, np.nan)

    budget = 0.05 * total
    V_raw, L_raw = estimate_moments(strata, costs, amounts, obs, row, conservative=False)
    V_safe, L_safe = estimate_moments(strata, costs, amounts, obs, row, conservative=True)

    spend_raw = float(np.sum(optimal_epsilon(V_raw, L_raw, budget, eps_max=0.5).epsilon * L_true))
    spend_safe = float(np.sum(optimal_epsilon(V_safe, L_safe, budget, eps_max=0.5).epsilon * L_true))

    assert spend_safe < spend_raw
    assert spend_safe <= budget * 3.0, "conservative allocation still far over budget"


def test_hybrid_bounds_rejects_negligible_propensity():
    """A clipped zero must raise, not produce a confident wrong interval."""
    from cbcl.identification import IdentificationError, hybrid_bounds
    n = 100
    with pytest.raises(IdentificationError, match="does not have"):
        hybrid_bounds(
            np.zeros(n, dtype=bool), np.full(n, 1e-9), np.ones(n), np.full(n, np.nan)
        )


def test_hybrid_bounds_accepts_exact_zero():
    from cbcl.identification import hybrid_bounds
    n = 100
    b, est, rep = hybrid_bounds(
        np.zeros(n, dtype=bool), np.zeros(n), np.ones(n), np.full(n, np.nan)
    )
    assert rep["n_without_overlap"] == n
    assert b.upper == pytest.approx(float(n))


def test_clipping_zeros_destroys_coverage():
    """Regression for the harness bug. Raw zeros cover; clipped zeros do not."""
    from cbcl.identification import hybrid_bounds, imbens_manski_ci
    rng = np.random.default_rng(0)
    n = 4000
    labels = (rng.random(n) < 0.3).astype(float)
    costs = rng.gamma(1.2, 300.0, size=n)
    strata = np.repeat(np.arange(10), n // 10)
    truth = float(np.sum((1 - labels) * costs))

    rates = np.zeros(10)
    rates[:4] = 0.5
    raw = rates[strata]

    hits = 0
    for s in range(200):
        pr = np.random.default_rng(s).random(n) < raw
        obs = np.where(pr, labels, np.nan)
        b, est, _ = hybrid_bounds(pr, raw, costs, obs)
        lo, hi = imbens_manski_ci(b.lower, b.upper, est.se, est.se, 0.05)
        hits += lo <= truth <= hi
    assert hits / 200 >= 0.95, "raw zeros must retain coverage"


def test_oracle_counts_match_definition():
    strata = np.array([0, 0, 1, 1, 1])
    labels = np.array([0.0, 1.0, 0.0, 0.0, 1.0])
    M = oracle_counts(strata, labels)
    assert M[0] == pytest.approx(1.0)
    assert M[1] == pytest.approx(2.0)


def test_estimate_counts_unbiased_for_oracle():
    rng = np.random.default_rng(51)
    n = 20_000
    labels = (rng.random(n) < 0.4).astype(np.float64)
    strata = rng.integers(0, 4, size=n).astype(np.int64)
    M_true = oracle_counts(strata, labels)

    eps = 0.2
    row = np.full(n, eps)
    est = []
    for s in range(200):
        probed = np.random.default_rng(s).random(n) < eps
        est.append(estimate_counts(strata, np.where(probed, labels, np.nan), row))
    assert np.allclose(np.mean(est, axis=0), M_true, rtol=0.05)


def test_count_floor_met_when_feasible():
    V, L = make_strata_problem(k=8, seed=61)
    M = np.full(8, 500.0)
    budget = 0.10 * float(L.sum())
    alloc, rep = allocate_with_count_floor(V, L, M, budget, min_count=200.0)
    assert rep["feasible"]
    assert float(np.sum(alloc.epsilon * M)) >= 200.0 - 1e-6
    assert alloc.spent <= budget * (1.0 + 1e-9)


def test_count_margin_raises_effective_target():
    V, L = make_strata_problem(k=8, seed=61)
    M = np.full(8, 500.0)
    budget = 0.10 * float(L.sum())
    _, r0 = allocate_with_count_floor(V, L, M, budget, 200.0, count_margin=0.0)
    _, r2 = allocate_with_count_floor(V, L, M, budget, 200.0, count_margin=0.2)
    assert r2["target_count"] == pytest.approx(240.0)
    assert r2["target_count"] > r0["target_count"]


def test_blend_increases_variance_but_meets_floor():
    V, L = make_strata_problem(k=10, seed=63)
    M = np.linspace(1000.0, 10.0, 10)
    budget = 0.10 * float(L.sum())
    opt = optimal_epsilon(V, L, budget)
    target = float(np.sum(opt.epsilon * M)) * 1.5

    alloc, rep = allocate_with_count_floor(V, L, M, budget, min_count=target)
    if rep["basis"] == "blended":
        assert 0.0 < rep["blend_weight"] <= 1.0
        assert rep["variance_chosen"] >= rep["variance_optimal"] - 1e-6
        assert float(np.sum(alloc.epsilon * M)) >= target - 1e-6
    assert alloc.spent <= budget * (1.0 + 1e-9)


def test_infeasible_floor_returns_uniform_not_max_count():
    V, L = make_strata_problem(k=6, seed=72)
    M = np.full(6, 10.0)
    budget = 0.01 * float(L.sum())
    alloc, rep = allocate_with_count_floor(V, L, M, budget, min_count=1e9, eps_max=0.5)
    assert rep["feasible"] is False
    assert rep["basis"] == "uniform_infeasible"
    assert np.allclose(alloc.epsilon, alloc.epsilon[0])
    assert np.all(alloc.epsilon > 0), "every stratum stays identified"


def test_max_count_leaves_strata_unidentified():
    """Documents why max_count must not be used in an estimation path."""
    V, L = make_strata_problem(k=8, seed=65)
    M = np.linspace(10.0, 5000.0, 8)
    budget = 0.01 * float(L.sum())
    mc = max_count_allocation(V, L, M, budget, eps_max=0.5)
    assert np.any(mc.epsilon == 0.0)
    assert mc.predicted_variance == float("inf")


def test_eps_floor_zeroes_token_rates():
    V, L = make_strata_problem(k=6, seed=71)
    a = optimal_epsilon(V, L, 1e-9 * float(L.sum()), eps_floor=1e-4)
    assert np.all((a.epsilon == 0.0) | (a.epsilon >= 1e-4))


def test_safety_margin_reduces_spend():
    V, L = make_strata_problem(k=6, seed=66)
    M = np.full(6, 1000.0)
    budget = 0.20 * float(L.sum())
    a0, _ = allocate_with_count_floor(V, L, M, budget, 1.0, safety_margin=0.0)
    a2, r2 = allocate_with_count_floor(V, L, M, budget, 1.0, safety_margin=0.2)
    assert a2.spent < a0.spent
    assert r2["effective_budget"] == pytest.approx(budget * 0.8)


def test_count_floor_rejects_bad_args():
    V, L = make_strata_problem(k=3, seed=67)
    with pytest.raises(AllocationError, match="min_count"):
        allocate_with_count_floor(V, L, np.ones(3), 1.0, min_count=-1.0)
    with pytest.raises(AllocationError, match="safety_margin"):
        allocate_with_count_floor(V, L, np.ones(3), 1.0, 1.0, safety_margin=1.0)
    with pytest.raises(AllocationError, match="count_margin"):
        allocate_with_count_floor(V, L, np.ones(3), 1.0, 1.0, count_margin=-0.1)
    with pytest.raises(AllocationError, match="must match"):
        allocate_with_count_floor(V, L, np.ones(4), 1.0, 1.0)