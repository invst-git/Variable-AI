"""Optimal probe allocation under a fraud-loss budget.

Uniform probing spends the budget evenly. That is wasteful, because estimator
variance is dominated by large-amount strata while fraud loss is concentrated
somewhere else. Allocating by stratum buys a narrower interval for the same
money, or the same interval for less.

Derivation
----------
Estimator variance, grouped into strata h:

    Var = sum_h (1 - e_h) / e_h * V_h,     V_h = sum_{i in h} z_i^2
                                           z_i = (1 - Y_i) c(A_i)

Expected fraud value released by probing:

    L(e) = sum_h e_h * L_h,                L_h = sum_{i in h} Y_i A_i

Minimise variance subject to a board-approved budget B:

    min_e sum_h V_h (1/e_h - 1)   s.t.   sum_h e_h L_h <= B

Lagrangian and stationarity:

    dL/de_h = -V_h / e_h^2 + lambda L_h = 0
    =>  e_h = sqrt(V_h / L_h) / sqrt(lambda)

so e_h is proportional to sqrt(V_h / L_h). Imposing the budget with equality:

    sum_h e_h L_h = B
    =>  1 / sqrt(lambda) = B / sum_h sqrt(V_h L_h)

giving the closed form

    e_h* = B * sqrt(V_h / L_h) / sum_g sqrt(V_g L_g)

Probe rate in a stratum scales as the square root of its cost-variance to
fraud-exposure ratio.

Two practical corrections the closed form does not cover:

  L_h = 0   a stratum with no fraud costs nothing to probe, so e_h goes to
            e_max and consumes no budget.
  e_h > 1   rates are probabilities. Clipping breaks the proportionality, so
            clipped strata are frozen and the remaining budget is re-solved
            over the rest. This is water-filling and it terminates, because
            each pass freezes at least one stratum.

V_h and L_h depend on the unobserved labels, so in deployment they come from a
pilot probe and are refined as data arrives. estimate_moments does that from
probe output; oracle_moments uses ground truth and is research-only, to measure
how much the pilot version gives away.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class AllocationError(ValueError):
    """Raised when an allocation is infeasible or incoherently specified."""


@dataclass(frozen=True)
class Allocation:
    epsilon: np.ndarray
    strata: np.ndarray
    budget: float
    spent: float
    predicted_variance: float
    n_clipped: int

    def per_row(self) -> np.ndarray:
        """Expand stratum-level rates to one rate per blocked row."""
        return self.epsilon[self.strata]

    def summary(self) -> dict:
        return {
            "n_strata": int(len(self.epsilon)),
            "budget": self.budget,
            "spent": self.spent,
            "budget_used": self.spent / self.budget if self.budget else 0.0,
            "predicted_variance": self.predicted_variance,
            "predicted_se": float(np.sqrt(max(self.predicted_variance, 0.0))),
            "n_clipped": self.n_clipped,
            "epsilon_min": float(self.epsilon.min()),
            "epsilon_max": float(self.epsilon.max()),
        }


def stratify_by_quantile(values: np.ndarray, n_strata: int = 10) -> np.ndarray:
    """Assign rows to strata by quantile of `values`, usually the amount.

    Returns an index per row in [0, n_strata). Empty strata are collapsed, so
    the count returned may be lower than requested when values are degenerate.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1:
        raise AllocationError(f"values must be 1-D, got {values.shape}")
    if n_strata < 1:
        raise AllocationError(f"n_strata must be >= 1, got {n_strata}")
    if values.size == 0:
        return np.zeros(0, dtype=np.int64)

    edges = np.quantile(values, np.linspace(0.0, 1.0, n_strata + 1)[1:-1])
    raw = np.searchsorted(edges, values, side="right")
    # collapse gaps so stratum ids stay contiguous
    _, compact = np.unique(raw, return_inverse=True)
    return compact.astype(np.int64)


def _n_strata(strata: np.ndarray) -> int:
    return int(strata.max()) + 1 if strata.size else 0


def oracle_counts(strata: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """M_h, the number of legitimate rows per stratum, from ground truth."""
    strata = np.asarray(strata, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.float64)
    if strata.shape != labels.shape:
        raise AllocationError("strata and labels must share shape")
    return np.bincount(strata, weights=(1.0 - labels), minlength=_n_strata(strata))


def estimate_counts(
    strata: np.ndarray,
    observed_labels: np.ndarray,
    epsilon_per_row: np.ndarray,
) -> np.ndarray:
    """M_h from a pilot probe, inverse-propensity weighted."""
    strata = np.asarray(strata, dtype=np.int64)
    observed_labels = np.asarray(observed_labels, dtype=np.float64)
    epsilon_per_row = np.asarray(epsilon_per_row, dtype=np.float64)
    if len({strata.shape, observed_labels.shape, epsilon_per_row.shape}) != 1:
        raise AllocationError("all inputs must share shape")

    seen = ~np.isnan(observed_labels)
    if not seen.any():
        raise AllocationError("no observed labels; run a pilot probe first")
    if np.any(epsilon_per_row[seen] <= 0):
        raise AllocationError("observed rows must have positive propensity")

    w = np.zeros_like(epsilon_per_row)
    w[seen] = (1.0 - observed_labels[seen]) / epsilon_per_row[seen]
    return np.bincount(strata, weights=w, minlength=_n_strata(strata))


def oracle_moments(
    strata: np.ndarray,
    costs: np.ndarray,
    amounts: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """V_h and L_h from ground truth. Research-only upper bound on allocation quality."""
    strata = np.asarray(strata, dtype=np.int64)
    costs = np.asarray(costs, dtype=np.float64)
    amounts = np.asarray(amounts, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if not (strata.shape == costs.shape == amounts.shape == labels.shape):
        raise AllocationError("all inputs must share shape")

    n = int(strata.max()) + 1 if strata.size else 0
    z = (1.0 - labels) * costs
    V = np.bincount(strata, weights=z ** 2, minlength=n)
    L = np.bincount(strata, weights=labels * amounts, minlength=n)
    return V, L


def estimate_moments(
    strata: np.ndarray,
    costs: np.ndarray,
    amounts: np.ndarray,
    observed_labels: np.ndarray,
    epsilon_per_row: np.ndarray,
    conservative: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """V_h and L_h from a pilot probe, using inverse-propensity weights.

    Only probed rows carry a label. Each contributes with weight 1/e_i so the
    stratum totals are unbiased for the full-stratum quantities.

    conservative=True replaces L_h by an upper confidence bound in strata where
    the pilot observed no fraud at all. This matters more than it sounds. A
    small pilot routinely samples zero fraud in a stratum that genuinely
    contains plenty; the point estimate is then exactly zero, optimal_epsilon
    reads that as "free to probe" and sends the rate to the cap, and the budget
    is blown on precisely the strata the pilot knew least about.

    Measured on PaySim blocked rows at a 1% pilot, 5 of 10 strata returned
    L_hat = 0 while true fraud value in one of them was 220 million, and the
    resulting allocation spent 15.8% of fraud value against a 2% budget.

    The bound uses the rule of three: observing zero events in n trials puts a
    roughly 95% upper bound of 3/n on the event rate. Applied to a stratum, the
    implied fraud value is (3 / n_probed) * total_amount.
    """
    strata = np.asarray(strata, dtype=np.int64)
    costs = np.asarray(costs, dtype=np.float64)
    amounts = np.asarray(amounts, dtype=np.float64)
    observed_labels = np.asarray(observed_labels, dtype=np.float64)
    epsilon_per_row = np.asarray(epsilon_per_row, dtype=np.float64)

    shapes = {strata.shape, costs.shape, amounts.shape,
              observed_labels.shape, epsilon_per_row.shape}
    if len(shapes) != 1:
        raise AllocationError("all inputs must share shape")

    seen = ~np.isnan(observed_labels)
    if not seen.any():
        raise AllocationError("no observed labels; run a pilot probe first")
    if np.any(epsilon_per_row[seen] <= 0):
        raise AllocationError("observed rows must have positive propensity")

    n = int(strata.max()) + 1 if strata.size else 0
    w = np.zeros_like(costs)
    w[seen] = 1.0 / epsilon_per_row[seen]

    y = np.zeros_like(costs)
    y[seen] = observed_labels[seen]

    z = np.zeros_like(costs)
    z[seen] = (1.0 - y[seen]) * costs[seen]

    V = np.bincount(strata, weights=w * z ** 2, minlength=n)
    L = np.bincount(strata, weights=w * y * amounts, minlength=n)

    if conservative:
        n_probed = np.bincount(strata, weights=seen.astype(np.float64), minlength=n)
        total_amount = np.bincount(strata, weights=amounts, minlength=n)
        # rule of three: zero events in n trials -> rate upper bound ~ 3/n
        with np.errstate(divide="ignore", invalid="ignore"):
            implied = np.where(n_probed > 0, 3.0 / n_probed, 1.0) * total_amount
        unseen = L <= 0
        L = np.where(unseen, implied, L)

    return V, L


def _variance(epsilon: np.ndarray, V: np.ndarray) -> float:
    """Predicted variance. Infinite only where a stratum with mass is unprobed."""
    active = V > 0
    if not np.any(active):
        return 0.0
    e = epsilon[active]
    if np.any(e <= 0):
        return float("inf")
    return float(np.sum((1.0 - e) / e * V[active]))


def _validate(V, L, budget, eps_max, eps_min):
    V = np.asarray(V, dtype=np.float64)
    L = np.asarray(L, dtype=np.float64)
    if V.shape != L.shape:
        raise AllocationError(f"V {V.shape} and L {L.shape} must match")
    if V.ndim != 1:
        raise AllocationError(f"V and L must be 1-D, got {V.shape}")
    if np.any(V < 0) or np.any(L < 0):
        raise AllocationError("V and L must be non-negative")
    if not np.all(np.isfinite(V)) or not np.all(np.isfinite(L)):
        raise AllocationError("V and L must be finite")
    if budget < 0:
        raise AllocationError(f"budget must be >= 0, got {budget}")
    if not 0.0 < eps_max <= 1.0:
        raise AllocationError(f"eps_max must be in (0, 1], got {eps_max}")
    if not 0.0 <= eps_min <= eps_max:
        raise AllocationError(f"eps_min must be in [0, eps_max], got {eps_min}")
    return V, L


def _finish(epsilon, V, L, budget, eps_max) -> Allocation:
    epsilon = np.asarray(epsilon, dtype=np.float64)
    return Allocation(
        epsilon=epsilon,
        strata=np.zeros(0, dtype=np.int64),
        budget=float(budget),
        spent=float(np.sum(epsilon * L)),
        predicted_variance=_variance(epsilon, V),
        n_clipped=int(np.sum(epsilon >= eps_max - 1e-12)),
    )


def optimal_epsilon(
    V: np.ndarray,
    L: np.ndarray,
    budget: float,
    eps_max: float = 1.0,
    eps_min: float = 0.0,
    eps_floor: float = 0.0,
) -> Allocation:
    """Closed-form variance-minimising allocation, water-filling for the cap.

    budget is in the same units as L, i.e. expected fraud value released.

    eps_floor sets the smallest rate worth having. A stratum that would receive
    a positive rate below it is set to exactly zero, declaring it unidentified
    and folding its cost into the bound. A rate too small to draw a single row
    is not a measurement, and hybrid_bounds rejects one.
    """
    V = np.asarray(V, dtype=np.float64)
    L = np.asarray(L, dtype=np.float64)
    if V.shape != L.shape:
        raise AllocationError(f"V {V.shape} and L {L.shape} must match")
    if np.any(V < 0) or np.any(L < 0):
        raise AllocationError("V and L must be non-negative")
    if budget < 0:
        raise AllocationError(f"budget must be >= 0, got {budget}")
    if not 0.0 < eps_max <= 1.0:
        raise AllocationError(f"eps_max must be in (0, 1], got {eps_max}")
    if not 0.0 <= eps_min <= eps_max:
        raise AllocationError(f"eps_min must be in [0, eps_max], got {eps_min}")

    k = len(V)
    eps = np.full(k, eps_min, dtype=np.float64)
    if k == 0:
        return Allocation(eps, np.zeros(0, dtype=np.int64), budget, 0.0, 0.0, 0)

    # strata with no fraud exposure are free to probe at the cap
    free = L <= 0
    eps[free] = eps_max

    frozen = free.copy()
    remaining = budget - float(np.sum(eps[frozen] * L[frozen]))

    # strata with no variance contribute nothing; leave them at the floor
    frozen |= V <= 0

    for _ in range(k + 1):
        active = ~frozen
        if not active.any() or remaining <= 0:
            break

        root = np.sqrt(V[active] / L[active])
        denom = float(np.sum(np.sqrt(V[active] * L[active])))
        if denom <= 0:
            break

        trial = remaining * root / denom
        trial = np.maximum(trial, eps_min)

        over = trial > eps_max
        if not over.any():
            eps[active] = np.minimum(trial, eps_max)
            break

        idx = np.flatnonzero(active)[over]
        eps[idx] = eps_max
        frozen[idx] = True
        remaining -= float(np.sum(eps_max * L[idx]))

    eps = np.clip(eps, eps_min, eps_max)
    if eps_floor > 0:
        eps = np.where(eps < eps_floor, 0.0, eps)
    spent = float(np.sum(eps * L))

    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(eps > 0, (1.0 - eps) / eps * V, np.inf)
    variance = float(np.sum(terms[np.isfinite(terms)]))
    if np.any(~np.isfinite(terms)):
        variance = float("inf")

    return Allocation(
        epsilon=eps,
        strata=np.zeros(0, dtype=np.int64),
        budget=float(budget),
        spent=spent,
        predicted_variance=variance,
        n_clipped=int(np.sum(eps >= eps_max)),
    )


def uniform_epsilon(V: np.ndarray, L: np.ndarray, budget: float,
                    eps_max: float = 1.0) -> Allocation:
    """Same budget spread evenly. The baseline the closed form must beat."""
    V = np.asarray(V, dtype=np.float64)
    L = np.asarray(L, dtype=np.float64)
    total_L = float(L.sum())
    e = min(budget / total_L, eps_max) if total_L > 0 else eps_max
    eps = np.full(len(V), e, dtype=np.float64)

    variance = float(np.sum((1.0 - eps) / eps * V)) if e > 0 else float("inf")
    return Allocation(
        epsilon=eps,
        strata=np.zeros(0, dtype=np.int64),
        budget=float(budget),
        spent=float(np.sum(eps * L)),
        predicted_variance=variance,
        n_clipped=int(np.sum(eps >= eps_max)),
    )


def variance_of(epsilon: np.ndarray, V: np.ndarray) -> float:
    """Predicted estimator variance for an arbitrary allocation."""
    epsilon = np.asarray(epsilon, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    if epsilon.shape != V.shape:
        raise AllocationError("epsilon and V must match")
    if np.any(epsilon <= 0):
        return float("inf")
    return float(np.sum((1.0 - epsilon) / epsilon * V))


def max_count_allocation(
    V: np.ndarray,
    L: np.ndarray,
    M: np.ndarray,
    budget: float,
    eps_max: float = 1.0,
) -> Allocation:
    """Maximise expected contributing rows under the budget.

    A fractional knapsack: buy contributing rows where they are cheapest in
    fraud value, i.e. in descending order of M_h / L_h.

    Diagnostic only, never for an estimation path. It sets rates to exactly
    zero in strata it cannot afford, leaving those strata unidentified. Their
    cost mass then enters the bound rather than the estimate, so the interval
    is wide even though the contributing count is high. Use it to answer "what
    count could this budget buy at all", not to allocate a live probe.
    """
    V, L = _validate(V, L, budget, eps_max, 0.0)
    M = np.asarray(M, dtype=np.float64)
    if M.shape != V.shape:
        raise AllocationError(f"M {M.shape} must match V {V.shape}")
    if np.any(M < 0):
        raise AllocationError("M must be non-negative")

    k = len(V)
    eps = np.zeros(k, dtype=np.float64)
    if k == 0:
        return _finish(eps, V, L, budget, eps_max)

    free = L <= 0
    eps[free] = eps_max
    remaining = budget

    payable = np.flatnonzero(~free & (L > 0))
    if payable.size:
        for idx in payable[np.argsort(-(M[payable] / L[payable]))]:
            if remaining <= 0:
                break
            cost_full = eps_max * L[idx]
            if cost_full <= remaining:
                eps[idx] = eps_max
                remaining -= cost_full
            else:
                eps[idx] = min(remaining / L[idx], eps_max)
                remaining = 0.0

    return _finish(eps, V, L, budget, eps_max)


def allocate_with_count_floor(
    V: np.ndarray,
    L: np.ndarray,
    M: np.ndarray,
    budget: float,
    min_count: float,
    eps_max: float = 1.0,
    safety_margin: float = 0.0,
    count_margin: float = 0.0,
) -> tuple[Allocation, dict]:
    """Variance-minimising allocation that also meets an expected count floor.

    min_count is the required expected number of contributing rows, i.e. the
    min_contributing value calibrated for this dataset. Pass the value from
    scripts/calibrate_min_contributing.py, not a default.

    Two margins, for two different estimation errors, both needed only when
    V, L and M come from a pilot rather than ground truth:

      safety_margin  shrinks the budget. An underestimate of L causes
                     overspend. Measured on IEEE-CIS, a 1% pilot with the
                     conservative L bound overspent by 13 to 25% at margin 0,
                     and by under 2% at margin 0.2.

      count_margin   raises the floor the allocation must clear. An
                     overestimate of M lets an allocation appear to clear the
                     floor and then miss it. Measured on IEEE-CIS at budget
                     0.20, the pilot reported feasible on its own estimate and
                     realised 402.8 contributing rows against a floor of 409,
                     so reported_interval refused 66% of the time.

    When the floor cannot be met the allocation returned is uniform, not a
    count-maximising one. Maximising contributing rows by abandoning strata
    raises the count while destroying identification in the strata it drops,
    so the count stops being a valid proxy for interval reliability. Uniform
    keeps every stratum identified, and report["feasible"] is False so the
    caller knows the narrow interval will be refused downstream.
    """
    V, L = _validate(V, L, budget, eps_max, 0.0)
    M = np.asarray(M, dtype=np.float64)
    if M.shape != V.shape:
        raise AllocationError(f"M {M.shape} must match V {V.shape}")
    if np.any(M < 0):
        raise AllocationError("M must be non-negative")
    if min_count < 0:
        raise AllocationError(f"min_count must be >= 0, got {min_count}")
    if not 0.0 <= safety_margin < 1.0:
        raise AllocationError(f"safety_margin must be in [0, 1), got {safety_margin}")
    if count_margin < 0:
        raise AllocationError(f"count_margin must be >= 0, got {count_margin}")

    effective = budget * (1.0 - safety_margin)
    target = min_count * (1.0 + count_margin)

    opt = optimal_epsilon(V, L, effective, eps_max=eps_max)
    uni = uniform_epsilon(V, L, effective, eps_max=eps_max)

    count_opt = float(np.sum(opt.epsilon * M))
    count_uni = float(np.sum(uni.epsilon * M))

    report = {
        "effective_budget": float(effective),
        "safety_margin": float(safety_margin),
        "count_margin": float(count_margin),
        "min_count": float(min_count),
        "target_count": float(target),
        "count_optimal": count_opt,
        "count_uniform": count_uni,
        "blend_weight": 0.0,
        "feasible": True,
        "basis": "variance_optimal",
        "variance_optimal": opt.predicted_variance,
        "variance_uniform": uni.predicted_variance,
        "variance_chosen": opt.predicted_variance,
        "count_chosen": count_opt,
    }

    if count_opt >= target:
        return opt, report

    if max(count_opt, count_uni) < target:
        report.update({
            "feasible": False,
            "basis": "uniform_infeasible",
            "blend_weight": 1.0,
            "variance_chosen": uni.predicted_variance,
            "count_chosen": count_uni,
        })
        return uni, report

    # count is linear in the blend weight; solve for the smallest feasible one
    denom = count_uni - count_opt
    t = 1.0 if abs(denom) < 1e-12 else (target - count_opt) / denom
    t = float(np.clip(t, 0.0, 1.0))

    eps = np.clip((1.0 - t) * opt.epsilon + t * uni.epsilon, 0.0, eps_max)
    blended = _finish(eps, V, L, effective, eps_max)

    report.update({
        "blend_weight": t,
        "basis": "blended",
        "count_chosen": float(np.sum(eps * M)),
        "variance_chosen": blended.predicted_variance,
    })
    return blended, report