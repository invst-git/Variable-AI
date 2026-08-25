"""Partial identification of block cost.

The quantity of interest is

    theta = sum over blocked i of (1 - Y_i) * c(A_i)

the money lost by blocking legitimate customers. Y_i is unobserved for blocked
rows by construction, so theta is not identified from logs alone.

Three regimes, and the module keeps them distinct because conflating them is
exactly the error this project exists to expose:

  epsilon = 0     theta is partially identified. The honest report is the
                  Manski interval [0, sum c(A_i)] over the blocked set. Its
                  width does NOT shrink with sample size. Identification is not
                  estimation (Manski 1990).

  epsilon > 0     the probe makes the observed blocked subset a uniform random
                  sample of the blocked population, so theta becomes point
                  identified and the Horvitz-Thompson estimator is unbiased.
                  The bound is not narrowed, it is replaced.

  mixed strata    where some strata are probed and others are not, the honest
                  object is a hybrid: estimated where there is support, bounded
                  where there is none, with the split reported.

Imbens-Manski (Econometrica 72(6), 2004) supplies a confidence interval that
covers the parameter rather than the whole identified set, which is the right
target when a risk owner asks what the cost actually was.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


class IdentificationError(ValueError):
    """Raised when an estimator is applied outside its stated assumptions."""


@dataclass(frozen=True)
class Bounds:
    lower: float
    upper: float

    @property
    def width(self) -> float:
        return self.upper - self.lower

    def contains(self, value: float) -> bool:
        return self.lower <= value <= self.upper

    def as_dict(self) -> dict:
        return {"lower": self.lower, "upper": self.upper, "width": self.width}


@dataclass(frozen=True)
class Estimate:
    value: float
    variance: float
    n_observed: int
    n_contributing: int = 0

    @property
    def se(self) -> float:
        return float(np.sqrt(max(self.variance, 0.0)))

    def normal_ci(self, alpha: float = 0.05) -> tuple[float, float]:
        """Wald interval. Valid only when theta is point identified."""
        z = norm.ppf(1.0 - alpha / 2.0)
        return (self.value - z * self.se, self.value + z * self.se)

    def as_dict(self) -> dict:
        return {
            "value": self.value,
            "se": self.se,
            "n_observed": self.n_observed,
            "n_contributing": self.n_contributing,
        }


def trivial_bounds(blocked_costs: np.ndarray) -> Bounds:
    """Manski bounds with no probe.

    Lower: every blocked transaction was fraud, so nothing legitimate was lost.
    Upper: every blocked transaction was legitimate.

    Takes only the costs of blocked rows. It cannot read labels, which is the
    point: this is what an operator can compute today from logs alone.
    """
    blocked_costs = np.asarray(blocked_costs, dtype=np.float64)
    if blocked_costs.size == 0:
        return Bounds(0.0, 0.0)
    if np.any(blocked_costs < 0):
        raise IdentificationError("blocked costs must be non-negative")
    return Bounds(lower=0.0, upper=float(blocked_costs.sum()))


def ht_estimate(
    is_probed: np.ndarray,
    epsilon: float,
    blocked_costs: np.ndarray,
    blocked_labels: np.ndarray,
) -> Estimate:
    """Horvitz-Thompson estimate of block cost over the blocked set.

    All four arguments are restricted to blocked rows. blocked_labels holds the
    true label where probed and is ignored elsewhere, so callers must pass the
    censored vector, never ground truth.

    With z_i = (1 - Y_i) c(A_i) and R_i ~ Bernoulli(epsilon) independent:

        theta_hat = sum_i (R_i / epsilon) z_i          E[theta_hat] = theta
        Var(theta_hat) = ((1 - epsilon) / epsilon) sum_i z_i^2

    Var is estimated by substituting the same inverse-propensity weight for the
    unobserved sum of squares, giving ((1 - epsilon) / epsilon^2) sum_i R_i z_i^2.
    """
    if not 0.0 < epsilon <= 1.0:
        raise IdentificationError(
            f"HT requires epsilon > 0 for overlap; got {epsilon}. "
            "With epsilon = 0 the parameter is only partially identified: use trivial_bounds."
        )

    is_probed = np.asarray(is_probed, dtype=bool)
    blocked_costs = np.asarray(blocked_costs, dtype=np.float64)
    blocked_labels = np.asarray(blocked_labels, dtype=np.float64)

    if not (is_probed.shape == blocked_costs.shape == blocked_labels.shape):
        raise IdentificationError(
            f"shape mismatch: probed {is_probed.shape}, costs {blocked_costs.shape}, "
            f"labels {blocked_labels.shape}"
        )
    if is_probed.size == 0:
        return Estimate(0.0, 0.0, 0, 0)
    if np.isnan(blocked_labels[is_probed]).any():
        raise IdentificationError("probed rows contain NaN labels; probe and labels disagree")

    z = np.zeros_like(blocked_costs)
    z[is_probed] = (1.0 - blocked_labels[is_probed]) * blocked_costs[is_probed]

    value = float(z[is_probed].sum() / epsilon)
    variance = float((1.0 - epsilon) / (epsilon ** 2) * np.sum(z[is_probed] ** 2))
    # only probed rows that turned out legitimate contribute a non-zero term;
    # this count, not the probe count, drives interval reliability
    n_contributing = int(np.count_nonzero(z[is_probed]))
    return Estimate(
        value=value,
        variance=variance,
        n_observed=int(is_probed.sum()),
        n_contributing=n_contributing,
    )


def hybrid_bounds(
    is_probed: np.ndarray,
    epsilon: np.ndarray,
    blocked_costs: np.ndarray,
    blocked_labels: np.ndarray,
    min_propensity: float = 1e-6,
) -> tuple[Bounds, Estimate, dict]:
    """Estimate where the probe gives overlap, bound where it does not.

    epsilon is per-row, so strata with a zero rate stay partially identified.
    Returns the interval, the estimated component, and a coverage report so the
    split between estimated and bounded mass is visible rather than implied.
    """
    is_probed = np.asarray(is_probed, dtype=bool)
    epsilon = np.asarray(epsilon, dtype=np.float64)
    blocked_costs = np.asarray(blocked_costs, dtype=np.float64)
    blocked_labels = np.asarray(blocked_labels, dtype=np.float64)

    if not (is_probed.shape == epsilon.shape == blocked_costs.shape == blocked_labels.shape):
        raise IdentificationError("all inputs must share the blocked-set shape")
    if np.any(epsilon < 0) or np.any(epsilon > 1):
        raise IdentificationError("epsilon values must lie in [0, 1]")
    if min_propensity <= 0:
        raise IdentificationError("min_propensity must be positive")

    # a rate must be exactly zero (honestly unidentified) or a real probe rate;
    # a negligible positive value claims overlap it does not have, contributes
    # nothing to the estimate, and removes its own cost mass from the bound
    tiny = (epsilon > 0) & (epsilon < min_propensity)
    if np.any(tiny):
        raise IdentificationError(
            f"{int(tiny.sum())} rows have 0 < epsilon < {min_propensity:g} "
            f"(smallest {float(epsilon[tiny].min()):g}). Such a rate claims overlap it "
            "does not have: no row is ever drawn, so the stratum contributes nothing to "
            "the estimate while being removed from the bound, and the interval becomes "
            "narrow and wrong. Set the rate to exactly 0 to declare it unidentified, or "
            "raise it to a real probe rate. Do not clip zeros to a small positive value."
        )

    has_overlap = epsilon > 0
    value = 0.0
    variance = 0.0
    n_obs = 0
    n_contrib = 0

    for e in np.unique(epsilon[has_overlap]):
        sel = epsilon == e
        est = ht_estimate(is_probed[sel], float(e), blocked_costs[sel], blocked_labels[sel])
        value += est.value
        variance += est.variance
        n_obs += est.n_observed
        n_contrib += est.n_contributing

    unbounded_mass = float(blocked_costs[~has_overlap].sum())
    estimated = Estimate(
        value=value, variance=variance, n_observed=n_obs, n_contributing=n_contrib
    )

    report = {
        "n_blocked": int(is_probed.size),
        "n_with_overlap": int(has_overlap.sum()),
        "n_without_overlap": int((~has_overlap).sum()),
        "cost_mass_estimated": float(blocked_costs[has_overlap].sum()),
        "cost_mass_bounded": unbounded_mass,
        "fully_identified": bool(has_overlap.all()),
        "n_contributing": n_contrib,
    }
    return Bounds(value, value + unbounded_mass), estimated, report


def imbens_manski_ci(
    lower: float,
    upper: float,
    se_lower: float,
    se_upper: float,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Confidence interval covering the parameter, not the identified set.

    Solves for C in

        Phi(C + Delta / max(se_lower, se_upper)) - Phi(-C) = 1 - alpha

    with Delta = upper - lower, then returns
    [lower - C * se_lower, upper + C * se_upper].

    Behaviour at the limits, which is the check that the implementation is
    right: at Delta = 0 this reduces to the two-sided critical value
    z_(1-alpha/2); as Delta grows it falls to the one-sided z_(1-alpha). So C
    always lies between those two values.

    Imbens & Manski, Econometrica 72(6):1845-1857, 2004. Stoye (2009) showed
    the interval needs the standard errors bounded away from zero to hold
    uniformly; with se near zero relative to Delta, treat the result with care.
    """
    if upper < lower:
        raise IdentificationError(f"upper ({upper}) < lower ({lower})")
    if se_lower < 0 or se_upper < 0:
        raise IdentificationError("standard errors must be non-negative")
    if not 0.0 < alpha < 1.0:
        raise IdentificationError(f"alpha must be in (0, 1), got {alpha}")

    delta = upper - lower
    se_max = max(se_lower, se_upper)

    if se_max == 0.0:
        return (lower, upper)

    target = 1.0 - alpha
    ratio = delta / se_max

    def gap(c: float) -> float:
        return (norm.cdf(c + ratio) - norm.cdf(-c)) - target

    lo_c = norm.ppf(1.0 - alpha)
    hi_c = norm.ppf(1.0 - alpha / 2.0)

    # bracket is guaranteed by monotonicity of gap in c, but guard anyway
    if gap(lo_c) >= 0.0:
        c = lo_c
    elif gap(hi_c) <= 0.0:
        c = hi_c
    else:
        c = brentq(gap, lo_c, hi_c, xtol=1e-12)

    return (lower - c * se_lower, upper + c * se_upper)


def critical_value(delta: float, se_max: float, alpha: float = 0.05) -> float:
    """Expose C itself so the limit behaviour can be inspected and tested."""
    if se_max <= 0:
        raise IdentificationError("se_max must be positive")
    lo_c, hi_c = norm.ppf(1.0 - alpha), norm.ppf(1.0 - alpha / 2.0)
    ratio = delta / se_max

    def gap(c: float) -> float:
        return (norm.cdf(c + ratio) - norm.cdf(-c)) - (1.0 - alpha)

    if gap(lo_c) >= 0.0:
        return float(lo_c)
    if gap(hi_c) <= 0.0:
        return float(hi_c)
    return float(brentq(gap, lo_c, hi_c, xtol=1e-12))


MIN_CONTRIBUTING = 75


@dataclass(frozen=True)
class ReportedInterval:
    lower: float
    upper: float
    reliable: bool
    basis: str
    n_contributing: int
    min_contributing: int

    @property
    def width(self) -> float:
        return self.upper - self.lower

    def contains(self, value: float) -> bool:
        return self.lower <= value <= self.upper

    def as_dict(self) -> dict:
        return {
            "lower": self.lower,
            "upper": self.upper,
            "width": self.width,
            "reliable": self.reliable,
            "basis": self.basis,
            "n_contributing": self.n_contributing,
            "min_contributing": self.min_contributing,
        }


def reported_interval(
    bounds: Bounds,
    estimate: Estimate,
    fallback: Bounds,
    alpha: float = 0.05,
    min_contributing: int = MIN_CONTRIBUTING,
) -> ReportedInterval:
    """Return a probe-based interval, or refuse and fall back to the bound.

    The Horvitz-Thompson interval is asymptotic. Its coverage collapses when
    few probed rows turn out legitimate, because only those carry a non-zero
    term and the tail of a heavy-tailed cost sum is then unestimated.

    Measured on an IEEE-CIS-shaped blocked set (2953 blocked, 25.3% legitimate,
    gamma-distributed amounts), coverage against a nominal 0.95:

        n_contributing    3.6    7.4   14.8   37.2   74.7  148.7
        Imbens-Manski   0.759  0.858  0.891  0.925  0.954  0.935
        bootstrap       0.750  0.855  0.890  0.915  0.945  0.940

    The bootstrap tracks Imbens-Manski almost exactly, so this is not a
    normal-approximation artefact that a better interval repairs. Below roughly
    75 contributing rows there is not enough information in the sample, and the
    honest response is to decline the narrow interval and report the
    partial-identification bound instead, which always covers.

    The default is calibrated on that configuration. Re-measure per deployment
    with scripts/calibrate_min_contributing.py; fraud rate, cost dispersion and
    block rate all move it.
    """
    if min_contributing < 0:
        raise IdentificationError("min_contributing must be non-negative")

    if estimate.n_contributing >= min_contributing:
        lo, hi = imbens_manski_ci(bounds.lower, bounds.upper, estimate.se, estimate.se, alpha)
        return ReportedInterval(
            lower=lo,
            upper=hi,
            reliable=True,
            basis="imbens_manski",
            n_contributing=estimate.n_contributing,
            min_contributing=min_contributing,
        )

    return ReportedInterval(
        lower=fallback.lower,
        upper=fallback.upper,
        reliable=False,
        basis="manski_fallback",
        n_contributing=estimate.n_contributing,
        min_contributing=min_contributing,
    )