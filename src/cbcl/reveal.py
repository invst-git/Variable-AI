"""Censor-reveal harness: prove the interval is honest, not merely narrow.

The argument this module supports is not "our number is precise". Anyone can
produce a precise number. It is "our number is honest, and here is the proof
run in front of you": we hide from ourselves exactly what production hides
from us, state a claim, then reveal what we hid and check the claim held.

The separation is enforced by types, not by discipline. seal() is the only
function that touches ground truth, and it returns two objects:

    SealedBatch   what a deployment can actually see. Blocked rows carry a
                  label only where the probe revealed one; everywhere else it
                  is NaN. There is no field containing the hidden labels.

    HiddenTruth   the withheld answer. Passed to score() and to nothing else.

state_claim() accepts a SealedBatch and nothing else, so it cannot read the
withheld labels even by mistake. If a future edit tries, it will not typecheck
against anything available in scope. That is the point: a harness that proves
honesty must itself be structurally unable to cheat.

Research-only. In production HiddenTruth does not exist, which is the entire
problem this project addresses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cost import CostModel
from .identification import (
    Bounds,
    ReportedInterval,
    hybrid_bounds,
    reported_interval,
    trivial_bounds,
)


PROBE_SEED_BASE = 900_000
"""Offset for probe seeds inside coverage_study.

A bare range(seeds) overlaps the small integers conventionally used to seed
synthetic data generation. When they coincide the probe redraws the same
uniform stream that produced the labels, making probed and fraudulent the same
condition. seal() rejects that, but it is better not to generate it.
"""


class RevealError(ValueError):
    """Raised when a batch is sealed or scored incoherently."""


@dataclass(frozen=True)
class SealedBatch:
    """Observable state of one blocked set. Carries no withheld labels."""

    costs: np.ndarray
    amounts: np.ndarray
    is_probed: np.ndarray
    epsilon: np.ndarray
    revealed_labels: np.ndarray
    n_blocked: int

    def __post_init__(self):
        if np.any(~np.isnan(self.revealed_labels) & ~self.is_probed):
            raise RevealError(
                "revealed_labels holds a value for an unprobed row; the seal leaks"
            )

    @property
    def n_probed(self) -> int:
        return int(self.is_probed.sum())

    @property
    def n_revealed_legit(self) -> int:
        seen = ~np.isnan(self.revealed_labels)
        return int(np.sum(seen & (self.revealed_labels == 0)))


@dataclass(frozen=True)
class HiddenTruth:
    """The withheld answer. Given to score() and nothing else."""

    block_cost: float
    n_legit_blocked: int
    n_fraud_blocked: int


@dataclass(frozen=True)
class Claim:
    """What the system states before any truth is revealed."""

    interval: ReportedInterval
    naive: Bounds
    n_contributing: int
    probe_spend: float

    def as_dict(self) -> dict:
        return {
            "claim_lower": self.interval.lower,
            "claim_upper": self.interval.upper,
            "claim_width": self.interval.width,
            "reliable": self.interval.reliable,
            "basis": self.interval.basis,
            "naive_lower": self.naive.lower,
            "naive_upper": self.naive.upper,
            "naive_width": self.naive.width,
            "n_contributing": self.n_contributing,
            "probe_spend": self.probe_spend,
        }


def seal(
    block_mask: np.ndarray,
    true_labels: np.ndarray,
    amounts: np.ndarray,
    cost_model: CostModel,
    epsilon: np.ndarray | float,
    seed: int = 0,
) -> tuple[SealedBatch, HiddenTruth]:
    """Hide from ourselves exactly what production hides from us.

    epsilon may be a scalar rate or a per-blocked-row vector, so a stratified
    allocation can be sealed the same way a uniform one is.
    """
    block_mask = np.asarray(block_mask, dtype=bool)
    true_labels = np.asarray(true_labels, dtype=np.float64)
    amounts = np.asarray(amounts, dtype=np.float64)
    if not (block_mask.shape == true_labels.shape == amounts.shape):
        raise RevealError("block_mask, true_labels and amounts must share shape")
    if not block_mask.any():
        raise RevealError("empty blocked set; lower the threshold")

    blocked_labels = true_labels[block_mask]
    blocked_amounts = amounts[block_mask]
    costs = cost_model.block_cost(blocked_amounts)
    n = len(costs)

    eps = np.full(n, float(epsilon)) if np.isscalar(epsilon) else np.asarray(
        epsilon, dtype=np.float64
    )
    if eps.shape != costs.shape:
        raise RevealError(f"epsilon shape {eps.shape} does not match blocked set {costs.shape}")
    if np.any(eps < 0) or np.any(eps > 1):
        raise RevealError("epsilon must lie in [0, 1]")

    probed = np.random.default_rng(seed).random(n) < eps
    _assert_probe_independent(probed, blocked_labels, seed)

    revealed = np.full(n, np.nan)
    revealed[probed] = blocked_labels[probed]

    sealed = SealedBatch(
        costs=costs,
        amounts=blocked_amounts,
        is_probed=probed,
        epsilon=eps,
        revealed_labels=revealed,
        n_blocked=n,
    )
    truth = HiddenTruth(
        block_cost=float(np.sum((1.0 - blocked_labels) * costs)),
        n_legit_blocked=int(np.sum(blocked_labels == 0)),
        n_fraud_blocked=int(np.sum(blocked_labels == 1)),
    )
    return sealed, truth


def _assert_probe_independent(
    probed: np.ndarray,
    blocked_labels: np.ndarray,
    seed: int,
    z_limit: float = 5.0,
    min_probed: int = 30,
) -> None:
    """Check the probe did not select on the outcome it is meant to measure.

    Everything downstream assumes the probe is independent of the label, which
    is what makes the probed subset a uniform sample of the blocked population
    and the Horvitz-Thompson estimator unbiased. If that fails the estimate is
    not merely noisy, it is wrong, and nothing in the arithmetic will complain.

    The realistic way to break it with synthetic data is a seed collision: draw
    labels from default_rng(k), then seal with seed=k, and the probe reuses the
    identical uniform stream, so probed and fraudulent become the same
    condition. Observed exactly this while writing the tests for this module,
    where it produced a probe that selected fraud with probability 1 and a
    contributing count of zero. It cannot happen on real data, where labels are
    not generated from a seeded stream, but it silently invalidates any
    synthetic study.

    Compares the fraud rate among probed rows against the blocked population
    rate, as a z score under the binomial sampling that independence implies.
    """
    n_probed = int(probed.sum())
    if n_probed < min_probed:
        return

    p_pop = float(blocked_labels.mean())
    if p_pop <= 0.0 or p_pop >= 1.0:
        return

    p_probed = float(blocked_labels[probed].mean())
    se = float(np.sqrt(p_pop * (1.0 - p_pop) / n_probed))
    if se <= 0:
        return

    z = (p_probed - p_pop) / se
    if abs(z) > z_limit:
        raise RevealError(
            f"probe is not independent of the label: fraud rate among probed rows "
            f"is {p_probed:.4f} against a blocked-population rate of {p_pop:.4f} "
            f"over {n_probed} probed rows (z = {z:+.1f}, limit {z_limit}). "
            f"The Horvitz-Thompson estimate would be biased, not just noisy. "
            f"Most likely cause with synthetic data: the labels were generated "
            f"from numpy.random.default_rng({seed}) and this seal reuses seed="
            f"{seed}, so the probe draws the same uniform stream that produced "
            f"the labels. Use a different seed for the probe than for the data."
        )


def state_claim(
    sealed: SealedBatch,
    min_contributing: int,
    alpha: float = 0.05,
) -> Claim:
    """State an interval from observable data alone.

    Takes a SealedBatch and nothing else. The withheld labels are not in scope,
    so this function cannot consult them.
    """
    naive = trivial_bounds(sealed.costs)

    if not np.any(sealed.epsilon > 0):
        # no probe at all: the honest statement is the uninformative bound
        return Claim(
            interval=ReportedInterval(
                lower=naive.lower,
                upper=naive.upper,
                reliable=False,
                basis="manski_no_probe",
                n_contributing=0,
                min_contributing=min_contributing,
            ),
            naive=naive,
            n_contributing=0,
            probe_spend=0.0,
        )

    bounds, estimate, _ = hybrid_bounds(
        sealed.is_probed, sealed.epsilon, sealed.costs, sealed.revealed_labels
    )
    interval = reported_interval(
        bounds, estimate, naive, alpha=alpha, min_contributing=min_contributing
    )
    return Claim(
        interval=interval,
        naive=naive,
        n_contributing=estimate.n_contributing,
        probe_spend=float(np.sum(sealed.is_probed * sealed.amounts)),
    )


def score(claim: Claim, truth: HiddenTruth) -> dict:
    """Reveal the withheld answer and check the claim held."""
    held = claim.interval.lower <= truth.block_cost <= claim.interval.upper
    naive_held = claim.naive.contains(truth.block_cost)

    width_ratio = (
        claim.interval.width / truth.block_cost if truth.block_cost > 0 else float("nan")
    )
    naive_ratio = (
        claim.naive.width / truth.block_cost if truth.block_cost > 0 else float("nan")
    )
    return {
        "truth": truth.block_cost,
        "held": bool(held),
        "naive_held": bool(naive_held),
        "width_over_truth": width_ratio,
        "naive_width_over_truth": naive_ratio,
        "narrowing_factor": naive_ratio / width_ratio if width_ratio else float("nan"),
        "n_legit_blocked": truth.n_legit_blocked,
        "n_fraud_blocked": truth.n_fraud_blocked,
    }


def run_trial(
    block_mask: np.ndarray,
    true_labels: np.ndarray,
    amounts: np.ndarray,
    cost_model: CostModel,
    epsilon: np.ndarray | float,
    min_contributing: int,
    seed: int,
    alpha: float = 0.05,
) -> dict:
    """One full seal, claim, reveal cycle."""
    sealed, truth = seal(block_mask, true_labels, amounts, cost_model, epsilon, seed)
    claim = state_claim(sealed, min_contributing, alpha)
    return {**claim.as_dict(), **score(claim, truth), "seed": seed,
            "n_probed": sealed.n_probed}


def coverage_study(
    block_mask: np.ndarray,
    true_labels: np.ndarray,
    amounts: np.ndarray,
    cost_model: CostModel,
    epsilon: np.ndarray | float,
    min_contributing: int,
    seeds: int,
    alpha: float = 0.05,
) -> dict:
    """Repeat the cycle and measure how often the claim actually held.

    Nominal coverage is 1 - alpha. Empirical coverage materially below that
    means the interval is not honest, whatever its width. Reported with a
    standard error so a shortfall can be told apart from noise.
    """
    if seeds < 1:
        raise RevealError("seeds must be at least 1")

    # offset the probe stream well away from any plausible data seed; a bare
    # range(seeds) collides with the seed used to generate synthetic labels
    # and seal() then rejects the batch for probe/label dependence
    trials = [
        run_trial(block_mask, true_labels, amounts, cost_model,
                  epsilon, min_contributing, PROBE_SEED_BASE + s, alpha)
        for s in range(seeds)
    ]
    held = np.array([t["held"] for t in trials], dtype=np.float64)
    widths = np.array([t["width_over_truth"] for t in trials], dtype=np.float64)
    reliable = np.array([t["reliable"] for t in trials], dtype=np.float64)

    cov = float(held.mean())
    se = float(np.sqrt(max(cov * (1.0 - cov), 1e-12) / seeds))
    nominal = 1.0 - alpha

    return {
        "seeds": seeds,
        "nominal_coverage": nominal,
        "empirical_coverage": cov,
        "coverage_se": se,
        "coverage_shortfall_in_se": (nominal - cov) / se if se > 0 else 0.0,
        "mean_width_over_truth": float(np.mean(widths)),
        "naive_width_over_truth": float(trials[0]["naive_width_over_truth"]),
        "mean_narrowing_factor": float(np.mean([t["narrowing_factor"] for t in trials])),
        "reliable_fraction": float(reliable.mean()),
        "mean_n_contributing": float(np.mean([t["n_contributing"] for t in trials])),
        "trials": trials,
    }
