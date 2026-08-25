"""The randomised-allow probe.

Defence-only and measurement-only. It does not target, lure, or engage anyone.
It takes the policy's own block decisions and, for a small random fraction,
allows the transaction anyway so the true outcome becomes knowable. It decides
whether *our own* decision gets checked, nothing else.

Definitions used by identification.py:

  observed[i]    true when the label of i is knowable from logged data alone,
                 i.e. the transaction was allowed, or blocked and then probed.
  propensity[i]  P(observed[i] | decision). Exactly 1 for allowed rows because
                 we always learn what we let through, and exactly epsilon for
                 blocked rows. Known by construction, never estimated - this is
                 what makes the Horvitz-Thompson estimator unbiased rather than
                 merely plausible.

Probing costs real money in production: a probed transaction that turns out to
be fraud is a real loss. That is the price of an unbiased measurement and it is
booked openly rather than hidden. Cap it, budget it, and log it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class ProbeError(ValueError):
    """Raised when a probe is configured or applied incoherently."""


@dataclass(frozen=True)
class ProbeResult:
    block_mask: np.ndarray
    is_probed: np.ndarray
    observed: np.ndarray
    propensity: np.ndarray
    epsilon: float

    @property
    def n_blocked(self) -> int:
        return int(self.block_mask.sum())

    @property
    def n_probed(self) -> int:
        return int(self.is_probed.sum())

    def observed_labels(self, true_labels: np.ndarray) -> np.ndarray:
        """Labels where observable, NaN elsewhere.

        Takes ground truth and censors it, which is exactly what production
        does to us. Nothing downstream may read true_labels directly.
        """
        true_labels = np.asarray(true_labels)
        if true_labels.shape != self.observed.shape:
            raise ProbeError(
                f"shape mismatch: labels {true_labels.shape} vs observed {self.observed.shape}"
            )
        out = np.full(len(true_labels), np.nan, dtype=np.float64)
        out[self.observed] = true_labels[self.observed]
        return out

    def summary(self) -> dict:
        return {
            "epsilon": self.epsilon,
            "n_total": len(self.block_mask),
            "n_blocked": self.n_blocked,
            "n_probed": self.n_probed,
            "n_observed": int(self.observed.sum()),
            "observed_fraction": float(self.observed.mean()),
        }


def run(block_mask: np.ndarray, epsilon: float, seed: int = 0) -> ProbeResult:
    """Apply a uniform probe rate to the blocked set.

    epsilon = 0 reproduces a system with no probe, the honest but
    uninformative starting point. epsilon = 1 allows everything the policy
    blocked, which recovers ground truth exactly and defeats the policy.
    Real deployments sit near the low end under a fixed loss budget.
    """
    if not np.isfinite(epsilon) or not 0.0 <= epsilon <= 1.0:
        raise ProbeError(f"epsilon must be in [0, 1], got {epsilon}")

    block_mask = np.asarray(block_mask, dtype=bool)
    if block_mask.ndim != 1:
        raise ProbeError(f"block_mask must be 1-D, got shape {block_mask.shape}")

    rng = np.random.default_rng(seed)
    is_probed = np.zeros(len(block_mask), dtype=bool)

    blocked_idx = np.flatnonzero(block_mask)
    if epsilon > 0 and blocked_idx.size:
        is_probed[blocked_idx] = rng.random(blocked_idx.size) < epsilon

    observed = (~block_mask) | is_probed
    propensity = np.where(block_mask, epsilon, 1.0).astype(np.float64)

    return ProbeResult(
        block_mask=block_mask,
        is_probed=is_probed,
        observed=observed,
        propensity=propensity,
        epsilon=float(epsilon),
    )


def expected_probe_loss(
    block_mask: np.ndarray,
    amounts: np.ndarray,
    true_labels: np.ndarray,
    epsilon: float,
) -> float:
    """Expected fraud value released by probing at rate epsilon.

    Research-time only: it reads ground truth to price the probe before it is
    run. In production this quantity is forecast from historical fraud rates,
    never computed, because the labels do not exist yet.
    """
    block_mask = np.asarray(block_mask, dtype=bool)
    amounts = np.asarray(amounts, dtype=np.float64)
    true_labels = np.asarray(true_labels)
    if not (block_mask.shape == amounts.shape == true_labels.shape):
        raise ProbeError("block_mask, amounts and true_labels must have equal shape")
    return float(epsilon * np.sum(amounts[block_mask] * true_labels[block_mask]))