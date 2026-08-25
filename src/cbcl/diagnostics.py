"""Dataset diagnostics run before trusting any downstream number.

Two failure modes matter here and neither raises an exception on its own:

1. Leakage. A feature encodes the label-generating rule, so the classifier is
   near-perfect and the task is not a fraud problem at all.
2. CBCL degeneracy. The blocked set contains no non-fraud rows, so block-cost
   is identically zero, the Manski bound collapses to [0, 0], and the central
   contribution has nothing to measure.

PaySim triggers both: err_balance_orig is exactly zero for 99.5% of fraud and
9.2% of legitimate rows, because the simulator drains the account by
construction. Verified on the 2.77M-row TRANSFER/CASH_OUT subset.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score

from .schema import Dataset

LEAKAGE_AUC = 0.99
DEGENERATE_FP_FRACTION = 0.01


@dataclass(frozen=True)
class SeparabilityReport:
    per_feature_auc: dict[str, float]
    suspect_features: list[str]

    @property
    def max_auc(self) -> float:
        return max(self.per_feature_auc.values()) if self.per_feature_auc else float("nan")

    def warnings(self) -> list[str]:
        if not self.suspect_features:
            return []
        return [
            f"leakage suspected: {f} alone reaches AUC {self.per_feature_auc[f]:.4f}"
            for f in self.suspect_features
        ]


def separability(data: Dataset, threshold: float = LEAKAGE_AUC) -> SeparabilityReport:
    """Single-feature AUC scan. Any feature near 1.0 encodes the label."""
    y = data.labels()
    if y.sum() == 0 or y.sum() == len(y):
        raise ValueError(f"{data.name}: single-class labels, AUC undefined")

    scores: dict[str, float] = {}
    for col in data.feature_columns:
        v = data.frame[col].to_numpy(dtype=np.float64)
        if not np.isfinite(v).all() or np.ptp(v) == 0:
            continue
        auc = roc_auc_score(y, v)
        # a feature perfectly anti-correlated with the label leaks just as much
        scores[col] = float(max(auc, 1.0 - auc))

    suspect = sorted(
        [c for c, a in scores.items() if a >= threshold],
        key=lambda c: scores[c],
        reverse=True,
    )
    return SeparabilityReport(per_feature_auc=scores, suspect_features=suspect)


@dataclass(frozen=True)
class ViabilityReport:
    n_blocked: int
    n_blocked_fraud: int
    n_blocked_legit: int
    blocked_legit_fraction: float
    degenerate: bool

    def warnings(self) -> list[str]:
        if not self.degenerate:
            return []
        return [
            f"CBCL degenerate: only {self.n_blocked_legit} non-fraud rows in a blocked set "
            f"of {self.n_blocked} ({self.blocked_legit_fraction:.4%}). Block-cost bound "
            "collapses toward zero and the probe has nothing to recover."
        ]


def viability(
    block_mask: np.ndarray,
    labels: np.ndarray,
    min_fraction: float = DEGENERATE_FP_FRACTION,
) -> ViabilityReport:
    """Does the blocked set hold enough non-fraud mass for block-cost to exist?

    Uses ground truth, so it is a research-time check on dataset choice. In
    production these labels are exactly what is unobservable.
    """
    if block_mask.shape != labels.shape:
        raise ValueError(f"shape mismatch: {block_mask.shape} vs {labels.shape}")

    blocked = block_mask.astype(bool)
    fraud = labels.astype(bool)
    n_blocked = int(blocked.sum())
    if n_blocked == 0:
        raise ValueError("empty blocked set; lower the threshold")

    n_fraud = int((blocked & fraud).sum())
    n_legit = n_blocked - n_fraud
    fraction = n_legit / n_blocked

    return ViabilityReport(
        n_blocked=n_blocked,
        n_blocked_fraud=n_fraud,
        n_blocked_legit=n_legit,
        blocked_legit_fraction=fraction,
        degenerate=fraction < min_fraction,
    )