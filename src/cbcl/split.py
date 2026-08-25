"""Time-ordered train/deploy/holdout split.

Random splits leak future information into the past and inflate every metric
downstream. The whole CBCL argument depends on the deploy window being genuinely
unseen when the policy is fitted, so the split is by time and never by row.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .schema import LABEL, TIME, Dataset


@dataclass(frozen=True)
class Split:
    train: Dataset
    deploy: Dataset
    holdout: Dataset

    def summary(self) -> dict:
        return {part: getattr(self, part).summary() for part in ("train", "deploy", "holdout")}


class SplitError(ValueError):
    """Raised when a split would be degenerate or leak across boundaries."""


def by_quantile(
    data: Dataset,
    train_frac: float = 0.60,
    deploy_frac: float = 0.25,
    min_fraud_per_part: int = 1,
) -> Split:
    """Split at time quantiles so each part holds a contiguous period.

    train_frac + deploy_frac must be < 1; the remainder becomes the holdout.
    """
    if train_frac <= 0 or deploy_frac <= 0:
        raise SplitError("train_frac and deploy_frac must be positive")
    if train_frac + deploy_frac >= 1.0:
        raise SplitError(
            f"train_frac + deploy_frac must be < 1, got {train_frac + deploy_frac}"
        )

    t = data.frame[TIME].to_numpy()
    t_train_end = float(np.quantile(t, train_frac))
    t_deploy_end = float(np.quantile(t, train_frac + deploy_frac))

    if not (t_train_end < t_deploy_end):
        raise SplitError(
            f"time quantiles collapse: train_end={t_train_end}, deploy_end={t_deploy_end}. "
            "Time column likely has too few distinct values for this split."
        )

    return by_cutoffs(data, t_train_end, t_deploy_end, min_fraud_per_part)


def by_cutoffs(
    data: Dataset,
    t_train_end: float,
    t_deploy_end: float,
    min_fraud_per_part: int = 1,
) -> Split:
    """Split at explicit time cutoffs. Boundaries are inclusive on the left part."""
    if t_train_end >= t_deploy_end:
        raise SplitError(f"t_train_end ({t_train_end}) must be < t_deploy_end ({t_deploy_end})")

    frame = data.frame
    t = frame[TIME].to_numpy()

    parts = {
        "train": frame[t <= t_train_end],
        "deploy": frame[(t > t_train_end) & (t <= t_deploy_end)],
        "holdout": frame[t > t_deploy_end],
    }

    built = {}
    for name, part in parts.items():
        if len(part) == 0:
            raise SplitError(f"{name} split is empty at cutoffs ({t_train_end}, {t_deploy_end})")
        n_fraud = int(part[LABEL].sum())
        if n_fraud < min_fraud_per_part:
            raise SplitError(
                f"{name} split has {n_fraud} fraud rows, need >= {min_fraud_per_part}. "
                "Widen the window or lower min_fraud_per_part."
            )
        built[name] = Dataset(
            frame=part.reset_index(drop=True),
            name=f"{data.name}:{name}",
            time_unit=data.time_unit,
        )

    _assert_disjoint(built)
    return Split(**built)


def _assert_disjoint(parts: dict[str, Dataset]) -> None:
    """Catch overlapping time ranges before they become a leakage bug."""
    order = ["train", "deploy", "holdout"]
    for earlier, later in zip(order, order[1:]):
        hi = parts[earlier].frame[TIME].max()
        lo = parts[later].frame[TIME].min()
        if hi >= lo:
            raise SplitError(
                f"time overlap: {earlier} ends at {hi}, {later} starts at {lo}"
            )