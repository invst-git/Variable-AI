"""Risk scorer and the block/allow decision it drives.

A policy here is a score plus a threshold, nothing more. Keeping it that thin
means the identification maths downstream is correct for any scorer, so the
model can be swapped without touching the estimator.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from .schema import Dataset

DEFAULT_PARAMS = {
    "n_estimators": 400,
    "num_leaves": 63,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "min_child_samples": 50,
    "random_state": 0,
    "n_jobs": -1,
    "verbosity": -1,
}


class PolicyError(ValueError):
    """Raised when a policy is fitted or applied to an incompatible frame."""


@dataclass(frozen=True)
class Policy:
    model: LGBMClassifier
    feature_columns: list[str]
    block_rate: float
    threshold: float

    def score(self, data: Dataset) -> np.ndarray:
        """Fraud probability per row, in the order the frame is given."""
        X = self._align(data)
        return self.model.predict_proba(X)[:, 1]

    def block_mask(self, data: Dataset, threshold: float | None = None) -> np.ndarray:
        """True where the policy blocks. Threshold defaults to the fitted one."""
        cut = self.threshold if threshold is None else threshold
        return self.score(data) >= cut

    def _align(self, data: Dataset) -> pd.DataFrame:
        missing = [c for c in self.feature_columns if c not in data.frame.columns]
        if missing:
            raise PolicyError(
                f"{data.name}: missing features the policy was fitted on: {missing[:10]}"
            )
        return data.frame[self.feature_columns]


def fit(
    train: Dataset,
    block_rate: float,
    calibration: Dataset | None = None,
    params: dict | None = None,
) -> Policy:
    """Fit a scorer, then set the threshold to block exactly block_rate of volume.

    The threshold is taken on `calibration` when supplied. Setting it on the
    training scores would bias it, because the model has already seen those rows.
    """
    if not 0.0 < block_rate < 1.0:
        raise PolicyError(f"block_rate must be in (0, 1), got {block_rate}")

    features = train.feature_columns
    if not features:
        raise PolicyError(f"{train.name}: no feature columns")

    y = train.labels()
    if y.sum() == 0:
        raise PolicyError(f"{train.name}: no positive labels to fit on")

    model = LGBMClassifier(**{**DEFAULT_PARAMS, **(params or {})})
    model.fit(train.frame[features], y)

    source = calibration if calibration is not None else train
    fitted = Policy(model=model, feature_columns=features, block_rate=block_rate, threshold=0.0)
    threshold = float(np.quantile(fitted.score(source), 1.0 - block_rate))

    return Policy(
        model=model,
        feature_columns=features,
        block_rate=block_rate,
        threshold=threshold,
    )


def threshold_for_rate(policy: Policy, data: Dataset, block_rate: float) -> float:
    """Threshold that blocks block_rate of `data`, without refitting the model."""
    if not 0.0 < block_rate < 1.0:
        raise PolicyError(f"block_rate must be in (0, 1), got {block_rate}")
    return float(np.quantile(policy.score(data), 1.0 - block_rate))


def confusion(mask: np.ndarray, labels: np.ndarray) -> dict:
    """Counts under full observability. Only valid where labels are known."""
    if mask.shape != labels.shape:
        raise PolicyError(f"shape mismatch: mask {mask.shape} vs labels {labels.shape}")
    blocked = mask.astype(bool)
    fraud = labels.astype(bool)
    tp = int(np.sum(blocked & fraud))
    fp = int(np.sum(blocked & ~fraud))
    fn = int(np.sum(~blocked & fraud))
    tn = int(np.sum(~blocked & ~fraud))
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "block_rate": (tp + fp) / len(blocked),
    }