"""Canonical transaction schema shared by every dataset adapter."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TXN_ID = "txn_id"
TIME = "t"
AMOUNT = "amount"
LABEL = "is_fraud"

REQUIRED = (TXN_ID, TIME, AMOUNT, LABEL)
FEATURE_PREFIX = "f_"


class SchemaError(ValueError):
    """Raised when a frame does not satisfy the canonical contract."""


@dataclass(frozen=True)
class Dataset:
    frame: pd.DataFrame
    name: str
    time_unit: str

    @property
    def feature_columns(self) -> list[str]:
        return [c for c in self.frame.columns if c.startswith(FEATURE_PREFIX)]

    @property
    def n_fraud(self) -> int:
        return int(self.frame[LABEL].sum())

    @property
    def fraud_rate(self) -> float:
        return float(self.frame[LABEL].mean())

    def features(self) -> pd.DataFrame:
        return self.frame[self.feature_columns]

    def labels(self) -> np.ndarray:
        return self.frame[LABEL].to_numpy(dtype=np.int8)

    def amounts(self) -> np.ndarray:
        return self.frame[AMOUNT].to_numpy(dtype=np.float64)

    def summary(self) -> dict:
        return {
            "name": self.name,
            "rows": len(self.frame),
            "features": len(self.feature_columns),
            "n_fraud": self.n_fraud,
            "fraud_rate": self.fraud_rate,
            "time_unit": self.time_unit,
            "t_min": float(self.frame[TIME].min()),
            "t_max": float(self.frame[TIME].max()),
        }


def validate(frame: pd.DataFrame, name: str = "frame") -> None:
    """Fail loudly and specifically rather than let a bad frame reach the model."""
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise SchemaError(
            f"{name}: missing required columns {missing}; present={list(frame.columns)[:20]}"
        )

    if len(frame) == 0:
        raise SchemaError(f"{name}: empty frame")

    if frame[TXN_ID].duplicated().any():
        n = int(frame[TXN_ID].duplicated().sum())
        raise SchemaError(f"{name}: {n} duplicate {TXN_ID} values")

    for col in (TIME, AMOUNT):
        if not pd.api.types.is_numeric_dtype(frame[col]):
            raise SchemaError(f"{name}: {col} must be numeric, got {frame[col].dtype}")
        if frame[col].isna().any():
            raise SchemaError(f"{name}: {col} contains NaN")

    if (frame[AMOUNT] < 0).any():
        raise SchemaError(f"{name}: negative {AMOUNT} values present")

    labels = frame[LABEL].dropna().unique()
    unexpected = set(np.asarray(labels).tolist()) - {0, 1}
    if unexpected:
        raise SchemaError(f"{name}: {LABEL} must be binary 0/1, found {sorted(unexpected)}")

    features = [c for c in frame.columns if c.startswith(FEATURE_PREFIX)]
    if not features:
        raise SchemaError(f"{name}: no columns with prefix {FEATURE_PREFIX!r}")

    non_numeric = [c for c in features if not pd.api.types.is_numeric_dtype(frame[c])]
    if non_numeric:
        raise SchemaError(f"{name}: non-numeric feature columns {non_numeric[:10]}")

    if not frame[TIME].is_monotonic_increasing:
        raise SchemaError(f"{name}: rows must be sorted by {TIME} ascending")


def require_columns(frame: pd.DataFrame, expected: list[str], source: str) -> None:
    """Guard adapters against silent schema drift in the raw files."""
    missing = [c for c in expected if c not in frame.columns]
    if missing:
        raise SchemaError(
            f"{source}: expected columns absent {missing}. "
            f"Found {len(frame.columns)} columns: {sorted(frame.columns)[:30]}"
        )


def finalize(frame: pd.DataFrame, name: str, time_unit: str) -> Dataset:
    """Sort, reindex, validate. Every adapter exits through here."""
    out = frame.sort_values(TIME, kind="mergesort").reset_index(drop=True)
    validate(out, name)
    return Dataset(frame=out, name=name, time_unit=time_unit)