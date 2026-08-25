"""Example-dependent costs for a block/allow decision.

Every parameter here is an assumption supplied by the operator, not a measured
fact. They are kept in one place so a reviewer can change them and re-read every
downstream number, rather than having constants scattered through the estimator.

Defaults and their provenance:

  fraud_multiplier = 4.41
      LexisNexis Risk Solutions, True Cost of Fraud Study, Financial Services
      and Lending, April 2024: each USD 1 of fraud costs a US financial
      institution USD 4.41 once investigation and remediation are counted.
      Vendor-published. Directional, not audited.

  margin_rate = 0.10
      Placeholder. Gross margin lost when a legitimate sale is blocked. Varies
      by merchant category and must be set per deployment.

  friction = 0.0
      Fixed per-customer cost of a wrongful block, beyond the lost margin
      (support contact, lifetime-value decay). Signifyd reports that among
      customers with three or more previously approved orders, a false decline
      is followed by a 65% fall in order count and a 16% fall in average order
      value. That is a real effect with no defensible single rupee figure, so
      the default is zero and the operator must set it deliberately.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CostModel:
    margin_rate: float = 0.10
    friction: float = 0.0
    fraud_multiplier: float = 4.41

    def __post_init__(self):
        if self.margin_rate < 0:
            raise ValueError(f"margin_rate must be >= 0, got {self.margin_rate}")
        if self.friction < 0:
            raise ValueError(f"friction must be >= 0, got {self.friction}")
        if self.fraud_multiplier < 0:
            raise ValueError(f"fraud_multiplier must be >= 0, got {self.fraud_multiplier}")

    def block_cost(self, amount: np.ndarray) -> np.ndarray:
        """Cost incurred if a blocked transaction was in fact legitimate."""
        amount = np.asarray(amount, dtype=np.float64)
        return self.margin_rate * amount + self.friction

    def allow_cost(self, amount: np.ndarray) -> np.ndarray:
        """Cost incurred if an allowed transaction was in fact fraud."""
        amount = np.asarray(amount, dtype=np.float64)
        return self.fraud_multiplier * amount

    def describe(self) -> dict:
        return {
            "margin_rate": self.margin_rate,
            "friction": self.friction,
            "fraud_multiplier": self.fraud_multiplier,
        }