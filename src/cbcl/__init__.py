"""CBCL - Counterfactual Block-Cost Ledger.

A block/allow policy observes the true outcome only for what it allows. The
cost of wrongly blocking good customers is therefore not merely unmeasured but
unidentifiable from logs alone. This package treats that as the central problem
rather than an afterthought.

Batch 1: schema, adapters, temporal split, baseline policy, diagnostics.
Batch 2: cost model, randomised-allow probe, partial-identification bounds.
Batch 3: optimal stratified probe allocation under a fraud-loss budget.
"""

from . import (
    adapters, allocation, cost, costsens, diagnostics, identification,
    policy, probe, reveal, schema, split,
)

__all__ = [
    "adapters", "allocation", "cost", "costsens", "diagnostics",
    "identification", "policy", "probe", "reveal", "schema", "split",
]
__version__ = "0.1.0"
