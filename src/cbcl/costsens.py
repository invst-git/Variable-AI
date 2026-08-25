"""Example-dependent cost-sensitive scoring and the cost-optimal decision rule.

Two separate ideas, kept apart because they fail differently:

  training     weight each example by the cost of getting it wrong, so the
                model spends capacity where mistakes are expensive
                (Bahnsen, Aouada & Ottersten, ICMLA 2014)

  deciding     given a calibrated probability, block when the expected cost of
                allowing exceeds the expected cost of blocking

The decision rule, derived. For probability p and amount A:

    E[cost | allow] = p * c_allow(A)
    E[cost | block] = (1 - p) * c_block(A)

Block when the first exceeds the second, i.e.

    p > c_block(A) / (c_allow(A) + c_block(A))  =  p_star(A)

With friction = 0 both costs are proportional to A, so A cancels and p_star is
the constant margin_rate / (fraud_multiplier + margin_rate). A constant
probability threshold is what a quantile block rate already produces, so with
purely proportional costs a cost-aware rule and a cost-blind one give the same
decisions. Amount-dependence appears only once friction > 0, and it is what
makes cost-aware decisioning worth anything at all. Do not read a difference
between the two policies as evidence the method works unless friction > 0.

Calibration is not optional here. p_star is a threshold on a probability, so an
uncalibrated score makes it meaningless. Cost weighting distorts predicted
probabilities by construction, which makes calibration more necessary for the
weighted model, not less. The calibrator is fitted on a slice of the training
window held out from the booster, never on the deploy window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.isotonic import IsotonicRegression

from .cost import CostModel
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


class CostSensitiveError(ValueError):
    """Raised when a cost-sensitive model is fitted or applied incoherently."""


@dataclass(frozen=True)
class ScoredModel:
    model: object
    calibrator: IsotonicRegression | None
    feature_columns: list[str]
    cost_weighted: bool
    backend: str = "lightgbm"

    def raw_score(self, data: Dataset) -> np.ndarray:
        missing = [c for c in self.feature_columns if c not in data.frame.columns]
        if missing:
            raise CostSensitiveError(
                f"{data.name}: missing features {missing[:10]}"
            )
        return self.model.predict_proba(data.frame[self.feature_columns])[:, 1]

    def probability(self, data: Dataset) -> np.ndarray:
        """Calibrated fraud probability. Use this for any cost calculation."""
        raw = self.raw_score(data)
        if self.calibrator is None:
            return raw
        return np.clip(self.calibrator.predict(raw), 0.0, 1.0)


def cost_weights(
    labels: np.ndarray,
    amounts: np.ndarray,
    cost_model: CostModel,
) -> np.ndarray:
    """Weight each example by the cost of misclassifying it.

    A fraud example costs c_allow if missed; a legitimate example costs c_block
    if wrongly blocked. Weights are normalised to mean one so the effective
    sample size, and therefore any regularisation tuned without weights, does
    not shift when the cost model changes.
    """
    labels = np.asarray(labels, dtype=np.float64)
    amounts = np.asarray(amounts, dtype=np.float64)
    if labels.shape != amounts.shape:
        raise CostSensitiveError(
            f"shape mismatch: labels {labels.shape} vs amounts {amounts.shape}"
        )

    w = np.where(labels > 0, cost_model.allow_cost(amounts), cost_model.block_cost(amounts))
    mean = float(w.mean())
    if mean <= 0:
        raise CostSensitiveError(
            "all costs are zero; check margin_rate, friction and fraud_multiplier"
        )
    return w / mean


def _make_estimator(backend: str, params: dict | None):
    """Build an unfitted classifier for the requested backend.

    xgboost is imported lazily so it stays an optional dependency; only the
    GPU tuning path needs it.
    """
    if backend == "lightgbm":
        return LGBMClassifier(**{**DEFAULT_PARAMS, **(params or {})})
    if backend == "xgboost":
        try:
            import xgboost as xgb
        except ImportError as exc:
            raise CostSensitiveError(
                "backend='xgboost' requires xgboost; pip install 'xgboost>=2.0'"
            ) from exc
        defaults = {
            "tree_method": "hist",
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "random_state": 0,
            "verbosity": 0,
        }
        return xgb.XGBClassifier(**{**defaults, **(params or {})})
    raise CostSensitiveError(f"unknown backend {backend!r}")


def fit(
    train: Dataset,
    cost_model: CostModel | None = None,
    calibration_frac: float = 0.2,
    params: dict | None = None,
    backend: str = "lightgbm",
) -> ScoredModel:
    """Fit a scorer, then an isotonic calibrator on a held-out tail slice.

    cost_model=None gives the cost-blind baseline. Pass a CostModel to weight
    training examples by their misclassification cost.

    backend selects the booster. Defaults to lightgbm; pass "xgboost" to use
    parameters produced by scripts/tune_gpu.py, which searches with xgboost
    because its pip wheels ship CUDA support.

    The calibration slice is the tail of the training window by time, not a
    random sample, so calibration is fitted on data later than the booster saw.
    A random slice would leak future information backwards.
    """
    if not 0.0 < calibration_frac < 0.5:
        raise CostSensitiveError(
            f"calibration_frac must be in (0, 0.5), got {calibration_frac}"
        )

    features = train.feature_columns
    if not features:
        raise CostSensitiveError(f"{train.name}: no feature columns")

    frame = train.frame
    n = len(frame)
    cut = int(n * (1.0 - calibration_frac))
    if cut < 1 or cut >= n:
        raise CostSensitiveError(f"{train.name}: too few rows ({n}) to split")

    fit_part, cal_part = frame.iloc[:cut], frame.iloc[cut:]
    y_fit = fit_part["is_fraud"].to_numpy(dtype=np.int8)
    y_cal = cal_part["is_fraud"].to_numpy(dtype=np.int8)

    if y_fit.sum() == 0:
        raise CostSensitiveError(f"{train.name}: no positives in the fit slice")

    weights = None
    if cost_model is not None:
        weights = cost_weights(
            y_fit, fit_part["amount"].to_numpy(dtype=np.float64), cost_model
        )

    model = _make_estimator(backend, params)
    model.fit(fit_part[features], y_fit, sample_weight=weights)

    calibrator = None
    if y_cal.sum() >= 10:
        raw_cal = model.predict_proba(cal_part[features])[:, 1]
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        calibrator.fit(raw_cal, y_cal)

    return ScoredModel(
        model=model,
        calibrator=calibrator,
        feature_columns=features,
        cost_weighted=cost_model is not None,
        backend=backend,
    )


def bayes_threshold(amounts: np.ndarray, cost_model: CostModel) -> np.ndarray:
    """p_star(A), the probability above which blocking is the cheaper action.

    Constant when friction = 0; rising as amounts fall when friction > 0,
    because a fixed per-customer cost dominates a small transaction and makes
    blocking it a bad trade at any plausible probability.
    """
    amounts = np.asarray(amounts, dtype=np.float64)
    block = cost_model.block_cost(amounts)
    allow = cost_model.allow_cost(amounts)
    total = block + allow
    # both costs zero means the decision is free either way; never block
    return np.where(total > 0, block / np.where(total > 0, total, 1.0), 1.0)


def bayes_mask(
    probability: np.ndarray,
    amounts: np.ndarray,
    cost_model: CostModel,
    scale: float = 1.0,
) -> np.ndarray:
    """Block where the expected cost of allowing exceeds that of blocking.

    scale multiplies p_star, giving a knob to trade recall against block rate
    without abandoning the amount-dependent shape of the rule. scale = 1 is the
    cost-optimal point under the stated cost model.
    """
    probability = np.asarray(probability, dtype=np.float64)
    amounts = np.asarray(amounts, dtype=np.float64)
    if probability.shape != amounts.shape:
        raise CostSensitiveError(
            f"shape mismatch: probability {probability.shape} vs amounts {amounts.shape}"
        )
    if scale <= 0:
        raise CostSensitiveError(f"scale must be positive, got {scale}")
    return probability >= np.clip(scale * bayes_threshold(amounts, cost_model), 0.0, 1.0)


def realized_cost(
    block_mask: np.ndarray,
    labels: np.ndarray,
    amounts: np.ndarray,
    cost_model: CostModel,
) -> dict:
    """Total cost under full observability.

    Research-only. In production the block-cost term is exactly the quantity
    the probe exists to estimate, because blocked rows carry no label.
    """
    block_mask = np.asarray(block_mask, dtype=bool)
    labels = np.asarray(labels, dtype=np.float64)
    amounts = np.asarray(amounts, dtype=np.float64)
    if not (block_mask.shape == labels.shape == amounts.shape):
        raise CostSensitiveError("all inputs must share shape")

    fraud = labels > 0
    block_cost = float(np.sum(cost_model.block_cost(amounts[block_mask & ~fraud])))
    allow_cost = float(np.sum(cost_model.allow_cost(amounts[~block_mask & fraud])))
    return {
        "block_cost": block_cost,
        "allow_cost": allow_cost,
        "total_cost": block_cost + allow_cost,
    }


def expected_cost(
    block_mask: np.ndarray,
    probability: np.ndarray,
    amounts: np.ndarray,
    cost_model: CostModel,
) -> float:
    """Expected cost under the model's own probabilities, no labels needed.

    Deterministic given p, so it is the right target when checking whether a
    decision rule is optimal. Realised cost on one draw of labels contains
    sampling noise, and a threshold grid searched against it fits that noise
    and appears to beat the optimal rule by a small margin.
    """
    block_mask = np.asarray(block_mask, dtype=bool)
    probability = np.asarray(probability, dtype=np.float64)
    amounts = np.asarray(amounts, dtype=np.float64)
    if not (block_mask.shape == probability.shape == amounts.shape):
        raise CostSensitiveError("all inputs must share shape")

    block = float(np.sum((1.0 - probability[block_mask]) * cost_model.block_cost(amounts[block_mask])))
    allow = float(np.sum(probability[~block_mask] * cost_model.allow_cost(amounts[~block_mask])))
    return block + allow


def savings(
    block_mask: np.ndarray,
    labels: np.ndarray,
    amounts: np.ndarray,
    cost_model: CostModel,
) -> float:
    """Bahnsen savings: 1 - cost(policy) / cost(blocking nothing).

    Blocking nothing costs every fraud at full allow cost. Savings of zero
    means the policy is no better than having no policy; negative means it is
    actively worse, which a policy tuned on F1 can easily be.
    """
    labels = np.asarray(labels, dtype=np.float64)
    amounts = np.asarray(amounts, dtype=np.float64)
    baseline = float(np.sum(cost_model.allow_cost(amounts[labels > 0])))
    if baseline <= 0:
        return 0.0
    return 1.0 - realized_cost(block_mask, labels, amounts, cost_model)["total_cost"] / baseline


def f1_of(block_mask: np.ndarray, labels: np.ndarray) -> float:
    block_mask = np.asarray(block_mask, dtype=bool)
    fraud = np.asarray(labels) > 0
    tp = int(np.sum(block_mask & fraud))
    fp = int(np.sum(block_mask & ~fraud))
    fn = int(np.sum(~block_mask & fraud))
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom else 0.0


def mask_at_rate(scores: np.ndarray, rate: float) -> np.ndarray:
    """Block the top `rate` fraction by score, selected by rank.

    A quantile threshold compared with >= is not tie-safe. Calibration maps
    large blocks of low scores to exactly the same value, often 0, so the
    quantile lands on that value and the comparison blocks every tied row.
    Observed on PaySim, where a nominal 5% block rate selected 100% of rows.
    Ranking selects exactly ceil(rate * n) rows whatever the ties, breaking
    them by position, which is arbitrary but deterministic.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1:
        raise CostSensitiveError(f"scores must be 1-D, got {scores.shape}")
    if not 0.0 < rate <= 1.0:
        raise CostSensitiveError(f"rate must be in (0, 1], got {rate}")

    n = len(scores)
    k = int(np.ceil(rate * n))
    mask = np.zeros(n, dtype=bool)
    if k <= 0:
        return mask
    # argsort descending; stable so ties resolve by original position
    mask[np.argsort(-scores, kind="stable")[:k]] = True
    return mask


def rate_for_f1(
    scores: np.ndarray,
    labels: np.ndarray,
    target_f1: float,
    n_grid: int = 200,
    max_rate: float = 0.5,
) -> tuple[float, float]:
    """Find the block rate whose F1 is closest to target_f1.

    Works in block rate rather than score threshold so it is tie-safe. F1 is
    not monotone in the rate, so this is a grid search, and the achieved value
    is returned so the caller can check the match is close enough to claim the
    two policies are comparable.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    if scores.shape != labels.shape:
        raise CostSensitiveError("scores and labels must share shape")
    if n_grid < 2:
        raise CostSensitiveError("n_grid must be at least 2")
    if not 0.0 < max_rate <= 1.0:
        raise CostSensitiveError(f"max_rate must be in (0, 1], got {max_rate}")

    order = np.argsort(-scores, kind="stable")
    fraud = (labels > 0).astype(np.int64)[order]
    n = len(scores)
    total_fraud = int(fraud.sum())

    ks = np.unique(np.linspace(1, max(int(max_rate * n), 1), n_grid).astype(np.int64))
    cum_tp = np.cumsum(fraud)

    best_rate, best_f1, best_gap = 1.0 / n, 0.0, np.inf
    for k in ks:
        tp = int(cum_tp[k - 1])
        fp = k - tp
        fn = total_fraud - tp
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom else 0.0
        gap = abs(f1 - target_f1)
        if gap < best_gap:
            best_rate, best_f1, best_gap = k / n, f1, gap
    return best_rate, best_f1