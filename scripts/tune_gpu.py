"""GPU hyperparameter search for the risk scorer, scored on cost.

Why this exists. A weak baseline makes the whole CBCL argument unconvincing:
if a judge beats the scorer with stock XGBoost, the honest-metrics story
collapses. This is the one part of the project where more compute genuinely
buys something.

Scored on Bahnsen savings, not AUC. Tuning on AUC optimises ranking, and the
project's whole claim is that ranking metrics do not track money. Tuning on AUC
and then reporting cost would repeat the error the project exists to expose.

XGBoost is used rather than LightGBM because pip wheels ship CUDA support, so
device="cuda" works without a source build. LightGBM needs compiling from
source with -DUSE_CUDA=1.

The search is random rather than grid: with eight parameters a grid is
unaffordable and random search covers the space better per trial for the same
budget (Bergstra & Bengio, JMLR 2012).

Usage:
    python scripts/tune_gpu.py --dataset ieee --path data/train_transaction.csv \
        --identity data/train_identity.csv --trials 200 --friction 50 \
        --out models/best_params.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from cbcl.adapters import load_ieee_cis, load_paysim, load_sparkov
from cbcl.cost import CostModel
from cbcl.costsens import cost_weights, mask_at_rate, savings
from cbcl.split import by_quantile

try:
    import xgboost as xgb
except ImportError:  # pragma: no cover - environment dependent
    print("xgboost not installed. pip install xgboost>=2.0", file=sys.stderr)
    raise


SEARCH_SPACE = {
    "max_depth": (3, 12),
    "learning_rate": (0.01, 0.3),
    "subsample": (0.5, 1.0),
    "colsample_bytree": (0.4, 1.0),
    "min_child_weight": (1.0, 50.0),
    "reg_lambda": (0.1, 20.0),
    "reg_alpha": (0.0, 5.0),
    "n_estimators": (200, 1200),
}


def load(args):
    if args.dataset == "paysim":
        return load_paysim(args.path[0])
    if args.dataset == "sparkov":
        return load_sparkov(args.path)
    if args.dataset == "ieee":
        return load_ieee_cis(args.path[0], args.identity)
    raise ValueError(args.dataset)


def gpu_available() -> bool:
    """Try a one-row fit on CUDA. Cheaper and more honest than parsing build info."""
    try:
        clf = xgb.XGBClassifier(
            device="cuda", tree_method="hist", n_estimators=1, verbosity=0
        )
        clf.fit(np.zeros((4, 2)), np.array([0, 1, 0, 1]))
        return True
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"CUDA unavailable ({type(exc).__name__}: {exc}); falling back to CPU",
              file=sys.stderr)
        return False


def sample_params(rng: np.random.Generator) -> dict:
    p = {}
    for name, (lo, hi) in SEARCH_SPACE.items():
        if name in ("max_depth", "n_estimators"):
            p[name] = int(rng.integers(lo, hi + 1))
        elif name == "learning_rate":
            # log-uniform: rates span an order of magnitude
            p[name] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        else:
            p[name] = float(rng.uniform(lo, hi))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["paysim", "sparkov", "ieee"])
    ap.add_argument("--path", required=True, nargs="+")
    ap.add_argument("--identity", default=None)
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--block-rate", type=float, default=0.05)
    ap.add_argument("--margin-rate", type=float, default=0.10)
    ap.add_argument("--friction", type=float, default=0.0)
    ap.add_argument("--fraud-multiplier", type=float, default=4.41)
    ap.add_argument("--cost-weighted", action="store_true",
                    help="weight training examples by misclassification cost")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/best_params.json")
    ap.add_argument("--force-cpu", action="store_true")
    args = ap.parse_args()

    cm = CostModel(
        margin_rate=args.margin_rate,
        friction=args.friction,
        fraud_multiplier=args.fraud_multiplier,
    )

    device = "cpu" if args.force_cpu or not gpu_available() else "cuda"
    print(f"device: {device}", file=sys.stderr)

    data = load(args)
    parts = by_quantile(data)
    features = parts.train.feature_columns

    X_tr = parts.train.frame[features].to_numpy(dtype=np.float32)
    y_tr = parts.train.labels()
    X_va = parts.deploy.frame[features].to_numpy(dtype=np.float32)
    y_va = parts.deploy.labels()
    amt_va = parts.deploy.amounts()

    weights = None
    if args.cost_weighted:
        weights = cost_weights(y_tr, parts.train.amounts(), cm)

    print(json.dumps({
        "dataset": data.name,
        "train_rows": len(X_tr),
        "valid_rows": len(X_va),
        "n_features": len(features),
        "trials": args.trials,
        "device": device,
        "cost_weighted": bool(args.cost_weighted),
        "cost_model": cm.describe(),
        "scored_on": "bahnsen_savings_at_block_rate",
        "block_rate": args.block_rate,
    }, indent=2), file=sys.stderr)

    rng = np.random.default_rng(args.seed)
    best = {"savings": -np.inf, "params": None, "trial": -1}
    history = []
    t_start = time.perf_counter()

    for trial in range(args.trials):
        params = sample_params(rng)
        clf = xgb.XGBClassifier(
            device=device,
            tree_method="hist",
            objective="binary:logistic",
            eval_metric="aucpr",
            random_state=args.seed + trial,
            verbosity=0,
            **params,
        )
        try:
            clf.fit(X_tr, y_tr, sample_weight=weights)
            p_va = clf.predict_proba(X_va)[:, 1]
        except Exception as exc:
            print(f"trial {trial} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue

        mask = mask_at_rate(p_va, args.block_rate)
        s = savings(mask, y_va, amt_va, cm)
        history.append({"trial": trial, "savings": s, **params})

        if s > best["savings"]:
            best = {"savings": s, "params": params, "trial": trial}
            print(f"trial {trial:4d}  savings {s:.6f}  <-- best", file=sys.stderr)
        elif trial % 10 == 0:
            print(f"trial {trial:4d}  savings {s:.6f}", file=sys.stderr)

    elapsed = time.perf_counter() - t_start
    if best["params"] is None:
        print("every trial failed; nothing written", file=sys.stderr)
        raise SystemExit(1)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "best_savings": best["savings"],
        "best_trial": best["trial"],
        "params": best["params"],
        "device": device,
        "trials_completed": len(history),
        "elapsed_seconds": round(elapsed, 1),
        "dataset": data.name,
        "cost_model": cm.describe(),
        "block_rate": args.block_rate,
        "cost_weighted": bool(args.cost_weighted),
        "scored_on": "bahnsen_savings",
        "seed": args.seed,
    }
    out.write_text(json.dumps(payload, indent=2))

    print(json.dumps(payload, indent=2))

    ranked = sorted(history, key=lambda h: -h["savings"])[:5]
    print("\ntop 5 trials by savings:", file=sys.stderr)
    for h in ranked:
        print(
            f"  trial {h['trial']:4d}  savings {h['savings']:.6f}  "
            f"depth {h['max_depth']:2d}  lr {h['learning_rate']:.4f}  "
            f"n_est {h['n_estimators']:4d}",
            file=sys.stderr,
        )

    spread = ranked[0]["savings"] - ranked[-1]["savings"] if len(ranked) >= 5 else None
    if spread is not None and spread < 0.005:
        print(
            f"\nNOTE top-5 savings spread is {spread:.4f}. Tuning is not buying much "
            "on this dataset; the default parameters are close to sufficient and the "
            "GPU budget is better spent elsewhere.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
