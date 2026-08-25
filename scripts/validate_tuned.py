"""Validate tuned hyperparameters on the untouched holdout window.

Why this exists. scripts/tune_gpu.py picks the best of N trials scored on the
deploy window. The maximum of N noisy draws is biased upward, so the winning
score is not an estimate of how the model performs; it is an estimate plus a
selection premium. Reporting it would be exactly the optimistic-number failure
this project exists to catch.

Two questions, answered separately because conflating them is easy:

  did tuning help?      tuned xgboost against default xgboost, same library,
                        so the difference is the tuning
  is xgboost better?    default xgboost against default lightgbm, same
                        defaults, so the difference is the library

The pipeline default is lightgbm, so a tuned xgboost that beats default
lightgbm proves nothing on its own: the gain could be entirely the library.
Both controls are required.

Every model is refitted on train and scored on holdout, which no tuning trial
and no calibration slice has seen. The gap between a model's deploy score and
its holdout score is reported as selection_premium for the tuned model, and it
is the honest measure of how much the search overfitted.

Usage:
    python scripts/validate_tuned.py --dataset ieee \
        --path data/train_transaction.csv --identity data/train_identity.csv \
        --params models/best_params.json --friction 50
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from cbcl.adapters import load_ieee_cis, load_paysim, load_sparkov
from cbcl.cost import CostModel
from cbcl.costsens import bayes_mask, f1_of, fit, mask_at_rate, realized_cost, savings
from cbcl.split import by_quantile


def load(args):
    if args.dataset == "paysim":
        return load_paysim(args.path[0])
    if args.dataset == "sparkov":
        return load_sparkov(args.path)
    if args.dataset == "ieee":
        return load_ieee_cis(args.path[0], args.identity)
    raise ValueError(args.dataset)


def auc_of(probability, labels):
    labels = np.asarray(labels) > 0
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(probability, kind="mergesort")
    ranks = np.empty(len(probability), dtype=np.float64)
    ranks[order] = np.arange(1, len(probability) + 1)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def score(model, data, cm, block_rate):
    """Savings, F1 and AUC at a fixed block rate, plus the cost-optimal point."""
    p = model.probability(data)
    labels = data.labels()
    amounts = data.amounts()

    mask = mask_at_rate(p, block_rate)
    at_rate = {
        "savings": savings(mask, labels, amounts, cm),
        "f1": f1_of(mask, labels),
        "auc": auc_of(p, labels),
        "total_cost": realized_cost(mask, labels, amounts, cm)["total_cost"],
    }

    bmask = bayes_mask(p, amounts, cm)
    at_bayes = {
        "bayes_block_rate": float(bmask.mean()),
        "bayes_savings": savings(bmask, labels, amounts, cm) if bmask.any() else 0.0,
    }
    return {**at_rate, **at_bayes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["paysim", "sparkov", "ieee"])
    ap.add_argument("--path", required=True, nargs="+")
    ap.add_argument("--identity", default=None)
    ap.add_argument("--params", required=True, help="best_params.json from tune_gpu.py")
    ap.add_argument("--block-rate", type=float, default=0.05)
    ap.add_argument("--margin-rate", type=float, default=0.10)
    ap.add_argument("--friction", type=float, default=0.0)
    ap.add_argument("--fraud-multiplier", type=float, default=4.41)
    ap.add_argument("--cost-weighted", action="store_true", default=True)
    ap.add_argument("--no-cost-weighted", dest="cost_weighted", action="store_false")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    payload = json.loads(Path(args.params).read_text())
    tuned_params = payload["params"]
    tuned_deploy_savings = payload.get("best_savings")

    # tune_gpu.py fits each trial with random_state = seed + trial, set
    # explicitly at construction time, separate from the searched params dict.
    # That value is never written into params, so refitting with params alone
    # silently falls back to whatever the backend default is (0 here), which
    # is not the random_state the winning trial actually used. With
    # colsample_bytree meaningfully below 1.0 this is not cosmetic: measured
    # on a PaySim proxy of the same subsample/colsample shape, random_state
    # alone moved savings by 0.0000 on 1.67M training rows, but IEEE-CIS train
    # is 5x smaller and was not tested directly, so the effect there is
    # unmeasured rather than known to be negligible. Reconstructed exactly
    # instead of assumed.
    reported_seed = payload.get("seed")
    reported_trial = payload.get("best_trial")
    if reported_seed is not None and reported_trial is not None:
        exact_random_state = reported_seed + reported_trial
        fit_params = {**tuned_params, "random_state": exact_random_state}
    else:
        exact_random_state = None
        fit_params = tuned_params
        print(
            "WARN best_params.json has no seed/best_trial; refitting tuned_xgboost "
            "with the backend default random_state, not the value the winning trial "
            "actually used. Any resulting gap will be conflated with the "
            "calibration/full-train pipeline difference below.",
            file=sys.stderr,
        )

    cm = CostModel(
        margin_rate=args.margin_rate,
        friction=args.friction,
        fraud_multiplier=args.fraud_multiplier,
    )

    # the cost model must match the one tuning was scored under, or the
    # comparison is against a different objective entirely
    tuned_cm = payload.get("cost_model", {})
    mismatch = {
        k: (tuned_cm.get(k), v)
        for k, v in cm.describe().items()
        if tuned_cm and abs(tuned_cm.get(k, v) - v) > 1e-12
    }
    if mismatch:
        print(json.dumps({"WARN_cost_model_mismatch": mismatch}, indent=2))

    data = load(args)
    parts = by_quantile(data)
    weight = cm if args.cost_weighted else None

    models = {
        "default_lightgbm": fit(parts.train, cost_model=weight, backend="lightgbm"),
        "default_xgboost": fit(parts.train, cost_model=weight, backend="xgboost"),
        "tuned_xgboost": fit(
            parts.train, cost_model=weight, params=fit_params, backend="xgboost"
        ),
    }

    print(json.dumps({
        "dataset": data.name,
        "train_rows": len(parts.train.frame),
        "deploy_rows": len(parts.deploy.frame),
        "holdout_rows": len(parts.holdout.frame),
        "holdout_fraud_rate": round(parts.holdout.fraud_rate, 6),
        "block_rate": args.block_rate,
        "cost_weighted": bool(args.cost_weighted),
        "cost_model": cm.describe(),
        "tuned_deploy_savings_reported": tuned_deploy_savings,
        "tuned_params": tuned_params,
        "exact_random_state_reconstructed": exact_random_state,
    }, indent=2))

    rows = []
    for name, model in models.items():
        rows.append({
            "model": name,
            "deploy": score(model, parts.deploy, cm, args.block_rate),
            "holdout": score(model, parts.holdout, cm, args.block_rate),
        })

    print(json.dumps(rows, indent=2, default=float))

    print("\nmodel               window    savings      F1     AUC   bayes_rate  bayes_sav")
    for r in rows:
        for w in ("deploy", "holdout"):
            s = r[w]
            print(
                f"{r['model']:<18}  {w:<8}  {s['savings']:>7.4f}  {s['f1']:>6.4f}  "
                f"{s['auc']:>6.4f}  {s['bayes_block_rate']:>10.4f}  "
                f"{s['bayes_savings']:>9.4f}"
            )

    by_name = {r["model"]: r for r in rows}
    tuned_h = by_name["tuned_xgboost"]["holdout"]["savings"]
    tuned_d = by_name["tuned_xgboost"]["deploy"]["savings"]
    xgb_h = by_name["default_xgboost"]["holdout"]["savings"]
    lgb_h = by_name["default_lightgbm"]["holdout"]["savings"]

    tuning_gain = tuned_h - xgb_h
    library_gain = xgb_h - lgb_h
    total_gain = tuned_h - lgb_h

    verdict = {
        "tuned_holdout_savings": tuned_h,
        "tuning_gain_vs_default_xgboost": tuning_gain,
        "library_gain_xgboost_over_lightgbm": library_gain,
        "total_gain_vs_pipeline_default": total_gain,
        # same pipeline, same params, different window: selection plus any
        # genuine distribution shift between the two windows
        "deploy_minus_holdout": tuned_d - tuned_h,
    }
    if tuned_deploy_savings is not None:
        # tune_gpu fits on all of train and scores raw probabilities; this
        # script holds back a calibration slice and scores calibrated ones,
        # so this gap is a pipeline difference, not selection bias
        verdict["pipeline_gap_reported_minus_refit"] = tuned_deploy_savings - tuned_d

    print("\n" + json.dumps(verdict, indent=2, default=float))

    print()
    gap = tuned_d - tuned_h
    print(
        f"Deploy minus holdout {gap:+.4f}: the tuned parameters score {tuned_d:.4f} on "
        f"the window the search selected against and {tuned_h:.4f} on the untouched "
        "holdout, through an identical pipeline. A positive gap is selection premium "
        "plus distribution shift; a negative one means the holdout window is simply "
        "easier. Quote the holdout number either way."
    )
    if tuned_deploy_savings is not None:
        pgap = tuned_deploy_savings - tuned_d
        print(
            f"Pipeline gap {pgap:+.4f}: tune_gpu reported {tuned_deploy_savings:.4f} "
            f"on deploy, this script gets {tuned_d:.4f} for the same parameters on the "
            "same window. Not selection bias. tune_gpu fits on all of train and scores "
            "raw probabilities; this script holds back a calibration slice and scores "
            "calibrated ones."
        )
    if tuning_gain <= 0:
        print(
            f"Tuning did not help: {tuning_gain:+.4f} against default xgboost on "
            "holdout. The search bought nothing; use the defaults and spend the GPU "
            "budget elsewhere."
        )
    elif tuning_gain < 0.01:
        print(
            f"Tuning gain {tuning_gain:+.4f} is under 1 point of savings. Real but "
            "small; check it exceeds run-to-run seed noise before relying on it."
        )
    else:
        print(f"Tuning gain {tuning_gain:+.4f} savings against default xgboost on holdout.")

    if abs(library_gain) > abs(tuning_gain):
        print(
            f"Note: the library change ({library_gain:+.4f}) moves savings more than "
            f"the tuning ({tuning_gain:+.4f}). Attribute the improvement accordingly."
        )

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"rows": rows, "verdict": verdict}, indent=2, default=float))
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()