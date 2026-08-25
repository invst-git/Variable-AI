"""Batch 4, demo moment 1: same F1, different money.

Two policies are matched on F1 and then compared on what they actually cost.
If the costs differ materially, F1 could not have told them apart, and neither
could AUC. That is the argument in one table.

The cost comparison is reported twice on purpose:

    realized     computed from ground truth. Available here only because this
                 is a research dataset. In production the block-cost half of
                 this number does not exist, which is the whole problem.

    CBCL         what a deployment could actually report: a probe-based
                 interval, or the Manski bound where the probe is too small.

The second is the honest column. The first is there to show the second is
telling the truth.

Note on friction. With friction = 0 both cost terms are proportional to the
amount, the cost-optimal threshold is a constant, and a cost-aware decision
rule reduces to a cost-blind one. Any difference then comes only from the two
models ranking differently, not from the decision rule. Pass --friction > 0 to
exercise the amount-dependent rule.

Usage:
    python scripts/run_batch4.py --dataset ieee --path data/train_transaction.csv \
        --identity data/train_identity.csv --friction 50 \
        --min-contributing 409 --probe-budget 0.20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from cbcl.adapters import load_ieee_cis, load_paysim, load_sparkov
from cbcl.allocation import oracle_moments, stratify_by_quantile, uniform_epsilon
from cbcl.cost import CostModel
from cbcl.costsens import (
    bayes_mask,
    bayes_threshold,
    f1_of,
    fit,
    mask_at_rate,
    rate_for_f1,
    realized_cost,
    savings,
)
from cbcl.identification import hybrid_bounds, reported_interval, trivial_bounds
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
    """Rank AUC without a sklearn import, via the Mann-Whitney identity."""
    labels = np.asarray(labels) > 0
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(probability, kind="mergesort")
    ranks = np.empty(len(probability), dtype=np.float64)
    ranks[order] = np.arange(1, len(probability) + 1)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def cbcl_interval(mask, labels, amounts, cm, budget_frac, min_contributing, seeds, eps_max):
    """Probe the blocked set and report the interval a deployment could state."""
    costs = cm.block_cost(amounts[mask])
    blocked_labels = labels[mask].astype(np.float64)
    blocked_amounts = amounts[mask]
    naive = trivial_bounds(costs)
    truth = float(np.sum((1.0 - blocked_labels) * costs))

    strata = stratify_by_quantile(blocked_amounts, n_strata=10)
    _, L_true = oracle_moments(strata, costs, blocked_amounts, blocked_labels)
    total_fraud_value = float(L_true.sum())
    alloc = uniform_epsilon(
        *oracle_moments(strata, costs, blocked_amounts, blocked_labels),
        budget_frac * total_fraud_value,
        eps_max=eps_max,
    )
    eps_row = alloc.epsilon[strata]

    widths, hits, contrib, reliable = [], 0, [], 0
    lows, highs = [], []
    for s in range(seeds):
        pr = np.random.default_rng(s).random(len(costs)) < eps_row
        obs = np.where(pr, blocked_labels, np.nan)
        b, est, _ = hybrid_bounds(pr, eps_row, costs, obs)
        interval = reported_interval(b, est, naive, min_contributing=min_contributing)
        widths.append(interval.width)
        lows.append(interval.lower)
        highs.append(interval.upper)
        hits += interval.contains(truth)
        contrib.append(est.n_contributing)
        reliable += interval.reliable

    return {
        "true_block_cost": truth,
        "naive_upper": naive.upper,
        "ci_lower_mean": float(np.mean(lows)),
        "ci_upper_mean": float(np.mean(highs)),
        "ci_width_mean": float(np.mean(widths)),
        "coverage": hits / seeds,
        "mean_n_contributing": float(np.mean(contrib)),
        "reliable_fraction": reliable / seeds,
        "probe_spend": float(np.sum(eps_row * 0) + alloc.spent),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["paysim", "sparkov", "ieee"])
    ap.add_argument("--path", required=True, nargs="+")
    ap.add_argument("--identity", default=None)
    ap.add_argument("--reference-block-rate", type=float, default=0.05)
    ap.add_argument("--margin-rate", type=float, default=0.10)
    ap.add_argument("--friction", type=float, default=0.0)
    ap.add_argument("--fraud-multiplier", type=float, default=4.41)
    ap.add_argument("--probe-budget", type=float, default=0.20)
    ap.add_argument("--eps-max", type=float, default=0.5)
    ap.add_argument("--min-contributing", type=int, default=75)
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument(
        "--aware-params", default=None,
        help="best_params.json from tune_gpu.py; if given, the cost_aware model "
             "uses these tuned xgboost params instead of default lightgbm",
    )
    args = ap.parse_args()

    cm = CostModel(
        margin_rate=args.margin_rate,
        friction=args.friction,
        fraud_multiplier=args.fraud_multiplier,
    )

    if args.friction == 0.0:
        print(
            "WARN friction=0: both cost terms scale with amount, so the "
            "cost-optimal threshold is constant and the cost-aware decision rule "
            "coincides with a flat threshold. Any difference below comes from the "
            "two models ranking differently, not from cost-aware decisioning. "
            "Pass --friction > 0 to exercise the amount-dependent rule.",
            file=sys.stderr,
        )

    data = load(args)
    parts = by_quantile(data)
    deploy = parts.deploy
    report = parts.holdout
    # report is scored on holdout, never touched by tune_gpu.py's search, so
    # a tuned model's numbers here carry no selection premium. deploy is kept
    # only to show, explicitly, how much larger the number would look if it
    # were quoted from the window the search optimised against.
    labels = report.labels()
    amounts = report.amounts()

    blind = fit(parts.train)

    if args.aware_params:
        payload = json.loads(Path(args.aware_params).read_text())
        seed, trial = payload.get("seed"), payload.get("best_trial")
        fit_params = dict(payload["params"])
        if seed is not None and trial is not None:
            fit_params["random_state"] = seed + trial
        else:
            print(
                "WARN aware_params has no seed/best_trial; refitting with default "
                "random_state, not the value the winning search trial used.",
                file=sys.stderr,
            )
        aware = fit(parts.train, cost_model=cm, params=fit_params, backend="xgboost")
        print(f"cost_aware model: tuned xgboost from {args.aware_params}", file=sys.stderr)
    else:
        aware = fit(parts.train, cost_model=cm)
        print("cost_aware model: default lightgbm (pass --aware-params to use a tuned model)",
              file=sys.stderr)

    p_blind = blind.probability(report)
    p_aware = aware.probability(report)
    p_blind_deploy = blind.probability(deploy)
    p_aware_deploy = aware.probability(deploy)

    print(json.dumps({
        "dataset": data.name,
        "deploy_rows": len(deploy.frame),
        "deploy_fraud_rate": round(deploy.fraud_rate, 6),
        "cost_model": cm.describe(),
        "bayes_threshold_at_median_amount": round(
            float(bayes_threshold(np.array([float(np.median(amounts))]), cm)[0]), 6
        ),
        "auc_blind": round(auc_of(p_blind, labels), 6),
        "auc_aware": round(auc_of(p_aware, labels), 6),
    }, indent=2))

    # reference operating point: cost-blind model at the stated block rate.
    # selected by rank, not by a quantile threshold, because calibration ties
    # large blocks of scores at one value and >= then blocks all of them
    mask_blind = mask_at_rate(p_blind, args.reference_block_rate)
    target_f1 = f1_of(mask_blind, labels)

    # same review budget, no threshold engineering either direction. This is
    # the comparison a risk team actually faces: "we review 5% of volume,
    # which model do we run." Immune to "you just let it block more".
    mask_same_rate = mask_at_rate(p_aware, args.reference_block_rate)

    # matched point: cost-aware model tuned to the same F1. Kept for
    # continuity with earlier runs; matching a ranking metric can force a
    # threshold neither model would use in production, and can invert the
    # conclusion the same-rate and bayes comparisons agree on.
    rate_aware, f1_aware = rate_for_f1(p_aware, labels, target_f1)
    mask_aware = mask_at_rate(p_aware, rate_aware)

    # cost-optimal point: each model's own bayes threshold. Not the same rate
    # as cost_blind, so read alongside same_rate, not instead of it.
    mask_bayes = bayes_mask(p_aware, amounts, cm)

    policies = [
        ("cost_blind", mask_blind, p_blind),
        ("cost_aware_same_rate", mask_same_rate, p_aware),
        ("cost_aware_matched_f1", mask_aware, p_aware),
        ("cost_aware_bayes", mask_bayes, p_aware),
    ]

    rows = []
    for name, mask, prob in policies:
        if not mask.any():
            print(f"WARN policy {name} blocks nothing; skipping", file=sys.stderr)
            continue
        rc = realized_cost(mask, labels, amounts, cm)
        interval = cbcl_interval(
            mask, labels, amounts, cm, args.probe_budget,
            args.min_contributing, args.seeds, args.eps_max,
        )
        rows.append({
            "policy": name,
            "block_rate": float(mask.mean()),
            "f1": f1_of(mask, labels),
            "auc": auc_of(prob, labels),
            "realized_block_cost": rc["block_cost"],
            "realized_allow_cost": rc["allow_cost"],
            "realized_total_cost": rc["total_cost"],
            "savings": savings(mask, labels, amounts, cm),
            **{f"cbcl_{k}": v for k, v in interval.items()},
        })

    print(json.dumps(rows, indent=2, default=float))

    print("\npolicy                    blk_rate      F1     AUC    total_cost   savings")
    for r in rows:
        print(
            f"{r['policy']:<24}  {r['block_rate']:>8.4f}  {r['f1']:>6.4f}  "
            f"{r['auc']:>6.4f}  {r['realized_total_cost']:>11.0f}  {r['savings']:>8.4f}"
        )

    print("\npolicy                    true_blk_cost   CBCL interval          width  cover  rel")
    for r in rows:
        print(
            f"{r['policy']:<24}  {r['cbcl_true_block_cost']:>13.0f}   "
            f"[{r['cbcl_ci_lower_mean']:>8.0f}, {r['cbcl_ci_upper_mean']:>8.0f}]  "
            f"{r['cbcl_ci_width_mean']:>10.0f}  {r['cbcl_coverage']:>5.3f}  "
            f"{r['cbcl_reliable_fraction']:>4.2f}"
        )

    by_name = {r["policy"]: r for r in rows}

    # the headline comparison: identical review budget, no threshold games
    if "cost_blind" in by_name and "cost_aware_same_rate" in by_name:
        a, b = by_name["cost_blind"], by_name["cost_aware_same_rate"]
        cost_gap = b["realized_total_cost"] - a["realized_total_cost"]
        rel = cost_gap / a["realized_total_cost"] if a["realized_total_cost"] else 0.0
        print(
            f"\nSame rate ({args.reference_block_rate:.2%} both), holdout window: "
            f"cost difference {cost_gap:+.0f} ({rel:+.2%} of the cost-blind policy). "
            "This is the number to quote; nothing about either threshold was chosen "
            "after seeing this result."
        )
        if abs(rel) < 0.02:
            print(
                "NOTE cost difference is under 2%. On this dataset and cost model the "
                "two policies are close to equivalent at equal review budget, which is "
                "a negative result and should be reported as one.",
                file=sys.stderr,
            )

    matched = [r for r in rows if r["policy"] in ("cost_blind", "cost_aware_matched_f1")]
    if len(matched) == 2:
        a, b = matched
        f1_gap = abs(a["f1"] - b["f1"])
        cost_gap = b["realized_total_cost"] - a["realized_total_cost"]
        rel = cost_gap / a["realized_total_cost"] if a["realized_total_cost"] else 0.0
        print(
            f"F1 matched to {f1_gap:.4f} at rate {rate_aware:.4%}. Cost difference "
            f"{cost_gap:+.0f} ({rel:+.2%})."
        )
        if f1_gap > 0.02:
            print(
                "WARN F1 gap exceeds 0.02; not comparable.", file=sys.stderr
            )

    # contamination readout: how much larger would this look on the window
    # tune_gpu.py actually optimised against, for the aware model specifically
    if args.aware_params:
        mask_aware_deploy = mask_at_rate(p_aware_deploy, args.reference_block_rate)
        deploy_labels, deploy_amounts = deploy.labels(), deploy.amounts()
        deploy_savings = savings(mask_aware_deploy, deploy_labels, deploy_amounts, cm)
        holdout_savings = savings(mask_same_rate, labels, amounts, cm)
        print(
            f"\nContamination check, same rate, aware model: deploy savings "
            f"{deploy_savings:.4f} vs holdout savings {holdout_savings:.4f} "
            f"(deploy minus holdout {deploy_savings - holdout_savings:+.4f}). "
            "Deploy is the window aware_params was tuned against; do not quote it.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()