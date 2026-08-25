"""Batch 3: stratified probe allocation against uniform, on real data.

Answers one question. For the same fraud-loss budget, how much narrower is the
reported interval when the probe is allocated by the closed form rather than
spread evenly?

Three allocations:

    uniform   equal rate everywhere
    oracle    closed form on ground-truth moments, the ceiling
    pilot     closed form on moments estimated from a small pilot probe,
              which is what a deployment can actually do

The pilot budget is charged against the total, so the comparison is honest.

Per-row rates reach hybrid_bounds unmodified. A zero means the stratum is
unidentified and its cost belongs in the bound; clipping zeros to a small
positive value silently removes that mass and yields a narrow wrong interval.
hybrid_bounds rejects such values outright.

Usage:
    python scripts/run_batch3.py --dataset ieee --path data/train_transaction.csv \
        --identity data/train_identity.csv --block-rate 0.05 \
        --min-contributing 409 --count-floor
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from cbcl.adapters import load_ieee_cis, load_paysim, load_sparkov
from cbcl.allocation import (
    allocate_with_count_floor,
    estimate_counts,
    estimate_moments,
    optimal_epsilon,
    oracle_counts,
    oracle_moments,
    stratify_by_quantile,
    uniform_epsilon,
)
from cbcl.cost import CostModel
from cbcl.identification import hybrid_bounds, reported_interval, trivial_bounds
from cbcl.policy import fit, threshold_for_rate
from cbcl.split import by_quantile


def load(args):
    if args.dataset == "paysim":
        return load_paysim(args.path[0])
    if args.dataset == "sparkov":
        return load_sparkov(args.path)
    if args.dataset == "ieee":
        return load_ieee_cis(args.path[0], args.identity)
    raise ValueError(args.dataset)


def probe_with_rates(eps_row, seed):
    return np.random.default_rng(seed).random(len(eps_row)) < eps_row


def evaluate(eps_row, costs, labels, truth, naive, min_contributing, seeds):
    """Monte Carlo the reported interval for a given per-row allocation."""
    widths, hits, contrib, reliable = [], 0, [], 0
    bounded_frac = 0.0
    total_cost = float(costs.sum())

    for s in range(seeds):
        pr = probe_with_rates(eps_row, seed=s)
        obs = np.where(pr, labels, np.nan)
        b, est, rep = hybrid_bounds(pr, eps_row, costs, obs)
        interval = reported_interval(b, est, naive, min_contributing=min_contributing)
        widths.append(interval.width)
        hits += interval.contains(truth)
        contrib.append(est.n_contributing)
        reliable += interval.reliable
        bounded_frac = rep["cost_mass_bounded"] / total_cost if total_cost else 0.0

    return {
        "mean_width": float(np.mean(widths)),
        "width_over_truth": float(np.mean(widths)) / truth if truth else None,
        "coverage": hits / seeds,
        "mean_n_contributing": float(np.mean(contrib)),
        "reliable_fraction": reliable / seeds,
        "cost_mass_bounded_frac": bounded_frac,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["paysim", "sparkov", "ieee"])
    ap.add_argument("--path", required=True, nargs="+")
    ap.add_argument("--identity", default=None)
    ap.add_argument("--block-rate", type=float, default=0.05)
    ap.add_argument("--budget-fracs", type=float, nargs="+",
                    default=[0.02, 0.05, 0.10, 0.20])
    ap.add_argument("--n-strata", type=int, default=10)
    ap.add_argument("--pilot-epsilon", type=float, default=0.01)
    ap.add_argument("--eps-max", type=float, default=0.5)
    ap.add_argument("--seeds", type=int, default=300)
    ap.add_argument("--min-contributing", type=int, default=75)
    ap.add_argument("--margin-rate", type=float, default=0.10)
    ap.add_argument("--safety-margin", type=float, default=0.2)
    ap.add_argument("--count-margin", type=float, default=0.15)
    ap.add_argument("--count-floor", action="store_true",
                    help="apply the calibrated count floor as a second constraint")
    args = ap.parse_args()

    data = load(args)
    parts = by_quantile(data)
    cm = CostModel(margin_rate=args.margin_rate)

    policy = fit(parts.train, block_rate=args.block_rate, calibration=parts.deploy)
    deploy = parts.deploy
    thr = threshold_for_rate(policy, deploy, args.block_rate)
    mask = policy.block_mask(deploy, threshold=thr)

    amounts = deploy.amounts()[mask]
    labels = deploy.labels()[mask].astype(np.float64)
    costs = cm.block_cost(amounts)
    truth = float(np.sum((1.0 - labels) * costs))
    naive = trivial_bounds(costs)
    n_blocked = len(costs)

    strata = stratify_by_quantile(amounts, n_strata=args.n_strata)
    V_true, L_true = oracle_moments(strata, costs, amounts, labels)
    M_true = oracle_counts(strata, labels)
    total_fraud_value = float(L_true.sum())

    pilot_row = np.full(n_blocked, args.pilot_epsilon)
    pilot_probed = probe_with_rates(pilot_row, seed=99_991)
    pilot_obs = np.where(pilot_probed, labels, np.nan)
    V_hat, L_hat = estimate_moments(strata, costs, amounts, pilot_obs, pilot_row)
    M_hat = estimate_counts(strata, pilot_obs, pilot_row)
    pilot_spend = float(args.pilot_epsilon * total_fraud_value)

    print(json.dumps({
        "dataset": data.name,
        "block_rate": args.block_rate,
        "n_blocked": n_blocked,
        "n_strata": int(strata.max()) + 1,
        "true_block_cost": round(truth, 2),
        "total_fraud_value_in_blocked": round(total_fraud_value, 2),
        "naive_width_over_truth": round(naive.width / truth, 3) if truth else None,
        "pilot_epsilon": args.pilot_epsilon,
        "pilot_spend": round(pilot_spend, 2),
        "min_contributing": args.min_contributing,
        "count_floor_active": bool(args.count_floor),
        "safety_margin": args.safety_margin,
        "count_margin": args.count_margin,
        "seeds": args.seeds,
    }, indent=2))

    rows, reports = [], []
    for frac in args.budget_fracs:
        budget = frac * total_fraud_value
        remaining = max(budget - pilot_spend, 0.0)

        uni = uniform_epsilon(V_true, L_true, budget, eps_max=args.eps_max)

        if args.count_floor:
            ora, ora_rep = allocate_with_count_floor(
                V_true, L_true, M_true, budget,
                min_count=args.min_contributing, eps_max=args.eps_max,
            )
            pil, pil_rep = allocate_with_count_floor(
                V_hat, L_hat, M_hat, remaining,
                min_count=args.min_contributing, eps_max=args.eps_max,
                safety_margin=args.safety_margin, count_margin=args.count_margin,
            )
            reports.append({
                "budget_frac": frac,
                "oracle_basis": ora_rep["basis"],
                "oracle_feasible": ora_rep["feasible"],
                "oracle_blend": round(ora_rep["blend_weight"], 4),
                "oracle_count_chosen": round(ora_rep["count_chosen"], 1),
                "pilot_basis": pil_rep["basis"],
                "pilot_feasible": pil_rep["feasible"],
                "pilot_target_count": round(pil_rep["target_count"], 1),
                "pilot_count_estimated": round(pil_rep["count_chosen"], 1),
            })
        else:
            ora = optimal_epsilon(V_true, L_true, budget, eps_max=args.eps_max)
            pil = optimal_epsilon(V_hat, L_hat, remaining, eps_max=args.eps_max)

        for name, alloc in (("uniform", uni), ("oracle", ora), ("pilot", pil)):
            eps_row = alloc.epsilon[strata]
            res = evaluate(
                eps_row, costs, labels, truth, naive,
                args.min_contributing, args.seeds,
            )
            spend = float(np.sum(alloc.epsilon * L_true))
            if name == "pilot":
                spend += pilot_spend
            rows.append({
                "budget_frac": frac,
                "allocation": name,
                "spend_frac": round(spend / total_fraud_value, 4),
                "predicted_se": round(float(np.sqrt(alloc.predicted_variance)), 2)
                if np.isfinite(alloc.predicted_variance) else None,
                **{k: (round(v, 4) if isinstance(v, float) else v)
                   for k, v in res.items()},
            })

    if reports:
        print(json.dumps(reports, indent=2))
    print(json.dumps(rows, indent=2))

    print("\nbudget  alloc     spend   n_ctrb  bounded  width/truth  coverage  reliable")
    for r in rows:
        w = r["width_over_truth"]
        print(
            f"{r['budget_frac']:>6.2f}  {r['allocation']:<8}  {r['spend_frac']:>5.3f}  "
            f"{r['mean_n_contributing']:>6.1f}  {r['cost_mass_bounded_frac']:>7.3f}  "
            f"{(f'{w:.3f}' if w is not None else 'n/a'):>11}  "
            f"{r['coverage']:>8.3f}  {r['reliable_fraction']:>8.3f}"
        )

    print("\nRatio of optimal to uniform width at equal budget:")
    for frac in args.budget_fracs:
        sel = {r["allocation"]: r for r in rows if r["budget_frac"] == frac}
        u = sel["uniform"]["mean_width"]
        if u:
            print(
                f"  budget {frac:.2f}:  oracle {sel['oracle']['mean_width'] / u:.3f}x   "
                f"pilot {sel['pilot']['mean_width'] / u:.3f}x"
            )

    worst = min((r["coverage"] for r in rows), default=1.0)
    if worst < 0.90:
        print(f"\nWARN worst coverage {worst:.3f} below 0.90; interval is not trustworthy")


if __name__ == "__main__":
    main()