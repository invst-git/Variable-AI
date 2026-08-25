"""Measure the minimum contributing sample size for nominal interval coverage.

The default MIN_CONTRIBUTING in identification.py was measured on one
configuration. Fraud rate, cost dispersion and block rate all move it, so it
must be re-measured per dataset rather than inherited.

Uses ground truth to score coverage after the fact. That is legitimate here:
this is a research-time calibration on a labelled dataset, not a production
measurement. The threshold it produces is then usable in production, because
n_contributing is observable without labels.

Usage:
    python scripts/calibrate_min_contributing.py --dataset ieee \
        --path data/train_transaction.csv --identity data/train_identity.csv \
        --block-rate 0.05
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from cbcl.adapters import load_ieee_cis, load_paysim, load_sparkov
from cbcl.cost import CostModel
from cbcl.identification import hybrid_bounds, imbens_manski_ci
from cbcl.policy import fit, threshold_for_rate
from cbcl.probe import run
from cbcl.split import by_quantile


def load(args):
    if args.dataset == "paysim":
        return load_paysim(args.path[0])
    if args.dataset == "sparkov":
        return load_sparkov(args.path)
    if args.dataset == "ieee":
        return load_ieee_cis(args.path[0], args.identity)
    raise ValueError(args.dataset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["paysim", "sparkov", "ieee"])
    ap.add_argument("--path", required=True, nargs="+")
    ap.add_argument("--identity", default=None)
    ap.add_argument("--block-rate", type=float, default=0.05)
    ap.add_argument("--epsilons", type=float, nargs="+",
                    default=[0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.40])
    ap.add_argument("--seeds", type=int, default=600)
    ap.add_argument("--target", type=float, default=0.94)
    ap.add_argument("--margin-rate", type=float, default=0.10)
    args = ap.parse_args()

    data = load(args)
    parts = by_quantile(data)
    cm = CostModel(margin_rate=args.margin_rate)

    policy = fit(parts.train, block_rate=args.block_rate, calibration=parts.deploy)
    deploy = parts.deploy
    labels = deploy.labels()
    amounts = deploy.amounts()

    thr = threshold_for_rate(policy, deploy, args.block_rate)
    mask = policy.block_mask(deploy, threshold=thr)
    blocked_costs = cm.block_cost(amounts[mask])
    blocked_labels = labels[mask]
    truth = float(np.sum((1 - blocked_labels) * blocked_costs))
    n_blocked = int(mask.sum())

    print(json.dumps({
        "dataset": data.name,
        "block_rate": args.block_rate,
        "n_blocked": n_blocked,
        "n_legit_blocked": int((blocked_labels == 0).sum()),
        "true_block_cost": round(truth, 2),
        "seeds": args.seeds,
        "target_coverage": args.target,
    }, indent=2))

    rows = []
    for eps in args.epsilons:
        hits, contrib, widths = 0, [], []
        eps_vec = np.full(n_blocked, eps)
        for s in range(args.seeds):
            pr = run(mask, epsilon=eps, seed=s).is_probed[mask]
            obs = np.where(pr, blocked_labels, np.nan)
            b, est, _ = hybrid_bounds(pr, eps_vec, blocked_costs, obs)
            lo, hi = imbens_manski_ci(b.lower, b.upper, est.se, est.se, 0.05)
            hits += lo <= truth <= hi
            contrib.append(est.n_contributing)
            widths.append(hi - lo)
        cov = hits / args.seeds
        se = float(np.sqrt(max(cov * (1.0 - cov), 1e-12) / args.seeds))
        rows.append({
            "epsilon": eps,
            "mean_n_contributing": round(float(np.mean(contrib)), 1),
            "coverage": round(cov, 4),
            "coverage_se": round(se, 4),
            "coverage_minus_2se": round(cov - 2 * se, 4),
            "mean_width": round(float(np.mean(widths)), 2),
            "width_over_truth": round(float(np.mean(widths)) / truth, 3) if truth else None,
        })

    print(json.dumps(rows, indent=2))

    # strict: point estimate clears target. conservative: clears it by 2 se,
    # so a Monte Carlo fluctuation cannot be mistaken for a real pass.
    strict = [r for r in rows if r["coverage"] >= args.target]
    conservative = [r for r in rows if r["coverage_minus_2se"] >= args.target]
    indistinguishable = [
        r for r in rows
        if r not in strict and r["coverage"] + 2 * r["coverage_se"] >= args.target
    ]

    print("\n  eps   n_contrib   coverage      se   cov-2se   width/truth")
    for r in rows:
        w = r["width_over_truth"]
        if r in conservative:
            flag = "  clears by 2se"
        elif r in strict:
            flag = "  clears on point est"
        elif r in indistinguishable:
            flag = "  within noise of target"
        else:
            flag = ""
        print(
            f"{r['epsilon']:>6.3f}  {r['mean_n_contributing']:>9.1f}  "
            f"{r['coverage']:>8.4f}  {r['coverage_se']:>6.4f}  "
            f"{r['coverage_minus_2se']:>7.4f}  "
            f"{(f'{w:.3f}' if w else 'n/a'):>11}{flag}"
        )

    def floor_of(rs):
        return int(np.ceil(min(r["mean_n_contributing"] for r in rs))) if rs else None

    strict_floor, cons_floor = floor_of(strict), floor_of(conservative)

    print()
    if strict_floor is None:
        print(
            f"No epsilon reached coverage {args.target}. Raise --epsilons or widen "
            "the deploy window. Do not report a narrow interval at any setting here."
        )
        return

    print(f"min_contributing = {strict_floor}   (point estimate >= {args.target})")
    if cons_floor is not None and cons_floor != strict_floor:
        print(f"conservative     = {cons_floor}   (>= {args.target} by 2 standard errors)")
    if indistinguishable:
        lo = min(r["mean_n_contributing"] for r in indistinguishable)
        print(
            f"note: settings down to n_contributing ~ {lo:.0f} are within Monte Carlo "
            f"noise of the target (se ~ {rows[0]['coverage_se']:.4f} at {args.seeds} seeds). "
            "Raise --seeds to separate them rather than paying probe budget for noise."
        )
    print("Pass to reported_interval(min_contributing=...). Do not reuse the default blindly.")


if __name__ == "__main__":
    main()