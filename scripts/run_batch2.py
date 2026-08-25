"""Batch 2: bounds, probe, HT estimate, Imbens-Manski interval on real data.

Sweeps block rate and probe rate, then reports interval width against the true
block cost. The truth is used only to score the estimator after the fact; the
estimator itself never sees a blocked label that the probe did not reveal.

Usage:
    python scripts/run_batch2.py --dataset ieee --path data/train_transaction.csv \
        --identity data/train_identity.csv
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from cbcl.adapters import load_ieee_cis, load_paysim, load_sparkov
from cbcl.cost import CostModel
from cbcl.identification import (
    hybrid_bounds,
    imbens_manski_ci,
    reported_interval,
    trivial_bounds,
)
from cbcl.policy import fit, threshold_for_rate
from cbcl.probe import expected_probe_loss, run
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
    ap.add_argument("--block-rates", type=float, nargs="+", default=[0.02, 0.05, 0.10])
    ap.add_argument("--epsilons", type=float, nargs="+", default=[0.0, 0.01, 0.05, 0.20])
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--margin-rate", type=float, default=0.10)
    ap.add_argument("--friction", type=float, default=0.0)
    ap.add_argument("--min-contributing", type=int, default=75)
    args = ap.parse_args()

    data = load(args)
    parts = by_quantile(data)
    cm = CostModel(margin_rate=args.margin_rate, friction=args.friction)

    policy = fit(parts.train, block_rate=args.block_rates[0], calibration=parts.deploy)
    deploy = parts.deploy
    labels = deploy.labels()
    amounts = deploy.amounts()

    print(json.dumps({
        "dataset": data.name,
        "deploy_rows": len(deploy.frame),
        "deploy_fraud_rate": round(deploy.fraud_rate, 6),
        "cost_model": cm.describe(),
    }, indent=2))

    rows = []
    for br in args.block_rates:
        thr = threshold_for_rate(policy, deploy, br)
        mask = policy.block_mask(deploy, threshold=thr)

        blocked_costs = cm.block_cost(amounts[mask])
        blocked_labels = labels[mask]
        truth = float(np.sum((1 - blocked_labels) * blocked_costs))
        naive = trivial_bounds(blocked_costs)

        for eps in args.epsilons:
            if eps == 0.0:
                rows.append({
                    "block_rate": br,
                    "epsilon": 0.0,
                    "n_blocked": int(mask.sum()),
                    "n_probed": 0,
                    "truth": round(truth, 2),
                    "lower": round(naive.lower, 2),
                    "upper": round(naive.upper, 2),
                    "width": round(naive.width, 2),
                    "width_over_truth": round(naive.width / truth, 3) if truth else None,
                    "coverage_raw": 1.0 if naive.contains(truth) else 0.0,
                    "coverage_guarded": 1.0 if naive.contains(truth) else 0.0,
                    "reliable_fraction": 0.0,
                    "n_contributing": 0.0,
                    "probe_loss": 0.0,
                })
                continue

            widths, covered, probed_n = [], 0, []
            g_widths, g_covered, contrib, n_reliable = [], 0, [], 0
            eps_vec = np.full(int(mask.sum()), eps)

            for s in range(args.seeds):
                pr = run(mask, epsilon=eps, seed=s)
                probed_blocked = pr.is_probed[mask]
                obs = np.where(probed_blocked, blocked_labels, np.nan)

                b, est, _ = hybrid_bounds(probed_blocked, eps_vec, blocked_costs, obs)
                lo, hi = imbens_manski_ci(b.lower, b.upper, est.se, est.se, 0.05)
                widths.append(hi - lo)
                covered += lo <= truth <= hi
                probed_n.append(int(probed_blocked.sum()))

                rep = reported_interval(b, est, naive, min_contributing=args.min_contributing)
                g_widths.append(rep.width)
                g_covered += rep.contains(truth)
                n_reliable += rep.reliable
                contrib.append(est.n_contributing)

            rows.append({
                "block_rate": br,
                "epsilon": eps,
                "n_blocked": int(mask.sum()),
                "n_probed": int(np.mean(probed_n)),
                "n_contributing": round(float(np.mean(contrib)), 1),
                "truth": round(truth, 2),
                "ci_width_mean": round(float(np.mean(widths)), 2),
                "width_over_truth": round(float(np.mean(widths)) / truth, 3) if truth else None,
                "coverage_raw": round(covered / args.seeds, 3),
                "coverage_guarded": round(g_covered / args.seeds, 3),
                "reliable_fraction": round(n_reliable / args.seeds, 3),
                "guarded_width_over_truth": (
                    round(float(np.mean(g_widths)) / truth, 3) if truth else None
                ),
                "probe_loss": round(
                    expected_probe_loss(mask, amounts, labels, eps), 2
                ),
            })

    print(json.dumps(rows, indent=2))

    print(
        "\nblock_rate  eps    n_blk  n_prb  n_ctrb   w/truth  cov_raw  cov_grd  "
        "reliable  probe_loss"
    )
    for r in rows:
        w = r.get("width_over_truth")
        print(
            f"{r['block_rate']:>9.2f}  {r['epsilon']:<5.3f}  "
            f"{r['n_blocked']:>5}  {r['n_probed']:>5}  {r['n_contributing']:>6.1f}   "
            f"{(f'{w:.3f}' if w is not None else 'n/a'):>7}  "
            f"{r['coverage_raw']:>7.3f}  {r['coverage_guarded']:>7.3f}  "
            f"{r['reliable_fraction']:>8.3f}  {r['probe_loss']:>10.0f}"
        )


if __name__ == "__main__":
    main()