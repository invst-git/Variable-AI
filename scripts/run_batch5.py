"""Batch 5, demo moment 2: the censor-reveal.

Demo moment 1 shows the number is better. This shows the number is honest,
which is the harder and less common claim.

Staged in four acts:

    1  no probe. State the only honest thing available from logs alone, and
       show it is useless. This is where every fraud system in production
       currently sits, without saying so.
    2  probe. State a specific claim from observable data only. The withheld
       labels are not in scope for the function that produces this.
    3  reveal. Unseal the labels we hid from ourselves and check the claim
       held. One trial, watchable.
    4  repeat. Do it N times and report how often the claim held against the
       nominal rate. One lucky trial proves nothing; a coverage rate does.

Act 4 is the one that matters. A narrow interval that covers 60% of the time
is worse than a wide one that covers 95%, and only act 4 can tell them apart.

Usage:
    python scripts/run_batch5.py --dataset ieee \
        --path data/train_transaction.csv --identity data/train_identity.csv \
        --friction 50 --min-contributing 409 --block-rate 0.05 \
        --epsilon 0.20 --seeds 300
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from cbcl.adapters import load_ieee_cis, load_paysim, load_sparkov
from cbcl.cost import CostModel
from cbcl.costsens import fit, mask_at_rate
from cbcl.reveal import coverage_study, run_trial, score, seal, state_claim
from cbcl.split import by_quantile

PROBE_SEED_BASE = 900_000


def load(args):
    if args.dataset == "paysim":
        return load_paysim(args.path[0])
    if args.dataset == "sparkov":
        return load_sparkov(args.path)
    if args.dataset == "ieee":
        return load_ieee_cis(args.path[0], args.identity)
    raise ValueError(args.dataset)


def money(x):
    return f"{x:,.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["paysim", "sparkov", "ieee"])
    ap.add_argument("--path", required=True, nargs="+")
    ap.add_argument("--identity", default=None)
    ap.add_argument("--block-rate", type=float, default=0.05)
    ap.add_argument("--epsilon", type=float, default=0.20)
    ap.add_argument("--margin-rate", type=float, default=0.10)
    ap.add_argument("--friction", type=float, default=0.0)
    ap.add_argument("--fraud-multiplier", type=float, default=4.41)
    ap.add_argument("--min-contributing", type=int, default=75)
    ap.add_argument("--seeds", type=int, default=300)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--demo-seed", type=int, default=PROBE_SEED_BASE + 7)
    args = ap.parse_args()

    cm = CostModel(
        margin_rate=args.margin_rate,
        friction=args.friction,
        fraud_multiplier=args.fraud_multiplier,
    )

    data = load(args)
    parts = by_quantile(data)
    report = parts.holdout

    model = fit(parts.train, cost_model=cm)
    p = model.probability(report)
    mask = mask_at_rate(p, args.block_rate)

    labels = report.labels().astype(np.float64)
    amounts = report.amounts()

    print(json.dumps({
        "dataset": data.name,
        "window": "holdout",
        "rows": len(report.frame),
        "block_rate": float(mask.mean()),
        "n_blocked": int(mask.sum()),
        "cost_model": cm.describe(),
        "epsilon": args.epsilon,
        "min_contributing": args.min_contributing,
        "nominal_coverage": 1.0 - args.alpha,
    }, indent=2))

    # ---- act 1: what a deployment can say today, with no probe -------------
    sealed0, truth = seal(mask, labels, amounts, cm, epsilon=0.0, seed=args.demo_seed)
    claim0 = state_claim(sealed0, args.min_contributing, args.alpha)
    s0 = score(claim0, truth)

    print("\n" + "=" * 72)
    print("ACT 1  no probe: what the logs alone can honestly support")
    print("=" * 72)
    print(f"  blocked transactions          {sealed0.n_blocked:,}")
    print(f"  claim                         [{money(claim0.interval.lower)}, "
          f"{money(claim0.interval.upper)}]")
    print(f"  width                         {money(claim0.interval.width)}")
    print(f"  basis                         {claim0.interval.basis}")
    print(f"  width as a multiple of truth  {s0['naive_width_over_truth']:.2f}x")
    print("  This interval is correct and useless. Every fraud system without a")
    print("  probe is standing here, whether or not it reports the fact.")

    # ---- act 2: probe, and state a claim ----------------------------------
    sealed, truth = seal(mask, labels, amounts, cm, args.epsilon, seed=args.demo_seed)
    claim = state_claim(sealed, args.min_contributing, args.alpha)

    print("\n" + "=" * 72)
    print(f"ACT 2  probe at {args.epsilon:.0%}: the claim, from observable data only")
    print("=" * 72)
    print(f"  probed                        {sealed.n_probed:,} of {sealed.n_blocked:,}")
    print(f"  of those, turned out legit    {sealed.n_revealed_legit:,}")
    print(f"  contributing rows             {claim.n_contributing:,} "
          f"(floor {args.min_contributing})")
    print(f"  claim                         [{money(claim.interval.lower)}, "
          f"{money(claim.interval.upper)}]")
    print(f"  width                         {money(claim.interval.width)}")
    print(f"  basis                         {claim.interval.basis}")
    print(f"  certified                     {claim.interval.reliable}")
    if not claim.interval.reliable:
        print("  NOTE the guard refused to certify this. Too few contributing rows,")
        print("       so it fell back to the act 1 bound rather than state a narrow")
        print("       number it cannot stand behind.")

    # ---- act 3: reveal -----------------------------------------------------
    s = score(claim, truth)
    print("\n" + "=" * 72)
    print("ACT 3  reveal: unseal what we hid from ourselves")
    print("=" * 72)
    print(f"  true block cost               {money(truth.block_cost)}")
    print(f"  claimed interval              [{money(claim.interval.lower)}, "
          f"{money(claim.interval.upper)}]")
    print(f"  truth inside the interval     {s['held']}")
    print(f"  legitimate customers blocked  {truth.n_legit_blocked:,}")
    print(f"  fraud correctly blocked       {truth.n_fraud_blocked:,}")
    print(f"  narrowing against act 1       {s['narrowing_factor']:.1f}x")

    # ---- act 4: coverage ---------------------------------------------------
    print("\n" + "=" * 72)
    print(f"ACT 4  repeat {args.seeds} times: did the claim hold, or were we lucky")
    print("=" * 72)
    study = coverage_study(
        mask, labels, amounts, cm, args.epsilon,
        args.min_contributing, args.seeds, args.alpha,
    )
    print(f"  nominal coverage              {study['nominal_coverage']:.3f}")
    print(f"  empirical coverage            {study['empirical_coverage']:.3f} "
          f"(se {study['coverage_se']:.3f})")
    print(f"  shortfall in standard errors  {study['coverage_shortfall_in_se']:+.2f}")
    print(f"  mean width / truth            {study['mean_width_over_truth']:.3f}")
    print(f"  act 1 width / truth           {study['naive_width_over_truth']:.3f}")
    print(f"  mean narrowing                {study['mean_narrowing_factor']:.1f}x")
    print(f"  certified fraction            {study['reliable_fraction']:.3f}")
    print(f"  mean contributing rows        {study['mean_n_contributing']:.1f}")

    shortfall = study["coverage_shortfall_in_se"]
    print()
    if shortfall > 3.0:
        print(
            f"FAIL empirical coverage is {shortfall:.1f} standard errors below "
            "nominal. The interval is not honest at this setting. Do not present "
            "this result; raise the probe rate or the contributing floor.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if shortfall > 2.0:
        print(
            f"WARN coverage is {shortfall:.1f} standard errors low. Borderline. "
            "Increase --seeds to separate a real shortfall from noise before "
            "relying on this.",
            file=sys.stderr,
        )
    else:
        print(
            f"Coverage holds: claimed {study['nominal_coverage']:.0%}, achieved "
            f"{study['empirical_coverage']:.1%} over {args.seeds} independent "
            f"trials, while narrowing the honest interval "
            f"{study['mean_narrowing_factor']:.1f}x against having no probe at all."
        )

    summary = {k: v for k, v in study.items() if k != "trials"}
    print("\n" + json.dumps({
        "act1": claim0.as_dict() | {"score": s0},
        "act2_3": claim.as_dict() | {"score": s},
        "act4": summary,
    }, indent=2, default=float))


if __name__ == "__main__":
    main()
