"""Batch 1 end-to-end check: load, split, fit, report.

Usage:
    python scripts/run_batch1.py --dataset paysim --path data/paysim.parquet
    python scripts/run_batch1.py --dataset sparkov --path data/fraudTrain.csv data/fraudTest.csv
    python scripts/run_batch1.py --dataset ieee --path data/train_transaction.csv --identity data/train_identity.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from cbcl.adapters import load_ieee_cis, load_paysim, load_sparkov
from cbcl.diagnostics import separability, viability
from cbcl.policy import confusion, fit
from cbcl.split import by_quantile


def load(args):
    if args.dataset == "paysim":
        return load_paysim(args.path[0])
    if args.dataset == "sparkov":
        return load_sparkov(args.path)
    if args.dataset == "ieee":
        return load_ieee_cis(args.path[0], args.identity)
    raise ValueError(f"unknown dataset {args.dataset}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["paysim", "sparkov", "ieee"])
    ap.add_argument("--path", required=True, nargs="+")
    ap.add_argument("--identity", default=None)
    ap.add_argument("--block-rate", type=float, default=0.02)
    ap.add_argument("--train-frac", type=float, default=0.60)
    ap.add_argument("--deploy-frac", type=float, default=0.25)
    args = ap.parse_args()

    t0 = time.perf_counter()
    data = load(args)
    t_load = time.perf_counter() - t0
    print(json.dumps({"stage": "load", "seconds": round(t_load, 2), **data.summary()}, indent=2))

    parts = by_quantile(data, args.train_frac, args.deploy_frac)
    print(json.dumps({"stage": "split", **parts.summary()}, indent=2, default=str))

    t1 = time.perf_counter()
    policy = fit(parts.train, block_rate=args.block_rate, calibration=parts.deploy)
    t_fit = time.perf_counter() - t1

    mask = policy.block_mask(parts.deploy)
    stats = confusion(mask, parts.deploy.labels())
    print(json.dumps({
        "stage": "policy",
        "fit_seconds": round(t_fit, 2),
        "n_features": len(policy.feature_columns),
        "threshold": f"{policy.threshold:.6e}",
        "target_block_rate": args.block_rate,
        **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in stats.items()},
    }, indent=2))

    sep = separability(parts.train)
    via = viability(mask, parts.deploy.labels())
    print(json.dumps({
        "stage": "diagnostics",
        "max_single_feature_auc": round(sep.max_auc, 6),
        "suspect_features": sep.suspect_features,
        "n_blocked": via.n_blocked,
        "n_blocked_legit": via.n_blocked_legit,
        "blocked_legit_fraction": round(via.blocked_legit_fraction, 6),
        "cbcl_degenerate": via.degenerate,
    }, indent=2))

    for w in sep.warnings() + via.warnings():
        print(f"WARN {w}", file=sys.stderr)

    drift = abs(stats["block_rate"] - args.block_rate)
    if drift > 0.005:
        print(f"WARN block rate drift {drift:.4f} exceeds 0.005", file=sys.stderr)


if __name__ == "__main__":
    main()