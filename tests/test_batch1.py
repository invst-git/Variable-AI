"""Batch 1 invariants: schema contract, split leakage, policy threshold."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cbcl.policy import PolicyError, confusion, fit, threshold_for_rate
from cbcl.schema import AMOUNT, LABEL, TIME, TXN_ID, SchemaError, finalize, validate
from cbcl.split import SplitError, by_cutoffs, by_quantile


def make_frame(n=2000, seed=0, fraud_rate=0.05):
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    noise = rng.normal(size=n)
    score = signal * 2.0 + noise
    cut = np.quantile(score, 1.0 - fraud_rate)
    return pd.DataFrame({
        TXN_ID: np.arange(n),
        TIME: np.sort(rng.uniform(0, 1000, size=n)),
        AMOUNT: rng.gamma(2.0, 500.0, size=n),
        LABEL: (score >= cut).astype(np.int8),
        "f_signal": signal,
        "f_noise": noise,
    })


def make_dataset(**kwargs):
    return finalize(make_frame(**kwargs), name="synthetic", time_unit="unit")


def test_validate_accepts_wellformed():
    validate(make_frame())


def test_validate_rejects_missing_required():
    frame = make_frame().drop(columns=[AMOUNT])
    with pytest.raises(SchemaError, match="missing required columns"):
        validate(frame)


def test_validate_rejects_duplicate_ids():
    frame = make_frame()
    frame.loc[1, TXN_ID] = frame.loc[0, TXN_ID]
    with pytest.raises(SchemaError, match="duplicate"):
        validate(frame)


def test_validate_rejects_unsorted_time():
    frame = make_frame()
    frame = frame.iloc[::-1].reset_index(drop=True)
    with pytest.raises(SchemaError, match="sorted"):
        validate(frame)


def test_validate_rejects_negative_amount():
    frame = make_frame()
    frame.loc[0, AMOUNT] = -1.0
    with pytest.raises(SchemaError, match="negative"):
        validate(frame)


def test_validate_rejects_non_binary_label():
    frame = make_frame()
    frame.loc[0, LABEL] = 2
    with pytest.raises(SchemaError, match="binary"):
        validate(frame)


def test_validate_rejects_no_features():
    frame = make_frame().drop(columns=["f_signal", "f_noise"])
    with pytest.raises(SchemaError, match="prefix"):
        validate(frame)


def test_finalize_sorts_by_time():
    frame = make_frame().sample(frac=1.0, random_state=1)
    data = finalize(frame, name="shuffled", time_unit="unit")
    assert data.frame[TIME].is_monotonic_increasing


def test_split_partitions_without_overlap():
    data = make_dataset()
    s = by_quantile(data, train_frac=0.6, deploy_frac=0.25)
    total = len(s.train.frame) + len(s.deploy.frame) + len(s.holdout.frame)
    assert total == len(data.frame)
    assert s.train.frame[TIME].max() < s.deploy.frame[TIME].min()
    assert s.deploy.frame[TIME].max() < s.holdout.frame[TIME].min()


def test_split_ids_are_disjoint():
    data = make_dataset()
    s = by_quantile(data)
    ids = [set(getattr(s, p).frame[TXN_ID]) for p in ("train", "deploy", "holdout")]
    assert ids[0] & ids[1] == set()
    assert ids[1] & ids[2] == set()
    assert ids[0] & ids[2] == set()


def test_split_rejects_invalid_fractions():
    data = make_dataset()
    with pytest.raises(SplitError, match="< 1"):
        by_quantile(data, train_frac=0.8, deploy_frac=0.3)


def test_split_rejects_inverted_cutoffs():
    data = make_dataset()
    with pytest.raises(SplitError, match="must be <"):
        by_cutoffs(data, t_train_end=500.0, t_deploy_end=100.0)


def test_split_rejects_part_without_fraud():
    data = make_dataset()
    with pytest.raises(SplitError, match="fraud rows"):
        by_cutoffs(data, t_train_end=1.0, t_deploy_end=2.0)


def test_policy_block_rate_matches_target():
    data = make_dataset(n=6000)
    s = by_quantile(data)
    target = 0.05
    p = fit(s.train, block_rate=target, calibration=s.deploy)
    realized = p.block_mask(s.deploy).mean()
    assert abs(realized - target) < 0.01


def test_policy_beats_random_on_recall():
    data = make_dataset(n=6000)
    s = by_quantile(data)
    p = fit(s.train, block_rate=0.10, calibration=s.deploy)
    stats = confusion(p.block_mask(s.deploy), s.deploy.labels())
    assert stats["recall"] > 0.10


def test_policy_rejects_bad_block_rate():
    data = make_dataset()
    s = by_quantile(data)
    with pytest.raises(PolicyError, match="block_rate"):
        fit(s.train, block_rate=1.5)


def test_policy_rejects_missing_features():
    data = make_dataset()
    s = by_quantile(data)
    p = fit(s.train, block_rate=0.05, calibration=s.deploy)
    stripped = s.deploy.frame.drop(columns=["f_signal"])
    broken = type(s.deploy)(frame=stripped, name="broken", time_unit="unit")
    with pytest.raises(PolicyError, match="missing features"):
        p.score(broken)


def test_threshold_monotone_in_block_rate():
    data = make_dataset(n=6000)
    s = by_quantile(data)
    p = fit(s.train, block_rate=0.05, calibration=s.deploy)
    lo = threshold_for_rate(p, s.deploy, 0.01)
    hi = threshold_for_rate(p, s.deploy, 0.20)
    assert lo > hi


def test_confusion_counts_sum_to_total():
    data = make_dataset()
    s = by_quantile(data)
    p = fit(s.train, block_rate=0.05, calibration=s.deploy)
    stats = confusion(p.block_mask(s.deploy), s.deploy.labels())
    assert stats["tp"] + stats["fp"] + stats["fn"] + stats["tn"] == len(s.deploy.frame)


def test_confusion_rejects_shape_mismatch():
    with pytest.raises(PolicyError, match="shape mismatch"):
        confusion(np.array([True, False]), np.array([1, 0, 1]))


def test_separability_flags_leaked_feature():
    from cbcl.diagnostics import separability
    frame = make_frame(n=3000)
    frame["f_leak"] = frame[LABEL].to_numpy(dtype=float)
    data = finalize(frame, name="leaky", time_unit="unit")
    rep = separability(data)
    assert "f_leak" in rep.suspect_features
    assert rep.per_feature_auc["f_leak"] > 0.99
    assert rep.warnings()


def test_separability_clean_data_has_no_suspects():
    from cbcl.diagnostics import separability
    rep = separability(make_dataset(n=3000))
    assert rep.suspect_features == []
    assert rep.warnings() == []


def test_separability_catches_inverted_leak():
    from cbcl.diagnostics import separability
    frame = make_frame(n=3000)
    frame["f_inv"] = 1.0 - frame[LABEL].to_numpy(dtype=float)
    data = finalize(frame, name="inv", time_unit="unit")
    assert "f_inv" in separability(data).suspect_features


def test_viability_flags_degenerate_blocked_set():
    from cbcl.diagnostics import viability
    labels = np.zeros(1000, dtype=np.int8)
    labels[:50] = 1
    mask = np.zeros(1000, dtype=bool)
    mask[:50] = True
    rep = viability(mask, labels)
    assert rep.degenerate
    assert rep.n_blocked_legit == 0
    assert rep.warnings()


def test_viability_accepts_realistic_blocked_set():
    from cbcl.diagnostics import viability
    labels = np.zeros(1000, dtype=np.int8)
    labels[:50] = 1
    mask = np.zeros(1000, dtype=bool)
    mask[:200] = True
    rep = viability(mask, labels)
    assert not rep.degenerate
    assert rep.n_blocked_legit == 150


def test_viability_rejects_empty_blocked_set():
    from cbcl.diagnostics import viability
    with pytest.raises(ValueError, match="empty blocked set"):
        viability(np.zeros(10, dtype=bool), np.ones(10, dtype=np.int8))