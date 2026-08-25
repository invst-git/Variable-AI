"""Batch 5 invariants: the seal holds, the claim is blind, coverage is honest.

The load-bearing tests are the seal-integrity ones. If SealedBatch can leak a
withheld label, or state_claim can reach ground truth, then the whole
censor-reveal demonstration proves nothing and the coverage numbers are
circular.
"""

from __future__ import annotations

import numpy as np
import pytest

from cbcl.cost import CostModel
from cbcl.reveal import (
    HiddenTruth,
    RevealError,
    SealedBatch,
    coverage_study,
    run_trial,
    score,
    seal,
    state_claim,
)


# Probe seeds are offset far from data seeds. Sharing a seed makes the probe
# redraw the same uniform stream that produced the labels, so probed and
# fraudulent become the same condition; seal() now raises on that, and these
# tests must not trip it by accident.
PROBE_SEED = 900_000


def make_case(n=4000, fraud_rate=0.30, seed=0):
    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < fraud_rate).astype(np.float64)
    amounts = rng.gamma(1.4, 400.0, size=n)
    mask = np.ones(n, dtype=bool)
    return mask, labels, amounts


def test_seal_hides_unprobed_labels():
    mask, labels, amounts = make_case()
    cm = CostModel()
    sealed, _ = seal(mask, labels, amounts, cm, epsilon=0.10, seed=PROBE_SEED + 1)
    unprobed = ~sealed.is_probed
    assert np.isnan(sealed.revealed_labels[unprobed]).all()
    assert sealed.n_probed < sealed.n_blocked


def test_seal_reveals_exactly_the_probed_rows():
    mask, labels, amounts = make_case(n=2000)
    cm = CostModel()
    sealed, _ = seal(mask, labels, amounts, cm, epsilon=0.25, seed=PROBE_SEED + 2)
    seen = ~np.isnan(sealed.revealed_labels)
    assert np.array_equal(seen, sealed.is_probed)
    assert np.array_equal(sealed.revealed_labels[seen], labels[sealed.is_probed])


def test_sealed_batch_rejects_a_leak():
    """Constructing a batch with a label on an unprobed row must fail."""
    n = 10
    with pytest.raises(RevealError, match="seal leaks"):
        SealedBatch(
            costs=np.ones(n),
            amounts=np.ones(n),
            is_probed=np.zeros(n, dtype=bool),
            epsilon=np.full(n, 0.1),
            revealed_labels=np.zeros(n),
            n_blocked=n,
        )


def test_hidden_truth_matches_definition():
    mask, labels, amounts = make_case(n=3000, seed=3)
    cm = CostModel()
    _, truth = seal(mask, labels, amounts, cm, epsilon=0.1, seed=PROBE_SEED + 3)
    expected = float(np.sum((1.0 - labels) * cm.block_cost(amounts)))
    assert truth.block_cost == pytest.approx(expected)
    assert truth.n_legit_blocked == int(np.sum(labels == 0))
    assert truth.n_fraud_blocked == int(np.sum(labels == 1))


def test_sealed_batch_is_invariant_to_hidden_labels():
    """Flipping every withheld label must not change the sealed state at all.

    Stronger than checking the claim is equal: if the SealedBatch itself is
    byte-identical under two different hidden truths, then state_claim cannot
    distinguish them regardless of what it does internally. The withheld labels
    are not merely unused, they are absent.

    Built without a second seal() call, because flipping hidden labels creates
    exactly the probe/label dependence seal() is right to reject.
    """
    n = 3000
    rng = np.random.default_rng(21)
    amounts = rng.gamma(1.4, 400.0, size=n)
    labels_a = (rng.random(n) < 0.3).astype(np.float64)
    cm = CostModel()

    sealed_a, truth_a = seal(
        np.ones(n, dtype=bool), labels_a, amounts, cm, 0.2, seed=PROBE_SEED + 21
    )

    # the alternative world: every hidden label flipped, probed ones untouched
    labels_b = labels_a.copy()
    hidden = ~sealed_a.is_probed
    labels_b[hidden] = 1.0 - labels_b[hidden]
    assert not np.array_equal(labels_a, labels_b), "the two worlds must differ"

    revealed_b = np.full(n, np.nan)
    revealed_b[sealed_a.is_probed] = labels_b[sealed_a.is_probed]
    sealed_b = SealedBatch(
        costs=sealed_a.costs,
        amounts=sealed_a.amounts,
        is_probed=sealed_a.is_probed,
        epsilon=sealed_a.epsilon,
        revealed_labels=revealed_b,
        n_blocked=n,
    )

    assert np.array_equal(
        sealed_a.revealed_labels[sealed_a.is_probed],
        sealed_b.revealed_labels[sealed_b.is_probed],
    )
    assert np.array_equal(
        np.isnan(sealed_a.revealed_labels), np.isnan(sealed_b.revealed_labels)
    )

    claim_a = state_claim(sealed_a, min_contributing=50)
    claim_b = state_claim(sealed_b, min_contributing=50)
    assert claim_a.interval.lower == pytest.approx(claim_b.interval.lower)
    assert claim_a.interval.upper == pytest.approx(claim_b.interval.upper)

    # and the two worlds really do have different answers
    truth_b = float(np.sum((1.0 - labels_b) * sealed_a.costs))
    assert abs(truth_b - truth_a.block_cost) > 1.0


def test_no_probe_gives_uninformative_bound():
    mask, labels, amounts = make_case(n=2000, seed=6)
    cm = CostModel()
    sealed, truth = seal(mask, labels, amounts, cm, epsilon=0.0, seed=PROBE_SEED + 6)
    claim = state_claim(sealed, min_contributing=50)
    assert claim.interval.basis == "manski_no_probe"
    assert not claim.interval.reliable
    assert claim.interval.lower == 0.0
    assert score(claim, truth)["held"]


def test_probe_narrows_against_no_probe():
    mask, labels, amounts = make_case(n=6000, seed=7)
    cm = CostModel()
    wide = run_trial(mask, labels, amounts, cm, 0.0, 50, seed=PROBE_SEED + 7)
    tight = run_trial(mask, labels, amounts, cm, 0.30, 50, seed=PROBE_SEED + 7)
    assert tight["claim_width"] < wide["claim_width"]
    assert tight["narrowing_factor"] > 1.0


def test_scalar_and_vector_epsilon_agree():
    mask, labels, amounts = make_case(n=2000, seed=8)
    cm = CostModel()
    a = run_trial(mask, labels, amounts, cm, 0.2, 50, seed=PROBE_SEED + 8)
    b = run_trial(mask, labels, amounts, cm, np.full(2000, 0.2), 50, seed=PROBE_SEED + 8)
    assert a["claim_lower"] == pytest.approx(b["claim_lower"])
    assert a["claim_upper"] == pytest.approx(b["claim_upper"])


def test_seal_rejects_probe_correlated_with_label():
    """Seed collision: labels and probe drawn from the same uniform stream."""
    n = 6000
    rng = np.random.default_rng(7)
    labels = (rng.random(n) < 0.30).astype(np.float64)
    amounts = rng.gamma(1.4, 400.0, size=n)
    with pytest.raises(RevealError, match="not independent of the label"):
        seal(np.ones(n, dtype=bool), labels, amounts, CostModel(), 0.30, seed=7)


def test_seal_rejects_bad_inputs():
    mask, labels, amounts = make_case(n=100)
    cm = CostModel()
    with pytest.raises(RevealError, match="empty blocked set"):
        seal(np.zeros(100, dtype=bool), labels, amounts, cm, 0.1)
    with pytest.raises(RevealError, match="share shape"):
        seal(mask, labels[:50], amounts, cm, 0.1)
    with pytest.raises(RevealError, match=r"\[0, 1\]"):
        seal(mask, labels, amounts, cm, 1.5)
    with pytest.raises(RevealError, match="does not match"):
        seal(mask, labels, amounts, cm, np.full(50, 0.1))


def test_coverage_is_near_nominal_with_adequate_probe():
    """The central claim, measured. Nominal 0.95."""
    mask, labels, amounts = make_case(n=6000, fraud_rate=0.25, seed=10)
    cm = CostModel()
    result = coverage_study(mask, labels, amounts, cm, 0.30, 50, seeds=300)
    assert result["empirical_coverage"] >= 0.92
    assert result["reliable_fraction"] == 1.0


def test_coverage_holds_when_guard_forces_fallback():
    """With too small a probe the guard must fall back, and coverage must stay high."""
    mask, labels, amounts = make_case(n=6000, fraud_rate=0.25, seed=11)
    cm = CostModel()
    result = coverage_study(mask, labels, amounts, cm, 0.002, 400, seeds=200)
    assert result["reliable_fraction"] < 0.5
    assert result["empirical_coverage"] >= 0.95


def test_coverage_study_rejects_zero_seeds():
    mask, labels, amounts = make_case(n=100)
    with pytest.raises(RevealError, match="at least 1"):
        coverage_study(mask, labels, amounts, CostModel(), 0.1, 50, seeds=0)
