"""Verifier Mesh fusion — deterministic, capability-preserving unit proofs.

Central invariant: no completion without proof. The mesh defaults to UNCERTAIN
(never a silent PASS), a required FAIL dominates, contradictions are recorded and
never resolved in favour of success, and no signal is silently dropped.
"""

from __future__ import annotations

import pytest
from app.cognitive.verifier_mesh import (
    FusionPolicy,
    Verdict,
    VerifierKind,
    VerifierSignal,
    fuse,
)


def _sig(kind, verdict, *, confidence=1.0, required=False, evidence="ev-1"):
    return VerifierSignal(
        kind=kind, verdict=verdict, confidence=confidence, required=required, evidence_ref=evidence
    )


def test_no_signals_is_uncertain_never_pass():
    fused = fuse([])
    assert fused.verdict is Verdict.UNCERTAIN
    assert fused.is_complete is False
    assert fused.signal_count == 0


def test_all_pass_with_evidence_is_pass():
    fused = fuse(
        [
            _sig(VerifierKind.DETERMINISTIC, Verdict.PASS, required=True),
            _sig(VerifierKind.TEST, Verdict.PASS),
        ]
    )
    assert fused.verdict is Verdict.PASS
    assert fused.is_complete is True
    assert fused.signal_count == 2


def test_required_fail_dominates():
    fused = fuse(
        [
            _sig(VerifierKind.SECURITY, Verdict.FAIL, required=True),
            _sig(VerifierKind.TEST, Verdict.PASS),
            _sig(VerifierKind.SCHEMA, Verdict.PASS),
        ]
    )
    assert fused.verdict is Verdict.FAIL
    assert fused.conflicts  # PASS/FAIL disagreement recorded


def test_pass_plus_nonrequired_fail_is_uncertain_with_conflict():
    fused = fuse(
        [
            _sig(VerifierKind.TEST, Verdict.PASS, required=True),
            _sig(VerifierKind.SEMANTIC, Verdict.FAIL),
        ]
    )
    assert fused.verdict is Verdict.UNCERTAIN  # contradiction not resolved to PASS
    assert len(fused.conflicts) == 2


def test_missing_required_kind_is_uncertain():
    policy = FusionPolicy(required_kinds=(VerifierKind.SECURITY,))
    fused = fuse([_sig(VerifierKind.TEST, Verdict.PASS)], policy)
    assert fused.verdict is Verdict.UNCERTAIN
    assert "missing" in fused.reason


def test_pass_without_evidence_cannot_pass():
    fused = fuse([_sig(VerifierKind.TEST, Verdict.PASS, evidence=None, required=True)])
    assert fused.verdict is Verdict.UNCERTAIN  # proof required for PASS


def test_pass_without_evidence_allowed_when_policy_relaxed():
    policy = FusionPolicy(require_evidence_for_pass=False)
    fused = fuse([_sig(VerifierKind.TEST, Verdict.PASS, evidence=None)], policy)
    assert fused.verdict is Verdict.PASS


def test_all_uncertain_is_uncertain():
    fused = fuse(
        [
            _sig(VerifierKind.SEMANTIC, Verdict.UNCERTAIN),
            _sig(VerifierKind.EXTERNAL, Verdict.UNCERTAIN),
        ]
    )
    assert fused.verdict is Verdict.UNCERTAIN


def test_nonrequired_uncertain_does_not_block_evidenced_pass():
    fused = fuse(
        [
            _sig(VerifierKind.DETERMINISTIC, Verdict.PASS, required=True),
            _sig(VerifierKind.CROSS_MODEL, Verdict.UNCERTAIN),
        ]
    )
    assert fused.verdict is Verdict.PASS


def test_confidence_below_minimum_cannot_pass():
    policy = FusionPolicy(min_pass_confidence=0.9)
    fused = fuse([_sig(VerifierKind.TEST, Verdict.PASS, confidence=0.5)], policy)
    assert fused.verdict is Verdict.UNCERTAIN


def test_pass_confidence_is_weakest_link():
    fused = fuse(
        [
            _sig(VerifierKind.TEST, Verdict.PASS, confidence=0.9, required=True),
            _sig(VerifierKind.SCHEMA, Verdict.PASS, confidence=0.6),
        ]
    )
    assert fused.verdict is Verdict.PASS
    assert fused.confidence == pytest.approx(0.6)  # not inflated by the 0.9 signal


def test_no_silent_reduction_all_signals_accounted():
    signals = []
    for i in range(20):
        v = Verdict.PASS if i % 2 == 0 else Verdict.FAIL
        signals.append(_sig(VerifierKind.SEMANTIC, v, evidence=f"ev-{i}"))
    fused = fuse(signals)
    assert fused.signal_count == 20  # every signal counted, no top-K truncation
    assert len(fused.conflicts) == 20  # every PASS/FAIL disagreement recorded
    assert len(fused.contributing) == 20


def test_confidence_out_of_range_rejected():
    with pytest.raises(ValueError):
        VerifierSignal(kind=VerifierKind.TEST, verdict=Verdict.PASS, confidence=1.5)


def test_fusion_is_deterministic():
    signals = [
        _sig(VerifierKind.DETERMINISTIC, Verdict.PASS, required=True),
        _sig(VerifierKind.TEST, Verdict.PASS),
    ]
    a = fuse(signals)
    b = fuse(signals)
    assert (a.verdict, a.confidence, a.reason) == (b.verdict, b.confidence, b.reason)


def test_required_uncertain_verifier_blocks_pass():
    # Regression (Greptile P1): a required verifier that could not confirm
    # (UNCERTAIN) must not be overridden by another evidenced PASS — a required
    # verifier's own proof is a precondition for completion.
    fused = fuse(
        [
            _sig(VerifierKind.SECURITY, Verdict.UNCERTAIN, required=True),
            _sig(VerifierKind.TEST, Verdict.PASS),
        ]
    )
    assert fused.verdict is Verdict.UNCERTAIN
    assert fused.is_complete is False


def test_required_pass_without_evidence_blocks_pass():
    # A required verifier whose PASS carries no evidence does not itself qualify,
    # so it cannot be carried to PASS by another evidenced verifier.
    fused = fuse(
        [
            _sig(VerifierKind.SECURITY, Verdict.PASS, required=True, evidence=None),
            _sig(VerifierKind.TEST, Verdict.PASS),
        ]
    )
    assert fused.verdict is Verdict.UNCERTAIN
    assert fused.is_complete is False


def test_required_low_confidence_pass_blocks_pass():
    # A required verifier below the policy's minimum PASS confidence does not
    # qualify and therefore blocks completion.
    policy = FusionPolicy(min_pass_confidence=0.8)
    fused = fuse(
        [
            _sig(VerifierKind.SECURITY, Verdict.PASS, required=True, confidence=0.5),
            _sig(VerifierKind.TEST, Verdict.PASS, confidence=0.9),
        ],
        policy,
    )
    assert fused.verdict is Verdict.UNCERTAIN


def test_required_verifier_passing_with_evidence_still_passes():
    # Control: when the required verifier itself passes with evidence, PASS holds
    # (the fix does not regress the proven-completion path).
    fused = fuse(
        [
            _sig(VerifierKind.SECURITY, Verdict.PASS, required=True),
            _sig(VerifierKind.TEST, Verdict.PASS),
        ]
    )
    assert fused.verdict is Verdict.PASS
    assert fused.is_complete is True
