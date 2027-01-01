"""Prove WP-G-01 evidence and Gate contracts fail closed under tampering.

These tests exercise semantic truth, not only Pydantic field parsing.  A green
run therefore cannot be produced by omitting an obligation, forging a Gate, or
changing an artifact after its digest was computed.
"""

from __future__ import annotations

import copy

import pytest
from app.contracts.evidence import (
    EvidenceBundle,
    EvidenceKind,
    EvidenceRef,
    GateVerdict,
    ObligationResult,
    VerdictStatus,
    sha256_json,
)
from pydantic import ValidationError

BASELINE = "a79d3970202d683aa15380b867756b92c27a6d8c"


def _evidence(evidence_id: str = "EVIDENCE:G01:STATIC") -> EvidenceRef:
    """Build one stable, baseline-bound evidence reference."""

    return EvidenceRef(
        evidence_id=evidence_id,
        kind=EvidenceKind.STATIC_AUDIT,
        subject="WP-G-01 governed contract test",
        sha256=sha256_json({"proof": evidence_id}),
        source_uri="repo://services/gateway/tests/contracts",
        producer="pytest/wp-g01",
        baseline_sha=BASELINE,
    )


def _pass_result(obligation_id: str = "G01-SCHEMA") -> ObligationResult:
    """Build a valid result for Gate derivation tests."""

    return ObligationResult(
        obligation_id=obligation_id,
        test_name="test_evidence_schema_is_fail_closed",
        status=VerdictStatus.PASS,
        evidence=(_evidence(),),
        detail="schema rejects missing, forged, and inconsistent evidence",
    )


def _bundle() -> EvidenceBundle:
    """Build a minimal internally derived bundle."""

    result = _pass_result()
    gate = GateVerdict.evaluate(
        gate_id="FG-09",
        required_obligation_ids=(result.obligation_id,),
        results=(result,),
    )
    return EvidenceBundle(
        bundle_id="P1-S5:WP-G-01:TEST",
        baseline_sha=BASELINE,
        generated_by="pytest/wp-g01",
        obligations=(result,),
        gates=(gate,),
    )


def test_pass_requires_content_addressed_evidence() -> None:
    """A result cannot claim PASS without a concrete evidence reference."""

    with pytest.raises(ValidationError, match="PASS requires"):
        ObligationResult(
            obligation_id="G01-SCHEMA",
            test_name="test_missing_evidence",
            status=VerdictStatus.PASS,
            detail="this must not validate",
        )


def test_blocked_and_not_evaluated_require_explicit_reasons() -> None:
    """Non-pass states remain explainable instead of silently disappearing."""

    for status in (VerdictStatus.BLOCKED, VerdictStatus.NOT_EVALUATED):
        with pytest.raises(ValidationError):
            ObligationResult(
                obligation_id="G01-SCHEMA",
                test_name="test_missing_reason",
                status=status,
                detail="this must not validate",
            )


def test_gate_fails_closed_for_missing_and_blocked_obligations() -> None:
    """Missing or unfinished requirements produce BLOCKED, never PASS."""

    result = ObligationResult(
        obligation_id="G01-SCHEMA",
        test_name="test_blocked_obligation",
        status=VerdictStatus.BLOCKED,
        blockers=("schema proof unavailable",),
        detail="the proof is deliberately absent",
    )
    gate = GateVerdict.evaluate(
        gate_id="FG-09",
        required_obligation_ids=("G01-MISSING", "G01-SCHEMA"),
        results=(result,),
    )
    assert gate.status is VerdictStatus.BLOCKED
    assert gate.blockers == ("missing:G01-MISSING", "unclosed:G01-SCHEMA")


def test_bundle_rejects_a_forged_green_gate() -> None:
    """A manually constructed Gate must equal the evidence-derived verdict."""

    blocked = ObligationResult(
        obligation_id="G01-SCHEMA",
        test_name="test_forged_green",
        status=VerdictStatus.BLOCKED,
        blockers=("known failure",),
        detail="known failure remains open",
    )
    forged = GateVerdict(
        gate_id="FG-09",
        status=VerdictStatus.PASS,
        required_obligation_ids=("G01-SCHEMA",),
        observed_obligation_ids=("G01-SCHEMA",),
        evidence_sha256="0" * 64,
    )
    with pytest.raises(ValidationError, match="not derivable"):
        EvidenceBundle(
            bundle_id="P1-S5:WP-G-01:FORGED",
            baseline_sha=BASELINE,
            generated_by="pytest/wp-g01",
            obligations=(blocked,),
            gates=(forged,),
        )


def test_artifact_roundtrip_is_deterministic_and_tamper_evident() -> None:
    """The exact artifact round-trips and any semantic edit breaks its digest."""

    bundle = _bundle()
    artifact = bundle.to_artifact()
    assert EvidenceBundle.verify_artifact(artifact) == bundle
    assert EvidenceBundle.verify_artifact(copy.deepcopy(artifact)).evidence_sha256 == (
        bundle.evidence_sha256
    )

    tampered = copy.deepcopy(artifact)
    tampered["generated_by"] = "untrusted-rewriter"
    with pytest.raises(ValueError, match="digest mismatch"):
        EvidenceBundle.verify_artifact(tampered)


def test_bundle_rejects_cross_baseline_evidence() -> None:
    """Evidence collected on another source tree cannot close this baseline."""

    foreign = _evidence().model_copy(update={"baseline_sha": "1" * 40})
    result = _pass_result().model_copy(update={"evidence": (foreign,)})
    gate = GateVerdict.evaluate(
        gate_id="FG-09",
        required_obligation_ids=(result.obligation_id,),
        results=(result,),
    )
    with pytest.raises(ValidationError, match="baseline must match"):
        EvidenceBundle(
            bundle_id="P1-S5:WP-G-01:CROSS-BASELINE",
            baseline_sha=BASELINE,
            generated_by="pytest/wp-g01",
            obligations=(result,),
            gates=(gate,),
        )
