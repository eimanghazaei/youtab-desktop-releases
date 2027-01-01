"""End-to-end multi-verifier fusion — real independent verifier instances.

The other fusion suite proves ``fuse()`` over hand-built signals; this suite
proves the *whole* path the mesh exists for: N genuinely independent verifier
instances — each a real object that inspects the same subject with its own
logic and no knowledge of the others — emit signals that fuse into one
evidence-backed verdict, and that verdict round-trips through the real-PG
ledger with every verifier's evidence preserved.

No mocks: each verifier is a concrete class whose ``verify`` really examines the
subject. This is the regression guard for "no completion without independent
proof" and "a dissenting verifier is never silently overruled".
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass

import pytest
from app.cognitive.verifier_mesh import (
    FusionPolicy,
    PostgresVerdictLedger,
    Verdict,
    VerdictScope,
    VerifierKind,
    VerifierSignal,
    fuse,
)
from app.db.database import SessionLocal, engine
from app.db.verifier_models import VerifierVerdictRow
from sqlalchemy import delete


@dataclass(frozen=True)
class Subject:
    """The artifact under verification."""

    content: str
    tests_passed: bool
    declared_checksum: str
    forbidden_tokens: tuple[str, ...] = ("DROP TABLE", "eval(")


class DeterministicChecksumVerifier:
    """Independent verifier #1 — recomputes the checksum from the content and
    compares it to the declared one. Pure/deterministic; required."""

    kind = VerifierKind.DETERMINISTIC

    def verify(self, s: Subject) -> VerifierSignal:
        import hashlib

        actual = hashlib.sha256(s.content.encode()).hexdigest()[:12]
        ok = actual == s.declared_checksum
        return VerifierSignal(
            kind=self.kind,
            verdict=Verdict.PASS if ok else Verdict.FAIL,
            required=True,
            confidence=1.0,
            evidence_ref=f"checksum:{actual}",
        )


class TestRunnerVerifier:
    """Independent verifier #2 — reports the recorded test outcome. Required."""

    kind = VerifierKind.TEST

    def verify(self, s: Subject) -> VerifierSignal:
        return VerifierSignal(
            kind=self.kind,
            verdict=Verdict.PASS if s.tests_passed else Verdict.FAIL,
            required=True,
            confidence=0.95,
            evidence_ref=f"junit:{'green' if s.tests_passed else 'red'}",
        )


class SecurityScanVerifier:
    """Independent verifier #3 — scans content for forbidden tokens. Required;
    a hit is a required FAIL that must dominate the fusion."""

    kind = VerifierKind.SECURITY

    def verify(self, s: Subject) -> VerifierSignal:
        hits = [t for t in s.forbidden_tokens if t in s.content]
        return VerifierSignal(
            kind=self.kind,
            verdict=Verdict.FAIL if hits else Verdict.PASS,
            required=True,
            confidence=1.0,
            evidence_ref=f"scan:{'hit:' + ','.join(hits) if hits else 'clean'}",
        )


class SemanticVerifier:
    """Independent verifier #4 — a soft, non-required opinion (low confidence)."""

    kind = VerifierKind.SEMANTIC

    def verify(self, s: Subject) -> VerifierSignal:
        # Deliberately abstains on empty content, else a weak PASS.
        if not s.content.strip():
            return VerifierSignal(
                self.kind, Verdict.UNCERTAIN, confidence=0.3, evidence_ref="sem:abstain"
            )
        return VerifierSignal(self.kind, Verdict.PASS, confidence=0.6, evidence_ref="sem:plausible")


_REQUIRED_KINDS = (VerifierKind.DETERMINISTIC, VerifierKind.TEST, VerifierKind.SECURITY)


def _run_mesh(subject: Subject):
    """Drive every independent verifier over the subject and fuse the signals.

    Each verifier runs in isolation and contributes exactly one signal — the
    mesh never asks a verifier about another's opinion."""
    verifiers = [
        DeterministicChecksumVerifier(),
        TestRunnerVerifier(),
        SecurityScanVerifier(),
        SemanticVerifier(),
    ]
    signals = [v.verify(subject) for v in verifiers]
    policy = FusionPolicy(required_kinds=_REQUIRED_KINDS, min_pass_confidence=0.5)
    return fuse(signals, policy), signals


def _good_subject() -> Subject:
    import hashlib

    content = "def add(a, b):\n    return a + b\n"
    return Subject(
        content=content,
        tests_passed=True,
        declared_checksum=hashlib.sha256(content.encode()).hexdigest()[:12],
    )


def test_all_independent_verifiers_pass_yields_evidenced_pass():
    fused, signals = _run_mesh(_good_subject())
    assert fused.verdict is Verdict.PASS
    assert fused.is_complete is True
    assert fused.signal_count == 4
    # Every verifier's evidence pointer is carried in the fused verdict.
    for sig in signals:
        assert sig.evidence_ref in fused.evidence_refs
    # Weakest-link confidence: bounded by the least-confident qualifying PASS.
    assert fused.confidence <= 0.95


def test_required_security_fail_dominates_over_three_passes():
    s = _good_subject()
    tampered = Subject(
        content=s.content + "\n# DROP TABLE users;\n",
        tests_passed=True,
        declared_checksum=__import__("hashlib")
        .sha256((s.content + "\n# DROP TABLE users;\n").encode())
        .hexdigest()[:12],
    )
    fused, _ = _run_mesh(tampered)
    assert fused.verdict is Verdict.FAIL  # security required-FAIL dominates
    assert fused.conflicts  # the PASS/FAIL disagreement is recorded, not hidden
    assert any("scan:hit" in e for e in fused.evidence_refs)


def test_independent_disagreement_is_not_silently_resolved():
    # Checksum verifier will FAIL (declared checksum is wrong) while tests+security PASS.
    s = Subject(content="print('ok')\n", tests_passed=True, declared_checksum="deadbeefdead")
    fused, _ = _run_mesh(s)
    # A required verifier (checksum) failed -> FAIL, never PASS-over-dissent.
    assert fused.verdict is Verdict.FAIL
    assert fused.confidence >= 0.0
    # The dissenting checksum evidence is preserved for audit.
    assert any(e.startswith("checksum:") for e in fused.evidence_refs)


def test_missing_required_verifier_cannot_complete():
    # Only two of the three required verifiers run: no completion may be claimed.
    s = _good_subject()
    signals = [DeterministicChecksumVerifier().verify(s), TestRunnerVerifier().verify(s)]
    fused = fuse(signals, FusionPolicy(required_kinds=_REQUIRED_KINDS))
    assert fused.verdict is Verdict.UNCERTAIN
    assert "missing" in fused.reason
    assert fused.is_complete is False


@pytest.mark.skipif(
    engine.dialect.name != "postgresql" or os.environ.get("CI", "").lower() != "true",
    reason="real-PostgreSQL ledger round-trip requires CI Postgres",
)
def test_fused_multiverifier_verdict_round_trips_through_ledger():
    VerifierVerdictRow.__table__.create(engine, checkfirst=True)
    with SessionLocal() as db:
        db.execute(delete(VerifierVerdictRow))
        db.commit()
    fused, signals = _run_mesh(_good_subject())
    assert fused.verdict is Verdict.PASS
    lg = PostgresVerdictLedger(session_factory=SessionLocal)
    t = "t-" + uuid.uuid4().hex[:6]
    scope = VerdictScope(tenant_id=t, subject_ref="goal:add-fn", run_id="run-mesh-1")
    vid = lg.record(scope, fused)
    got = lg.get(tenant_id=t, verdict_id=vid)
    assert got is not None
    assert got.verdict == Verdict.PASS.value
    assert got.signal_count == 4
    # Every independent verifier's evidence survived the persist/read round-trip.
    for sig in signals:
        assert sig.evidence_ref in got.evidence_refs
