"""VERIFY-in-the-loop — real-PostgreSQL proof that a loop cannot complete
without an evidence-backed PASS verdict from the VERIFY phase.

The completion-gate unit test proves ``gate_completion`` in isolation; this test
threads the *runtime* path a loop decider takes: on each iteration the loop
proposes ``LoopIterationDecision.COMPLETE``, the VERIFY phase fuses the current
verifier signals and persists the verdict to real Postgres, and the gate decides
the actual next step. The loop is forced to CONTINUE for as long as the evidence
is insufficient, and completes on exactly the iteration where independent
verifiers first supply an evidenced PASS — never before.

Uses the real ``VerifyPhase``, the real ``PostgresVerdictLedger`` over real
Postgres, and the real ``LoopIterationDecision`` enum from the loop's models.
"""

from __future__ import annotations

import os
import uuid

import pytest
from app.cognitive.loop.models import LoopIterationDecision
from app.cognitive.loop.verify_phase import VerifyPhase, gate_completion
from app.cognitive.verifier_mesh import (
    FusionPolicy,
    PostgresVerdictLedger,
    Verdict,
    VerdictScope,
    VerifierKind,
    VerifierSignal,
)
from app.db.database import SessionLocal, engine
from app.db.verifier_models import VerifierVerdictRow
from app.db.verify_fence_models import VerifyPhaseFenceRow
from sqlalchemy import delete

pytestmark = pytest.mark.skipif(
    engine.dialect.name != "postgresql" or os.environ.get("CI", "").lower() != "true",
    reason="VERIFY-in-the-loop proof requires real PostgreSQL under CI",
)


@pytest.fixture(autouse=True)
def _clean():
    VerifierVerdictRow.__table__.create(engine, checkfirst=True)
    VerifyPhaseFenceRow.__table__.create(engine, checkfirst=True)
    with SessionLocal() as db:
        db.execute(delete(VerifyPhaseFenceRow))
        db.execute(delete(VerifierVerdictRow))
        db.commit()
    yield


def _phase() -> VerifyPhase:
    return VerifyPhase(ledger=PostgresVerdictLedger(session_factory=SessionLocal))


# The evidence available to the loop, iteration by iteration. Early iterations
# have missing/contradictory evidence; only the last supplies an evidenced PASS
# for every required verifier kind.
_POLICY = FusionPolicy(
    required_kinds=(VerifierKind.DETERMINISTIC, VerifierKind.TEST, VerifierKind.SECURITY),
    min_pass_confidence=0.5,
)


def _signals_for_iteration(i: int) -> list[VerifierSignal]:
    if i == 0:
        # No evidence gathered yet.
        return []
    if i == 1:
        # Tests still failing — a required FAIL.
        return [
            VerifierSignal(
                VerifierKind.DETERMINISTIC, Verdict.PASS, required=True, evidence_ref="chk"
            ),
            VerifierSignal(
                VerifierKind.TEST, Verdict.FAIL, required=True, evidence_ref="junit:red"
            ),
            VerifierSignal(VerifierKind.SECURITY, Verdict.PASS, required=True, evidence_ref="scan"),
        ]
    if i == 2:
        # Security missing — insufficient proof (UNCERTAIN).
        return [
            VerifierSignal(
                VerifierKind.DETERMINISTIC, Verdict.PASS, required=True, evidence_ref="chk"
            ),
            VerifierSignal(
                VerifierKind.TEST, Verdict.PASS, required=True, evidence_ref="junit:green"
            ),
        ]
    # i >= 3: all required verifiers pass with evidence.
    return [
        VerifierSignal(VerifierKind.DETERMINISTIC, Verdict.PASS, required=True, evidence_ref="chk"),
        VerifierSignal(VerifierKind.TEST, Verdict.PASS, required=True, evidence_ref="junit:green"),
        VerifierSignal(
            VerifierKind.SECURITY, Verdict.PASS, required=True, evidence_ref="scan:clean"
        ),
    ]


def test_loop_completes_only_when_verify_supplies_evidenced_pass():
    t = "t-" + uuid.uuid4().hex[:6]
    scope = VerdictScope(tenant_id=t, subject_ref="goal:ship", run_id="run-loop-1")
    phase = _phase()

    completed_at = None
    routes = []
    for i in range(4):
        # The loop's decider wants to finish every iteration...
        proposed = LoopIterationDecision.COMPLETE
        decision = phase.verify(
            scope=scope,
            signals=_signals_for_iteration(i),
            action_outcome={"iteration": i},
            policy=_POLICY,
            lease_seq=i,  # monotonic lease so later iterations are never fenced
        )
        gated = gate_completion(proposed, decision)
        routes.append(gated.decision)
        if gated.decision is LoopIterationDecision.COMPLETE:
            completed_at = i
            break

    # The loop is refused completion on iterations 0..2 and completes on 3.
    assert completed_at == 3
    assert routes[:3] == [LoopIterationDecision.CONTINUE] * 3
    assert routes[3] is LoopIterationDecision.COMPLETE

    # And the completion is backed by a durable PASS verdict in Postgres.
    ledger = PostgresVerdictLedger(session_factory=SessionLocal)
    stored = ledger.for_run(tenant_id=t, run_id="run-loop-1")
    passes = [s for s in stored if s.verdict == Verdict.PASS.value]
    assert len(passes) == 1
    assert {"chk", "junit:green", "scan:clean"}.issubset(set(passes[0].evidence_refs))


def test_loop_never_completes_without_any_verify_verdict():
    # A decider that proposes COMPLETE but never runs VERIFY (verdict=None) is
    # always downgraded to CONTINUE — there is no path to completion without proof.
    proposed = LoopIterationDecision.COMPLETE
    for _ in range(5):
        gated = gate_completion(proposed, None)
        assert gated.decision is LoopIterationDecision.CONTINUE
        assert gated.permitted is False
