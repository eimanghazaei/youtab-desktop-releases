"""VERIFY phase — real-PostgreSQL proofs for the evidence-gated completion gate.

Proves the loop-facing behaviour required of VERIFY: PASS permits completion,
FAIL/UNCERTAIN/empty/missing-required/contradiction block it, verdict is
persisted before the decision, crash recovery resumes from the durable verdict,
retries are idempotent, stale workers are fenced, tenant reads are isolated, and
the action outcome is never erased.
"""

from __future__ import annotations

import os
import uuid

import pytest
from app.cognitive.loop.verify_phase import VerifyFenced, VerifyPhase, VerifyRoute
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
    reason="VERIFY phase proofs require real PostgreSQL under CI",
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


def _scope(t, run="run-1", subject="goal:ship"):
    return VerdictScope(tenant_id=t, subject_ref=subject, run_id=run)


def _sig(kind, verdict, *, required=False, evidence="e"):
    return VerifierSignal(kind=kind, verdict=verdict, required=required, evidence_ref=evidence)


def test_pass_permits_completion():
    t = "t-" + uuid.uuid4().hex[:6]
    d = _phase().verify(
        scope=_scope(t),
        signals=[_sig(VerifierKind.DETERMINISTIC, Verdict.PASS, required=True)],
        action_outcome={"result": "ok"},
    )
    assert d.verdict is Verdict.PASS and d.may_complete is True and d.route is VerifyRoute.COMPLETE


def test_fail_blocks_completion_and_routes_to_correction():
    t = "t-" + uuid.uuid4().hex[:6]
    d = _phase().verify(
        scope=_scope(t),
        signals=[_sig(VerifierKind.SECURITY, Verdict.FAIL, required=True)],
        action_outcome={"result": "attempted"},
    )
    assert d.blocks_completion and d.route is VerifyRoute.CORRECT


def test_uncertain_blocks_completion_and_continues():
    t = "t-" + uuid.uuid4().hex[:6]
    d = _phase().verify(scope=_scope(t), signals=[], action_outcome={})
    assert (
        d.verdict is Verdict.UNCERTAIN and d.blocks_completion and d.route is VerifyRoute.CONTINUE
    )


def test_missing_required_and_contradiction_block_completion():
    t = "t-" + uuid.uuid4().hex[:6]
    ph = _phase()
    missing = ph.verify(
        scope=_scope(t, subject="s-missing"),
        signals=[_sig(VerifierKind.TEST, Verdict.PASS)],
        action_outcome={},
        policy=FusionPolicy(required_kinds=(VerifierKind.SECURITY,)),
    )
    assert missing.blocks_completion
    contra = ph.verify(
        scope=_scope(t, subject="s-contra"),
        signals=[
            _sig(VerifierKind.TEST, Verdict.PASS, required=True),
            _sig(VerifierKind.SEMANTIC, Verdict.FAIL),
        ],
        action_outcome={},
    )
    assert contra.blocks_completion and contra.conflicts


def test_verdict_persisted_before_decision():
    t = "t-" + uuid.uuid4().hex[:6]
    ph = _phase()
    d = ph.verify(
        scope=_scope(t),
        signals=[_sig(VerifierKind.DETERMINISTIC, Verdict.PASS, required=True)],
        action_outcome={},
    )
    # the verdict the decision refers to is already durable
    lg = PostgresVerdictLedger(session_factory=SessionLocal)
    assert lg.get(tenant_id=t, verdict_id=d.verdict_id) is not None


def test_crash_recovery_resume_from_durable_verdict():
    t = "t-" + uuid.uuid4().hex[:6]
    ph = _phase()
    d = ph.verify(
        scope=_scope(t),
        signals=[_sig(VerifierKind.SECURITY, Verdict.FAIL, required=True)],
        action_outcome={"result": "x"},
    )
    # simulate a crash after persistence, before the loop transition: a fresh
    # phase resumes the same decision from the durable verdict.
    resumed = _phase().resume(scope=_scope(t), action_outcome={"result": "x"})
    assert resumed is not None
    assert resumed.verdict is d.verdict and resumed.verdict_id == d.verdict_id
    assert resumed.blocks_completion


def test_resume_returns_none_when_no_verdict_persisted():
    t = "t-" + uuid.uuid4().hex[:6]
    # action ran but verdict never committed (crash before persistence)
    assert _phase().resume(scope=_scope(t)) is None


def test_retry_idempotent():
    t = "t-" + uuid.uuid4().hex[:6]
    ph = _phase()
    sig = [_sig(VerifierKind.DETERMINISTIC, Verdict.PASS, required=True)]
    d1 = ph.verify(scope=_scope(t), signals=sig, action_outcome={}, lease_seq=0)
    d2 = ph.verify(scope=_scope(t), signals=sig, action_outcome={}, lease_seq=0)
    assert d1.verdict_id == d2.verdict_id
    assert PostgresVerdictLedger(session_factory=SessionLocal).count(tenant_id=t) == 1


def test_stale_worker_is_fenced():
    t = "t-" + uuid.uuid4().hex[:6]
    ph = _phase()
    ph.verify(
        scope=_scope(t),
        signals=[_sig(VerifierKind.DETERMINISTIC, Verdict.PASS, required=True)],
        action_outcome={},
        lease_seq=5,
    )
    # a worker with an older lease cannot record a verdict / complete
    with pytest.raises(VerifyFenced):
        ph.verify(
            scope=_scope(t),
            signals=[_sig(VerifierKind.DETERMINISTIC, Verdict.PASS, required=True)],
            action_outcome={},
            lease_seq=3,
        )
    # a newer lease proceeds
    d = ph.verify(
        scope=_scope(t),
        signals=[_sig(VerifierKind.DETERMINISTIC, Verdict.PASS, required=True, evidence="e2")],
        action_outcome={},
        lease_seq=7,
    )
    assert d.lease_seq == 7


def test_tenant_isolation_on_resume():
    ta, tb = "t-" + uuid.uuid4().hex[:6], "t-" + uuid.uuid4().hex[:6]
    _phase().verify(
        scope=_scope(ta),
        signals=[_sig(VerifierKind.DETERMINISTIC, Verdict.PASS, required=True)],
        action_outcome={},
    )
    # tenant B resuming the same run/subject sees nothing (scope-before-load)
    assert (
        _phase().resume(scope=VerdictScope(tenant_id=tb, subject_ref="goal:ship", run_id="run-1"))
        is None
    )


def test_action_outcome_preserved_on_fail():
    t = "t-" + uuid.uuid4().hex[:6]
    outcome = {"result": "wrote-file", "path": "/tmp/x", "provenance": "act-step"}
    d = _phase().verify(
        scope=_scope(t),
        signals=[_sig(VerifierKind.SECURITY, Verdict.FAIL, required=True)],
        action_outcome=outcome,
    )
    assert d.action_outcome == outcome  # verification never erases the result
    assert d.blocks_completion
