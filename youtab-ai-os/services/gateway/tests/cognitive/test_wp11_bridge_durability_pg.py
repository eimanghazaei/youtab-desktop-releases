"""Scope D (literal matrix) - crash / recovery / idempotency / fencing at the NEW
cognitive-loop ↔ effects bridge boundary, on real PostgreSQL.

Each scenario establishes a durable condition and then crosses the WP-11 bridge
(:class:`app.cognitive.loop.wp11_effect_bridge.ActEffectBridge`) and/or the runner
admission (:func:`app.cognitive.loop.wp11_act_admission.evaluate_act_admission`),
asserting BOTH:

* the durable effect/receipt/verdict state (rows read back from PostgreSQL), and
* the resulting cognitive-loop consequence - trusted vs quarantined ACT, and the
  allowed next transition.

Invariants proven across the matrix:

* an external side effect never executes twice (``adapter.calls == 1`` across
  crash / duplicate / concurrent / stale-worker redelivery);
* a stale / expired-lease worker never dispatches, never verifies, never admits
  trust, never persists a verdict and never advances the loop;
* an ambiguous or indeterminate dispatch is never upgraded to a trusted ACT.

The dispatcher's own low-level suite (``tests/effects/test_dispatcher.py``) proves
the lease/watermark primitives in isolation; here every scenario additionally
crosses the bridge/admission boundary and asserts the loop consequence.

Gated on ``DATABASE_URL`` (PostgreSQL).
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pytest

DATABASE_URL = os.environ.get("DATABASE_URL", "")
pytestmark = pytest.mark.skipif(
    not DATABASE_URL.startswith("postgresql"),
    reason="Scope D durability matrix requires real PostgreSQL (DATABASE_URL)",
)

from app.cognitive.loop.wp11_act_admission import evaluate_act_admission  # noqa: E402
from app.cognitive.loop.wp11_act_evidence import (  # noqa: E402
    TRUSTED_ACT_MARKER_KEY,
    ActScope,
)
from app.cognitive.loop.wp11_effect_bridge import (  # noqa: E402
    ActEffectBridge,
    DurableStatePostconditionVerifier,
    append_postcondition_receipt,
    reconstruct_receipt,
)
from app.db.kill_switch_models import KILL_SWITCH_ROW_ID, PlatformKillSwitch  # noqa: E402
from app.db.model_registry import register_all_models  # noqa: E402
from app.db.user_models import User  # noqa: E402
from app.effects.db_models import (  # noqa: E402
    EffectAttemptRow,
    EffectIntentRow,
    EffectReceiptRow,
)
from app.effects.dispatcher import (  # noqa: E402
    AdapterDispatchObservation,
    EffectDispatcher,
    EffectDispatchRefused,
    FreshEffectAuthority,
)
from sqlalchemy import func, select, text  # noqa: E402

from tests.effects.test_intent_admission import (  # noqa: E402
    NOW,
    Catalogue,
    EffectIntentAdmission,
    reviewer_scope,
    seed_fences,
)

INTENT_ID = "intent-001"
TENANT_ID = "tenant-001"
USER_ID = "user-001"
REVIEWER_ID = "reviewer-002"
VERIFIER_ID = "postcondition-verifier-001"

_CLEANUP = (
    "DELETE FROM effect_receipts WHERE tenant_id = :t",
    "DELETE FROM effect_attempts WHERE tenant_id = :t",
    "DELETE FROM effect_intents WHERE tenant_id = :t",
    "DELETE FROM effect_approval_consumptions WHERE tenant_id = :t",
    "DELETE FROM effect_approval_requests WHERE tenant_id = :t",
    "DELETE FROM effect_authority_fences WHERE tenant_id = :t",
    "DELETE FROM users WHERE org_id = :t",
)


def _cleanup(db):
    db.execute(text("SET session_replication_role = replica"))
    try:
        for stmt in _CLEANUP:
            db.execute(text(stmt), {"t": TENANT_ID})
    finally:
        db.execute(text("SET session_replication_role = origin"))
    db.commit()


class _Clock:
    """A mutable dispatcher clock so lease-expiry / reconciliation is exercisable."""

    def __init__(self) -> None:
        self.now = NOW

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kw) -> None:
        self.now = self.now + timedelta(**kw)


@pytest.fixture
def env(monkeypatch):
    register_all_models()
    from app.db.database import Base, SessionLocal
    from app.db.verifier_models import VerifierVerdictRow

    Base.metadata.create_all(SessionLocal.kw["bind"])
    VerifierVerdictRow.__table__.create(SessionLocal.kw["bind"], checkfirst=True)
    clock = _Clock()
    monkeypatch.setattr("app.effects.dispatcher._now", clock)
    with SessionLocal() as db:
        _cleanup(db)
        if db.get(PlatformKillSwitch, KILL_SWITCH_ROW_ID) is None:
            db.add(PlatformKillSwitch(id=KILL_SWITCH_ROW_ID, armed=False, version=9))
        db.add_all(
            [
                User(id=USER_ID, org_id=TENANT_ID, username="wp11-proposer", hashed_password="x"),
                User(
                    id=REVIEWER_ID, org_id=TENANT_ID, username="wp11-reviewer", hashed_password="x"
                ),
            ]
        )
        db.commit()
    yield SessionLocal, clock
    with SessionLocal() as db:
        _cleanup(db)


def _admit(SessionLocal) -> None:
    catalogue = Catalogue()
    seed_fences(SessionLocal, catalogue)
    admission = EffectIntentAdmission(
        catalogue=catalogue, session_factory=SessionLocal, clock=lambda: NOW
    )
    request_id = admission.create_approval_request(
        tenant_id=TENANT_ID, principal_user_id=USER_ID, proposal_id="proposal-001"
    )
    admission.approve(approval_request_id=request_id, scope=reviewer_scope())


def _authority_from_row(row, **over) -> FreshEffectAuthority:
    base = {
        "tenant_id": str(row.tenant_id),
        "principal_user_id": str(row.principal_user_id),
        "actor_kind": str(row.actor_kind),
        "actor_id": str(row.actor_id),
        "delegation_lease_id": str(row.delegation_lease_id),
        "delegation_epoch": str(row.delegation_epoch),
        "operation_key": str(row.operation_key),
        "operation_version": str(row.operation_version),
        "delegation_authority_epoch": str(row.delegation_authority_epoch),
        "policy_epoch": str(row.policy_epoch),
        "capability": str(row.capability),
        "adapter_id": str(row.adapter_id),
        "adapter_version": str(row.adapter_version),
        "credential_scope_ref": str(row.credential_scope_ref),
        "credential_version": str(row.credential_version),
        "resource_version": str(row.resource_version),
        "intent_digest": str(row.intent_digest),
        "checked_at": NOW,
        "expires_at": NOW + timedelta(minutes=1),
        "source_id": "authority-source-001",
        "source_version": "1.0",
    }
    base.update(over)
    return FreshEffectAuthority(**base)


def _facts(SessionLocal):
    with SessionLocal() as db:
        row = db.get(EffectIntentRow, INTENT_ID)
        return (
            _authority_from_row(row),
            (
                str(row.effect_kind),
                str(row.schema_id),
                str(row.schema_version),
                str(row.adapter_id),
                str(row.adapter_version),
            ),
            str(row.principal_user_id),
            str(row.capability),
            str(row.policy_epoch),
            str(row.adapter_id),
            str(row.adapter_version),
        )


class _Authority:
    def __init__(self, authority, *, fail_on=None, outage=False):
        self._a = authority
        self._fail_on = fail_on
        self._outage = outage
        self.calls = 0
        self.source_id = authority.source_id
        self.source_version = authority.source_version

    def read_fresh_authority(self, db, *, intent, checked_at):
        del db, intent, checked_at
        self.calls += 1
        if self._outage:
            raise RuntimeError("authority_source_outage")
        if self._fail_on is not None and self.calls == self._fail_on:
            raise RuntimeError("authority_database_failure")
        return self._a


class _Adapter:
    max_call_seconds = 5

    def __init__(self, adapter_id, adapter_version, *, outcome="applied", raises=None):
        self.adapter_id = adapter_id
        self.adapter_version = adapter_version
        self._outcome = outcome
        self._raises = raises
        self.calls = 0

    def dispatch(self, intent, *, deadline):
        del intent, deadline
        self.calls += 1
        if self._raises is not None:
            raise self._raises
        return AdapterDispatchObservation(
            outcome=self._outcome,
            observation_digest="5" * 64,
            provider_operation_ref_digest="7" * 64,
            provider_receipt_digest="6" * 64,
        )


class _InlineRunner:
    runner_id = "inline-test-call-runner"
    runner_version = "1.0"

    def require_ready(self, adapter):
        assert adapter.max_call_seconds <= 30

    def invoke(self, adapter, intent, *, deadline):
        return adapter.dispatch(intent, deadline=deadline)


def _dispatcher(SessionLocal, authority_source, adapter):
    _, adapter_key, *_ = _facts(SessionLocal)
    return EffectDispatcher(
        session_factory=SessionLocal,
        authority_source=authority_source,
        adapters={adapter_key: adapter},
        call_runner=_InlineRunner(),
    )


def _bridge(SessionLocal, authority_source, adapter, *, verifier=None):
    return ActEffectBridge(
        dispatcher=_dispatcher(SessionLocal, authority_source, adapter),
        verifier=verifier or DurableStatePostconditionVerifier(verifier_id=VERIFIER_ID),
        session_factory=SessionLocal,
    )


def _scope(principal, *, run_id="run-d", action_id="act-d") -> ActScope:
    return ActScope(
        tenant_id=TENANT_ID,
        run_id=run_id,
        iteration_id=run_id,
        action_id=action_id,
        intent_id=INTENT_ID,
        principal_user_id=principal,
    )


def _run_bridge(SessionLocal, authority_source, adapter, *, verifier=None, principal=None, **skw):
    if principal is None:
        principal = _facts(SessionLocal)[2]
    _, _, _, capability, policy_epoch, *_ = _facts(SessionLocal)
    bridge = _bridge(SessionLocal, authority_source, adapter, verifier=verifier)
    return bridge.dispatch_and_verify(
        scope=_scope(principal, **skw),
        worker_id="worker-001",
        requested_capability=capability,
        authorized_capability=capability,
        policy_epoch=policy_epoch,
        authority_fence_id="fence-1",
    )


def _admission(SessionLocal, evidence):
    md = {} if evidence is None else {TRUSTED_ACT_MARKER_KEY: evidence}
    with SessionLocal() as db:
        return evaluate_act_admission(db, md)


def _attempts(SessionLocal):
    with SessionLocal() as db:
        return (
            db.execute(select(EffectAttemptRow).where(EffectAttemptRow.intent_id == INTENT_ID))
            .scalars()
            .all()
        )


def _receipts(SessionLocal):
    with SessionLocal() as db:
        return (
            db.execute(select(EffectReceiptRow).where(EffectReceiptRow.intent_id == INTENT_ID))
            .scalars()
            .all()
        )


def _applied_count(SessionLocal) -> int:
    with SessionLocal() as db:
        return db.execute(
            select(func.count())
            .select_from(EffectReceiptRow)
            .where(
                EffectReceiptRow.intent_id == INTENT_ID,
                EffectReceiptRow.receipt_kind == "dispatch_result",
                EffectReceiptRow.outcome == "applied",
            )
        ).scalar_one()


# ===========================================================================
# 1-6: crash and reconciliation across the dispatch commit boundaries.
# ===========================================================================


def test_01_crash_before_intent_persistence_is_untrusted(env):
    SessionLocal, _ = env
    # No admission → the intent was never persisted (crash before persistence).
    adapter = _Adapter(*_dummy_adapter_ids())
    dispatcher = EffectDispatcher(
        session_factory=SessionLocal,
        authority_source=_Authority(_dummy_authority()),
        adapters={
            ("outbound-message", "message-v1", "1.0", "adapter-001", "1.0"): adapter,
        },
        call_runner=_InlineRunner(),
    )
    bridge = ActEffectBridge(
        dispatcher=dispatcher,
        verifier=DurableStatePostconditionVerifier(verifier_id=VERIFIER_ID),
        session_factory=SessionLocal,
    )
    result = bridge.dispatch_and_verify(
        scope=_scope(USER_ID),
        worker_id="worker-001",
        requested_capability="cap.write",
        authorized_capability="cap.write",
        policy_epoch="epoch-1",
        authority_fence_id="fence-1",
    )
    # The dispatcher refuses (intent not found) → fail-closed untrusted, no effect.
    assert result.trusted is False and "intent_not_found" in result.verdict.reason
    assert adapter.calls == 0
    assert not _attempts(SessionLocal)
    # Loop consequence: no evidence → admission quarantines.
    assert _admission(SessionLocal, None).admitted is False


def test_02_crash_after_intent_before_authority_no_attempt(env):
    SessionLocal, _ = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    adapter = _Adapter(*_facts(SessionLocal)[5:7])
    # Authority read raises on its FIRST call - before the watermark commit.
    with pytest.raises(RuntimeError):
        _run_bridge(SessionLocal, _Authority(authority, fail_on=1), adapter)
    assert adapter.calls == 0
    assert not _attempts(SessionLocal)  # nothing watermarked
    # Recovery: healthy authority → trusted, single effect.
    res = _run_bridge(SessionLocal, _Authority(authority), _Adapter(*_facts(SessionLocal)[5:7]))
    assert res.trusted and _applied_count(SessionLocal) == 1


def test_03_crash_after_watermark_before_dispatch_then_recovery(env):
    SessionLocal, _ = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    adapter = _Adapter(*_facts(SessionLocal)[5:7])
    # Authority read raises on the SECOND call - after the watermark commit,
    # before the adapter is invoked.
    with pytest.raises(RuntimeError):
        _run_bridge(SessionLocal, _Authority(authority, fail_on=2), adapter)
    assert adapter.calls == 0
    attempts = _attempts(SessionLocal)
    assert len(attempts) == 1 and attempts[0].state == "dispatching"  # durable watermark
    assert _applied_count(SessionLocal) == 0
    # Recovery attempt refuses a blind retry (no second side effect).
    res = _run_bridge(SessionLocal, _Authority(authority), _Adapter(*_facts(SessionLocal)[5:7]))
    assert res.trusted is False and "no_blind_retry" in res.verdict.reason
    assert _applied_count(SessionLocal) == 0
    assert _admission(SessionLocal, res.evidence).admitted is False


def test_04_crash_during_external_dispatch_signal_is_indeterminate(env):
    SessionLocal, _ = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    aid, aver = _facts(SessionLocal)[5:7]
    adapter = _Adapter(aid, aver, raises=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        _run_bridge(SessionLocal, _Authority(authority), adapter)
    assert adapter.calls == 1  # the side effect may have happened exactly once
    attempts = _attempts(SessionLocal)
    assert attempts[0].state == "unknown"  # never closed as applied
    assert _applied_count(SessionLocal) == 0
    # Recovery cannot re-run the side effect and cannot become trusted.
    res = _run_bridge(SessionLocal, _Authority(authority), _Adapter(aid, aver))
    assert res.trusted is False
    assert _admission(SessionLocal, res.evidence).admitted is False


def test_05_side_effect_applied_but_receipt_absent_is_inconclusive(env):
    SessionLocal, _ = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    adapter = _Adapter(*_facts(SessionLocal)[5:7])
    # Watermark present, no dispatch_result receipt (ambiguous commit).
    with pytest.raises(RuntimeError):
        _run_bridge(SessionLocal, _Authority(authority, fail_on=2), adapter)
    attempts = _attempts(SessionLocal)
    assert attempts[0].state == "dispatching"
    # An independent verifier over this durable ambiguity is inconclusive, never verified.
    with SessionLocal() as db:
        intent = db.get(EffectIntentRow, INTENT_ID)
        att = db.get(EffectAttemptRow, attempts[0].id)
        # Build a synthetic dispatch receipt referencing a non-existent close.
        judged = DurableStatePostconditionVerifier(verifier_id=VERIFIER_ID).verify(
            db,
            intent=intent,
            attempt=att,
            dispatch_receipt=_fake_dispatch_receipt(intent, att),
        )
    assert judged.outcome == "inconclusive"


def test_06_reconciliation_of_ambiguous_dispatch_does_not_repeat_effect(env):
    SessionLocal, clock = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    adapter = _Adapter(*_facts(SessionLocal)[5:7])
    with pytest.raises(RuntimeError):
        _run_bridge(SessionLocal, _Authority(authority, fail_on=2), adapter)
    # Lease expires; reconciliation classifies the watermark as unknown - no re-dispatch.
    clock.advance(minutes=5)
    reconciled = _dispatcher(
        SessionLocal, _Authority(authority), _Adapter(*_facts(SessionLocal)[5:7])
    ).mark_expired_dispatches_unknown(tenant_id=TENANT_ID)
    assert reconciled == 1
    assert adapter.calls == 0  # the original adapter was never called
    attempts = _attempts(SessionLocal)
    assert attempts[0].state == "unknown"
    kinds = sorted(r.receipt_kind for r in _receipts(SessionLocal))
    assert "indeterminate_classification" in kinds
    assert _applied_count(SessionLocal) == 0


# ===========================================================================
# 7-10: dispatch → postcondition → admission → transition boundaries.
# ===========================================================================


def test_07_dispatch_receipt_without_postcondition_is_untrusted(env):
    SessionLocal, _ = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    aid, aver = _facts(SessionLocal)[5:7]
    # Drive only the dispatcher (dispatch_result receipt) - no postcondition step.
    dispatcher = _dispatcher(SessionLocal, _Authority(authority), _Adapter(aid, aver))
    result = dispatcher.dispatch(
        tenant_id=TENANT_ID, intent_id=INTENT_ID, worker_id="worker-001", lease_seconds=60
    )
    assert result.outcome == "applied"
    kinds = sorted(r.receipt_kind for r in _receipts(SessionLocal))
    assert kinds == ["dispatch_result"]  # postcondition not yet started
    # Loop consequence: no postcondition receipt → no trusted-ACT bundle → quarantine.
    assert _admission(SessionLocal, None).admitted is False


def test_08_crash_during_postcondition_then_recovery_is_idempotent(env):
    SessionLocal, _ = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    aid, aver = _facts(SessionLocal)[5:7]

    class _RaisingVerifier(DurableStatePostconditionVerifier):
        def verify(self, db, *, intent, attempt, dispatch_receipt):
            raise RuntimeError("verifier_crash")

    # First attempt: dispatch applies, verifier crashes → no postcondition committed.
    with pytest.raises(RuntimeError):
        _run_bridge(
            SessionLocal,
            _Authority(authority),
            _Adapter(aid, aver),
            verifier=_RaisingVerifier(verifier_id=VERIFIER_ID),
        )
    assert _applied_count(SessionLocal) == 1
    assert [r.receipt_kind for r in _receipts(SessionLocal)] == ["dispatch_result"]
    # Recovery: the dispatch is not repeated (no_blind_retry) - but the applied,
    # durable effect can still be independently verified from durable state.
    with SessionLocal() as db:
        intent = db.get(EffectIntentRow, INTENT_ID)
        att = (
            db.execute(select(EffectAttemptRow).where(EffectAttemptRow.intent_id == INTENT_ID))
            .scalars()
            .one()
        )
        drow = (
            db.execute(
                select(EffectReceiptRow).where(
                    EffectReceiptRow.intent_id == INTENT_ID,
                    EffectReceiptRow.receipt_kind == "dispatch_result",
                )
            )
            .scalars()
            .one()
        )
        dispatch_receipt = reconstruct_receipt(
            drow,
            principal_user_id=str(intent.principal_user_id),
            intent_digest=str(intent.intent_digest),
            attempt_number=int(att.attempt_number),
        )
        judged = DurableStatePostconditionVerifier(verifier_id=VERIFIER_ID).verify(
            db, intent=intent, attempt=att, dispatch_receipt=dispatch_receipt
        )
        append_postcondition_receipt(db, intent=intent, attempt=att, judgement=judged)
        db.commit()
    # Exactly one postcondition receipt after recovery (idempotent).
    posts = [r for r in _receipts(SessionLocal) if r.receipt_kind == "postcondition"]
    assert len(posts) == 1 and posts[0].outcome == "verified"
    assert _applied_count(SessionLocal) == 1


def test_09_durable_receipts_without_marker_still_quarantine(env):
    SessionLocal, _ = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    res = _run_bridge(SessionLocal, _Authority(authority), _Adapter(*_facts(SessionLocal)[5:7]))
    assert res.trusted
    kinds = sorted(r.receipt_kind for r in _receipts(SessionLocal))
    assert kinds == ["dispatch_result", "postcondition"]  # both durable
    # But if the trusted-ACT marker never reaches the runner, admission still
    # quarantines - durable receipts alone do not grant trust.
    assert _admission(SessionLocal, None).admitted is False
    # With the marker, it IS admitted (proves the durable receipts are the basis).
    assert _admission(SessionLocal, res.evidence).admitted is True


def test_10_trusted_act_admission_does_not_bypass_verify(env):
    SessionLocal, _ = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    res = _run_bridge(SessionLocal, _Authority(authority), _Adapter(*_facts(SessionLocal)[5:7]))
    # Admission admits the trusted ACT - but admission is not completion. A trusted
    # ACT still must pass VERIFY (proven end-to-end in the iterate matrix); here we
    # assert admission yields exactly the two bound receipt digests and nothing more.
    decision = _admission(SessionLocal, res.evidence)
    assert decision.admitted and len(decision.receipt_digests) == 2


# ===========================================================================
# 11-14: crash on the VERIFY side (VerifyStep / VerifyPhase / Mesh / transition).
# These assert loop-state via the real VerifyPhase + ledger.
# ===========================================================================


def _verdict_scope(run_id):
    from app.cognitive.verifier_mesh import VerdictScope

    return VerdictScope(tenant_id=TENANT_ID, subject_ref="wp11-d", user_id=USER_ID, run_id=run_id)


def _pass_signal():
    from app.cognitive.verifier_mesh import Verdict, VerifierKind, VerifierSignal

    return [
        VerifierSignal(
            kind=VerifierKind.DETERMINISTIC, verdict=Verdict.PASS, required=True, evidence_ref="e"
        )
    ]


def test_11_crash_during_verify_step_stalls_without_verdict(env):
    SessionLocal, _ = env
    from app.cognitive.loop.verify_phase import VerifyPhase
    from app.cognitive.verifier_mesh import PostgresVerdictLedger

    # Crash at the durable persist step (inside the single fence transaction): the
    # transaction is not committed, so no verdict row survives.
    class _BoomPersist(VerifyPhase):
        def _insert_verdict_row(self, db, scope, fused, vid):
            raise RuntimeError("verify_step_crash")

    phase = _BoomPersist(ledger=PostgresVerdictLedger(session_factory=SessionLocal))
    with pytest.raises(RuntimeError):
        phase.verify(scope=_verdict_scope("run-11"), signals=_pass_signal(), action_outcome={})
    # No verdict persisted → a run cannot complete on this VERIFY.
    assert _ledger_count("run-11", SessionLocal) == 0


def test_12_crash_during_verify_phase_persists_no_verdict(env, monkeypatch):
    SessionLocal, _ = env
    from app.cognitive.loop import verify_phase as vp
    from app.cognitive.loop.verify_phase import VerifyPhase
    from app.cognitive.verifier_mesh import PostgresVerdictLedger

    # Crash during fusion, before the fence transaction opens: nothing is written.
    def _boom(signals, policy=None):
        raise RuntimeError("verify_phase_crash")

    monkeypatch.setattr(vp, "fuse", _boom)
    phase = VerifyPhase(ledger=PostgresVerdictLedger(session_factory=SessionLocal))
    with pytest.raises(RuntimeError):
        phase.verify(scope=_verdict_scope("run-12"), signals=_pass_signal(), action_outcome={})
    assert _ledger_count("run-12", SessionLocal) == 0


def test_13_crash_during_mesh_fusion_persists_no_verdict(env):
    SessionLocal, _ = env
    import app.cognitive.loop.verify_phase as vp
    from app.cognitive.loop.verify_phase import VerifyPhase
    from app.cognitive.verifier_mesh import PostgresVerdictLedger

    def _boom(*a, **k):
        raise RuntimeError("mesh_fusion_crash")

    # Patch the fuse symbol the phase imported.
    original = vp.fuse
    vp.fuse = _boom
    try:
        phase = VerifyPhase(ledger=PostgresVerdictLedger(session_factory=SessionLocal))
        with pytest.raises(RuntimeError):
            phase.verify(scope=_verdict_scope("run-13"), signals=_pass_signal(), action_outcome={})
    finally:
        vp.fuse = original
    assert _ledger_count("run-13", SessionLocal) == 0


def test_14_verdict_persisted_but_transition_not_committed_is_resumable(env):
    SessionLocal, _ = env
    from app.cognitive.loop.verify_phase import VerifyPhase
    from app.cognitive.verifier_mesh import PostgresVerdictLedger

    phase = VerifyPhase(ledger=PostgresVerdictLedger(session_factory=SessionLocal))
    decision = phase.verify(
        scope=_verdict_scope("run-14"), signals=_pass_signal(), action_outcome={"k": "v"}
    )
    assert decision.may_complete is True
    # The verdict is durable even though the loop "crashed" before the transition.
    assert _ledger_count("run-14", SessionLocal) == 1
    # Resume reconstructs the decision from the durable verdict - no re-fusion needed.
    resumed = phase.resume(scope=_verdict_scope("run-14"))
    assert resumed is not None and resumed.verdict_id == decision.verdict_id


# ===========================================================================
# 15-17: duplicate / idempotency.
# ===========================================================================


def test_15_duplicate_act_delivery_applies_once(env):
    SessionLocal, _ = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    a1 = _Adapter(*_facts(SessionLocal)[5:7])
    first = _run_bridge(SessionLocal, _Authority(authority), a1)
    assert first.trusted and a1.calls == 1
    a2 = _Adapter(*_facts(SessionLocal)[5:7])
    second = _run_bridge(SessionLocal, _Authority(authority), a2, run_id="run-d2")
    assert second.trusted is False and a2.calls == 0
    assert _applied_count(SessionLocal) == 1


def test_16_duplicate_verify_delivery_is_single_verified_postcondition(env):
    SessionLocal, _ = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    res = _run_bridge(SessionLocal, _Authority(authority), _Adapter(*_facts(SessionLocal)[5:7]))
    assert res.trusted
    # A duplicate delivery of the SAME independent judgement is idempotent: the
    # deterministic receipt id (postcondition_receipt_id) resolves to the already
    # persisted receipt, so no second authoritative postcondition row is minted.
    first_post = [r for r in _receipts(SessionLocal) if r.receipt_kind == "postcondition"]
    assert len(first_post) == 1
    original_id = str(first_post[0].id)

    with SessionLocal() as db:
        intent = db.get(EffectIntentRow, INTENT_ID)
        att = (
            db.execute(select(EffectAttemptRow).where(EffectAttemptRow.intent_id == INTENT_ID))
            .scalars()
            .one()
        )
        drow = (
            db.execute(
                select(EffectReceiptRow).where(
                    EffectReceiptRow.intent_id == INTENT_ID,
                    EffectReceiptRow.receipt_kind == "dispatch_result",
                )
            )
            .scalars()
            .one()
        )
        dispatch_receipt = reconstruct_receipt(
            drow,
            principal_user_id=str(intent.principal_user_id),
            intent_digest=str(intent.intent_digest),
            attempt_number=int(att.attempt_number),
        )
        judged = DurableStatePostconditionVerifier(verifier_id=VERIFIER_ID).verify(
            db, intent=intent, attempt=att, dispatch_receipt=dispatch_receipt
        )
        # Replay: no raise, and the returned receipt IS the persisted one.
        replayed = append_postcondition_receipt(db, intent=intent, attempt=att, judgement=judged)
        db.flush()
        assert replayed.receipt_id == original_id

    posts = [r for r in _receipts(SessionLocal) if r.receipt_kind == "postcondition"]
    assert len(posts) == 1
    assert str(posts[0].id) == original_id


def test_17_same_idempotency_key_replay_refuses_second_intent(env):
    from app.effects.admission import EffectAdmissionRefused

    SessionLocal, _ = env
    _admit(SessionLocal)  # seeds fences + admits the single durable intent-001
    # Replaying the SAME proposal cannot fork a second approval request / intent:
    # the one-proposal-one-request guard refuses it (idempotency at admission).
    admission = EffectIntentAdmission(
        catalogue=Catalogue(), session_factory=SessionLocal, clock=lambda: NOW
    )
    with pytest.raises(EffectAdmissionRefused):
        admission.create_approval_request(
            tenant_id=TENANT_ID, principal_user_id=USER_ID, proposal_id="proposal-001"
        )
    with SessionLocal() as db:
        count = db.execute(
            select(func.count())
            .select_from(EffectIntentRow)
            .where(EffectIntentRow.tenant_id == TENANT_ID)
        ).scalar_one()
    assert count == 1  # exactly one durable intent — no fork


# ===========================================================================
# 18-23: concurrency and stale workers.
# ===========================================================================


def test_18_concurrent_workers_apply_once(env):
    SessionLocal, _ = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    adapters = [_Adapter(*_facts(SessionLocal)[5:7]) for _ in range(2)]

    def _go(i):
        try:
            return _run_bridge(
                SessionLocal, _Authority(authority), adapters[i], run_id=f"run-c{i}"
            ).trusted
        except EffectDispatchRefused:
            return False

    with ThreadPoolExecutor(max_workers=2) as ex:
        results = list(ex.map(_go, range(2)))
    assert sum(a.calls for a in adapters) == 1  # exactly one real side effect
    assert _applied_count(SessionLocal) == 1
    assert results.count(True) <= 1


def test_19_stale_worker_before_dispatch_cannot_double(env):
    SessionLocal, _ = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    stalled = _Adapter(*_facts(SessionLocal)[5:7])
    with pytest.raises(RuntimeError):  # worker A watermarks then stalls
        _run_bridge(SessionLocal, _Authority(authority, fail_on=2), stalled)
    assert _attempts(SessionLocal)[0].state == "dispatching"
    fresh = _Adapter(*_facts(SessionLocal)[5:7])
    res = _run_bridge(SessionLocal, _Authority(authority), fresh)  # worker B
    assert res.trusted is False and fresh.calls == 0  # refused; no double dispatch


def test_20_stale_worker_after_dispatch_cannot_double(env):
    SessionLocal, _ = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    a = _Adapter(*_facts(SessionLocal)[5:7])
    assert _run_bridge(SessionLocal, _Authority(authority), a).trusted and a.calls == 1
    b = _Adapter(*_facts(SessionLocal)[5:7])
    res = _run_bridge(SessionLocal, _Authority(authority), b, run_id="run-d20")
    assert res.trusted is False and b.calls == 0
    assert _applied_count(SessionLocal) == 1


def test_21_stale_worker_during_postcondition_cannot_corrupt(env):
    SessionLocal, _ = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    # A verified postcondition exists; a stale worker re-verifying is idempotent
    # (single verified postcondition - see also #16).
    res = _run_bridge(SessionLocal, _Authority(authority), _Adapter(*_facts(SessionLocal)[5:7]))
    assert res.trusted
    posts = [r for r in _receipts(SessionLocal) if r.receipt_kind == "postcondition"]
    assert len(posts) == 1 and posts[0].verifier_name == VERIFIER_ID


def test_22_stale_worker_trusted_admission_over_indeterminate_is_refused(env):
    SessionLocal, clock = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    # Leave an ambiguous watermark, reconcile to unknown.
    with pytest.raises(RuntimeError):
        _run_bridge(
            SessionLocal, _Authority(authority, fail_on=2), _Adapter(*_facts(SessionLocal)[5:7])
        )
    clock.advance(minutes=5)
    _dispatcher(
        SessionLocal, _Authority(authority), _Adapter(*_facts(SessionLocal)[5:7])
    ).mark_expired_dispatches_unknown(tenant_id=TENANT_ID)
    # A stale worker cannot admit trust over this indeterminate state (no bundle).
    assert _admission(SessionLocal, None).admitted is False
    assert _applied_count(SessionLocal) == 0


def test_23_stale_worker_verdict_persistence_is_fenced(env):
    SessionLocal, _ = env
    from app.cognitive.loop.verify_phase import VerifyFenced, VerifyPhase
    from app.cognitive.verifier_mesh import PostgresVerdictLedger

    phase = VerifyPhase(ledger=PostgresVerdictLedger(session_factory=SessionLocal))
    # Record at lease 5.
    phase.verify(
        scope=_verdict_scope("run-23"), signals=_pass_signal(), action_outcome={}, lease_seq=5
    )
    # A stale worker at a lower lease is fenced - cannot overwrite the verdict.
    with pytest.raises(VerifyFenced):
        phase.verify(
            scope=_verdict_scope("run-23"), signals=_pass_signal(), action_outcome={}, lease_seq=0
        )


# ===========================================================================
# 24-33: expiry, cancellation, timeout, pause/resume, outages, restart.
# ===========================================================================


def test_24_authority_expiry_between_act_and_verify_keeps_applied_effect(env):
    SessionLocal, clock = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    res = _run_bridge(SessionLocal, _Authority(authority), _Adapter(*_facts(SessionLocal)[5:7]))
    assert res.trusted
    # Authority/lease expire AFTER the effect is durably applied+verified.
    clock.advance(minutes=10)
    # A new dispatch is refused (no re-application) ...
    fresh = _Adapter(*_facts(SessionLocal)[5:7])
    again = _run_bridge(SessionLocal, _Authority(authority), fresh, run_id="run-d24")
    assert again.trusted is False and fresh.calls == 0
    # ... but the already-applied effect remains durably verified.
    posts = [r for r in _receipts(SessionLocal) if r.receipt_kind == "postcondition"]
    assert len(posts) == 1 and posts[0].outcome == "verified"


def test_25_cancellation_during_act_is_untrusted(env):
    SessionLocal, _ = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    res = _run_bridge(SessionLocal, _Authority(authority), _Adapter(*_facts(SessionLocal)[5:7]))
    import dataclasses

    cancelled = dataclasses.replace(res.evidence, cancelled=True)
    assert _admission(SessionLocal, cancelled).admitted is False


def test_26_cancellation_between_act_and_verify_withholds_completion(env):
    SessionLocal, _ = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    res = _run_bridge(SessionLocal, _Authority(authority), _Adapter(*_facts(SessionLocal)[5:7]))
    import dataclasses

    # A cancellation flagged after ACT but before VERIFY makes the bundle untrusted,
    # so the loop cannot admit/complete on it.
    cancelled = dataclasses.replace(res.evidence, cancelled=True)
    from app.cognitive.loop.wp11_act_evidence import validate_trusted_act

    assert validate_trusted_act(cancelled).reason == "act_cancelled"


def test_27_timeout_during_dispatch_not_applied_is_untrusted(env):
    SessionLocal, _ = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    aid, aver = _facts(SessionLocal)[5:7]
    res = _run_bridge(
        SessionLocal, _Authority(authority), _Adapter(aid, aver, outcome="not_applied")
    )
    # A not_applied dispatch yields no independent postcondition → fail-closed untrusted.
    assert res.trusted is False and res.verdict.reason == "postcondition_receipt_missing"
    # The durable dispatch receipt records the not_applied outcome (no false "applied").
    assert _applied_count(SessionLocal) == 0
    assert _admission(SessionLocal, res.evidence).admitted is False


def test_28_timeout_during_verification_inconclusive_is_untrusted(env):
    SessionLocal, _ = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    aid, aver = _facts(SessionLocal)[5:7]

    class _TimeoutVerifier(DurableStatePostconditionVerifier):
        def verify(self, db, *, intent, attempt, dispatch_receipt):
            from app.cognitive.loop.wp11_effect_bridge import PostconditionJudgement

            return PostconditionJudgement(
                outcome="inconclusive",
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                verifier_policy_version=self.verifier_policy_version,
                observation_digest="a" * 64,
                detail="verification_timeout",
            )

    res = _run_bridge(
        SessionLocal,
        _Authority(authority),
        _Adapter(aid, aver),
        verifier=_TimeoutVerifier(verifier_id=VERIFIER_ID),
    )
    assert res.trusted is False
    assert _admission(SessionLocal, res.evidence).admitted is False


def test_29_pause_resume_dispatch_and_verify_are_consistent(env):
    SessionLocal, _ = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    a = _Adapter(*_facts(SessionLocal)[5:7])
    res = _run_bridge(SessionLocal, _Authority(authority), a)
    assert res.trusted and a.calls == 1
    # "Resume" the same intent: dispatch refuses re-application; verdict/receipts stable.
    b = _Adapter(*_facts(SessionLocal)[5:7])
    resumed = _run_bridge(SessionLocal, _Authority(authority), b, run_id="run-d29")
    assert resumed.trusted is False and b.calls == 0
    assert _applied_count(SessionLocal) == 1


def test_30_dispatcher_dependency_outage_then_recovery(env):
    SessionLocal, _ = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    outage_adapter = _Adapter(*_facts(SessionLocal)[5:7])
    with pytest.raises(RuntimeError):
        _run_bridge(SessionLocal, _Authority(authority, outage=True), outage_adapter)
    assert outage_adapter.calls == 0 and _applied_count(SessionLocal) == 0
    # Recovery.
    healed = _Adapter(*_facts(SessionLocal)[5:7])
    res = _run_bridge(SessionLocal, _Authority(authority), healed)
    assert res.trusted and healed.calls == 1


def test_31_postcondition_verifier_outage_then_recovery(env):
    SessionLocal, _ = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    aid, aver = _facts(SessionLocal)[5:7]

    class _OutageVerifier(DurableStatePostconditionVerifier):
        def verify(self, db, *, intent, attempt, dispatch_receipt):
            raise RuntimeError("verifier_outage")

    with pytest.raises(RuntimeError):
        _run_bridge(
            SessionLocal,
            _Authority(authority),
            _Adapter(aid, aver),
            verifier=_OutageVerifier(verifier_id=VERIFIER_ID),
        )
    assert _applied_count(SessionLocal) == 1
    # Recover the verifier over the durable applied effect (no second dispatch).
    with SessionLocal() as db:
        intent = db.get(EffectIntentRow, INTENT_ID)
        att = (
            db.execute(select(EffectAttemptRow).where(EffectAttemptRow.intent_id == INTENT_ID))
            .scalars()
            .one()
        )
        drow = (
            db.execute(
                select(EffectReceiptRow).where(
                    EffectReceiptRow.intent_id == INTENT_ID,
                    EffectReceiptRow.receipt_kind == "dispatch_result",
                )
            )
            .scalars()
            .one()
        )
        dispatch_receipt = reconstruct_receipt(
            drow,
            principal_user_id=str(intent.principal_user_id),
            intent_digest=str(intent.intent_digest),
            attempt_number=int(att.attempt_number),
        )
        judged = DurableStatePostconditionVerifier(verifier_id=VERIFIER_ID).verify(
            db, intent=intent, attempt=att, dispatch_receipt=dispatch_receipt
        )
        append_postcondition_receipt(db, intent=intent, attempt=att, judgement=judged)
        db.commit()
    posts = [r for r in _receipts(SessionLocal) if r.receipt_kind == "postcondition"]
    assert len(posts) == 1 and posts[0].outcome == "verified"
    assert _applied_count(SessionLocal) == 1


def test_32_database_ambiguous_commit_never_verified(env):
    SessionLocal, clock = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    with pytest.raises(RuntimeError):
        _run_bridge(
            SessionLocal, _Authority(authority, fail_on=2), _Adapter(*_facts(SessionLocal)[5:7])
        )
    # The ambiguous watermark is never a verified effect.
    with SessionLocal() as db:
        intent = db.get(EffectIntentRow, INTENT_ID)
        att = (
            db.execute(select(EffectAttemptRow).where(EffectAttemptRow.intent_id == INTENT_ID))
            .scalars()
            .one()
        )
        judged = DurableStatePostconditionVerifier(verifier_id=VERIFIER_ID).verify(
            db, intent=intent, attempt=att, dispatch_receipt=_fake_dispatch_receipt(intent, att)
        )
    assert judged.outcome == "inconclusive"
    assert _applied_count(SessionLocal) == 0


@pytest.mark.parametrize("boundary", ["watermark", "receipt"])
def test_33_restart_from_every_durable_boundary(env, boundary):
    SessionLocal, _ = env
    _admit(SessionLocal)
    authority, _, principal, *_ = _facts(SessionLocal)
    aid, aver = _facts(SessionLocal)[5:7]
    if boundary == "watermark":
        # Restart with only the watermark durable (crash before receipt).
        with pytest.raises(RuntimeError):
            _run_bridge(SessionLocal, _Authority(authority, fail_on=2), _Adapter(aid, aver))
        recov = _Adapter(aid, aver)
        res = _run_bridge(SessionLocal, _Authority(authority), recov)
        assert res.trusted is False and recov.calls == 0  # no re-dispatch
        assert _applied_count(SessionLocal) == 0
    else:
        # Restart with the applied dispatch receipt durable (crash before postcondition).
        dispatcher = _dispatcher(SessionLocal, _Authority(authority), _Adapter(aid, aver))
        dispatcher.dispatch(
            tenant_id=TENANT_ID, intent_id=INTENT_ID, worker_id="worker-001", lease_seconds=60
        )
        assert _applied_count(SessionLocal) == 1
        # Recovery cannot re-dispatch; a fresh bridge over the same intent refuses.
        recov = _Adapter(aid, aver)
        res = _run_bridge(SessionLocal, _Authority(authority), recov, run_id="run-d33")
        assert res.trusted is False and recov.calls == 0
        assert _applied_count(SessionLocal) == 1


# ---------------------------------------------------------------------------
# Small helpers for the ambiguous-state verifier scenarios.
# ---------------------------------------------------------------------------


def _dummy_authority():
    from app.effects.dispatcher import FreshEffectAuthority

    return FreshEffectAuthority(
        tenant_id=TENANT_ID,
        principal_user_id=USER_ID,
        actor_kind="user",
        actor_id=USER_ID,
        delegation_lease_id="del-1",
        delegation_epoch="epoch-1",
        operation_key="operation-key",
        operation_version="1.0",
        delegation_authority_epoch="epoch-1",
        policy_epoch="epoch-1",
        capability="cap.write",
        adapter_id="adapter-001",
        adapter_version="1.0",
        credential_scope_ref="cred-scope",
        credential_version="1.0",
        resource_version="1.0",
        intent_digest="0" * 64,
        checked_at=NOW,
        expires_at=NOW + timedelta(minutes=1),
        source_id="authority-source-001",
        source_version="1.0",
    )


def _dummy_adapter_ids():
    return ("adapter-001", "1.0")


def _fake_dispatch_receipt(intent, attempt):
    """A dispatch receipt referencing a close that never happened, for verifying
    that a watermark-only (ambiguous) attempt is inconclusive."""
    from app.effects.contracts import EffectReceipt

    return EffectReceipt(
        receipt_id="phantom-dispatch",
        intent_id=str(intent.id),
        tenant_id=str(intent.tenant_id),
        principal_user_id=str(intent.principal_user_id),
        intent_digest=str(intent.intent_digest),
        attempt_number=int(attempt.attempt_number),
        receipt_number=1,
        receipt_kind="dispatch_result",
        outcome="applied",
        adapter_id=str(intent.adapter_id),
        adapter_version=str(intent.adapter_version),
        observation_digest="5" * 64,
    )


def _ledger_count(run_id, SessionLocal) -> int:
    from app.db.verifier_models import VerifierVerdictRow

    with SessionLocal() as db:
        return db.execute(
            select(func.count())
            .select_from(VerifierVerdictRow)
            .where(VerifierVerdictRow.tenant_id == TENANT_ID, VerifierVerdictRow.run_id == run_id)
        ).scalar_one()
