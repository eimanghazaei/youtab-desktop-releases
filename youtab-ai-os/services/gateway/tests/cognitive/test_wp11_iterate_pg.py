"""Scope E — full production LoopRunner.iterate() traversal on real PostgreSQL.

Proves the real chain end to end through the actual runner control flow:

    iterate() -> PREPARE_CONTEXT -> RETRIEVE -> REASON -> PLAN -> ACT
      -> WP-11 trusted-ACT admission (durable dispatch + independent postcondition)
      -> OBSERVE -> VERIFY -> UPDATE_MEMORY -> REFLECT -> NEXT_STEP -> COMPLETE

The ACT interceptor drives the REAL EffectDispatcher via the WP-11 bridge on an
intent admitted through the production admission pipeline, and hands the runner a
trusted-ACT evidence marker. The runner's aggregation boundary ADMITS it (instead
of the legacy quarantine) only because it re-validates the evidence and confirms
the receipts are durable. A control variant with no marker STALLs (quarantined),
proving the two paths are real. The VERIFY position and REFLECT-after ordering
are asserted from the produced step results.

Gated on ``DATABASE_URL`` (PostgreSQL). The Verifier Mesh fusion/ledger chain is
proven independently (VerifyPhase suite); here VERIFY is exercised in-position.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta

import pytest

DATABASE_URL = os.environ.get("DATABASE_URL", "")
pytestmark = pytest.mark.skipif(
    not DATABASE_URL.startswith("postgresql"),
    reason="Scope E iterate() proof requires real PostgreSQL (DATABASE_URL)",
)

from app.cognitive.loop.models import (  # noqa: E402
    LoopContext,
    LoopIterationDecision,
    LoopStepName,
    LoopStepResult,
    LoopStepStatus,
)
from app.cognitive.loop.runner import LoopRunner  # noqa: E402
from app.cognitive.loop.steps.verify import VerifyStepImpl  # noqa: E402
from app.cognitive.loop.verify_phase import VerifyPhase  # noqa: E402
from app.cognitive.loop.wp11_act_evidence import TRUSTED_ACT_MARKER_KEY, ActScope  # noqa: E402
from app.cognitive.loop.wp11_effect_bridge import (  # noqa: E402
    ActEffectBridge,
    DurableStatePostconditionVerifier,
)
from app.cognitive.protocols.tenant_scope import TenantScope  # noqa: E402
from app.cognitive.verifier_mesh import PostgresVerdictLedger  # noqa: E402
from app.db.kill_switch_models import KILL_SWITCH_ROW_ID, PlatformKillSwitch  # noqa: E402
from app.db.model_registry import register_all_models  # noqa: E402
from app.db.user_models import User  # noqa: E402
from app.effects.db_models import EffectIntentRow  # noqa: E402
from app.effects.dispatcher import (  # noqa: E402
    AdapterDispatchObservation,
    EffectDispatcher,
    FreshEffectAuthority,
)
from sqlalchemy import text  # noqa: E402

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


@pytest.fixture
def session_local(monkeypatch):
    register_all_models()
    from app.db.database import Base, SessionLocal

    Base.metadata.create_all(SessionLocal.kw["bind"])
    monkeypatch.setattr("app.effects.dispatcher._now", lambda: NOW)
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
    yield SessionLocal
    with SessionLocal() as db:
        _cleanup(db)


def _admit(SessionLocal):
    catalogue = Catalogue()
    seed_fences(SessionLocal, catalogue)
    admission = EffectIntentAdmission(
        catalogue=catalogue, session_factory=SessionLocal, clock=lambda: NOW
    )
    request_id = admission.create_approval_request(
        tenant_id=TENANT_ID, principal_user_id=USER_ID, proposal_id="proposal-001"
    )
    admission.approve(approval_request_id=request_id, scope=reviewer_scope())


def _authority_from_row(row) -> FreshEffectAuthority:
    return FreshEffectAuthority(
        tenant_id=str(row.tenant_id),
        principal_user_id=str(row.principal_user_id),
        actor_kind=str(row.actor_kind),
        actor_id=str(row.actor_id),
        delegation_lease_id=str(row.delegation_lease_id),
        delegation_epoch=str(row.delegation_epoch),
        operation_key=str(row.operation_key),
        operation_version=str(row.operation_version),
        delegation_authority_epoch=str(row.delegation_authority_epoch),
        policy_epoch=str(row.policy_epoch),
        capability=str(row.capability),
        adapter_id=str(row.adapter_id),
        adapter_version=str(row.adapter_version),
        credential_scope_ref=str(row.credential_scope_ref),
        credential_version=str(row.credential_version),
        resource_version=str(row.resource_version),
        intent_digest=str(row.intent_digest),
        checked_at=NOW,
        expires_at=NOW + timedelta(minutes=1),
        source_id="authority-source-001",
        source_version="1.0",
    )


class _RowAuthority:
    source_id = "authority-source-001"
    source_version = "1.0"

    def __init__(self, authority):
        self._authority = authority

    def read_fresh_authority(self, db, *, intent, checked_at):
        del db, intent, checked_at
        return self._authority


class _AppliedAdapter:
    def __init__(self, adapter_id, adapter_version):
        self.adapter_id = adapter_id
        self.adapter_version = adapter_version
        self.max_call_seconds = 5

    def dispatch(self, intent, *, deadline):
        del intent, deadline
        return AdapterDispatchObservation(
            outcome="applied",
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


def _now_ctx() -> datetime:
    return datetime(2026, 8, 19, 10, 0, tzinfo=UTC)


class _SucceedStep:
    """A minimal in-position step interceptor returning SUCCEEDED."""

    def __init__(self, step_name: str):
        self.step_name = step_name

    def execute(self, ctx, scope) -> LoopStepResult:
        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=LoopStepName(self.step_name),
            status=LoopStepStatus.SUCCEEDED,
            output_summary=f"{self.step_name}_ok",
            started_at=ctx.started_at,
            completed_at=None,
            metadata={},
        )

    # REFLECT/VERIFY are fed the observation via this hook by the runner.
    def execute_from_observation(self, ctx, scope, observation) -> LoopStepResult:
        del observation
        return self.execute(ctx, scope)


# The runner's legacy OBSERVE/REFLECT gates require a reflection that binds a
# FAILED learning intent to the current OBSERVE's negative outcome. This learning
# signal is orthogonal to WP-11 effect trust (the effect was verified-applied);
# these two steps satisfy that binding so the real iterate() can reach COMPLETE.
_OBSERVED_OUTCOME = {"succeeded": False, "detail": "learning_signal_not_self_certified"}


class _ObserveStep:
    step_name = "observe"

    def execute(self, ctx, scope) -> LoopStepResult:
        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=LoopStepName.OBSERVE,
            status=LoopStepStatus.SUCCEEDED,
            output_summary="observe_ok",
            started_at=ctx.started_at,
            completed_at=None,
            metadata={"observed_outcome": dict(_OBSERVED_OUTCOME)},
        )


class _ReflectStep:
    step_name = "reflect"

    def execute(self, ctx, scope) -> LoopStepResult:
        return self._result(ctx)

    def execute_from_observation(self, ctx, scope, observation) -> LoopStepResult:
        del observation
        return self._result(ctx)

    def _result(self, ctx) -> LoopStepResult:
        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=LoopStepName.REFLECT,
            status=LoopStepStatus.SUCCEEDED,
            output_summary="reflect_ok",
            started_at=ctx.started_at,
            completed_at=None,
            metadata={
                "reflection_row_intent": {
                    "outcome": "failed",
                    "would_repeat": False,
                    "metadata": {"observed_outcome": dict(_OBSERVED_OUTCOME)},
                }
            },
        )


class _TrustedActStep:
    """ACT interceptor that drives the REAL WP-11 bridge and hands the runner a
    trusted-ACT evidence marker bound to this iteration's scope."""

    step_name = "act"

    def __init__(self, SessionLocal, *, marker: bool = True):
        self._SessionLocal = SessionLocal
        self._marker = marker

    def execute(self, ctx, scope) -> LoopStepResult:
        with self._SessionLocal() as db:
            row = db.get(EffectIntentRow, INTENT_ID)
            authority = _authority_from_row(row)
            adapter_key = (
                str(row.effect_kind),
                str(row.schema_id),
                str(row.schema_version),
                str(row.adapter_id),
                str(row.adapter_version),
            )
            principal = str(row.principal_user_id)
            adapter = _AppliedAdapter(str(row.adapter_id), str(row.adapter_version))
            capability = str(row.capability)
            policy_epoch = str(row.policy_epoch)

        dispatcher = EffectDispatcher(
            session_factory=self._SessionLocal,
            authority_source=_RowAuthority(authority),
            adapters={adapter_key: adapter},
            call_runner=_InlineRunner(),
        )
        bridge = ActEffectBridge(
            dispatcher=dispatcher,
            verifier=DurableStatePostconditionVerifier(verifier_id=VERIFIER_ID),
            session_factory=self._SessionLocal,
        )
        result = bridge.dispatch_and_verify(
            scope=ActScope(
                tenant_id=TENANT_ID,
                run_id=ctx.iteration_id,
                iteration_id=ctx.iteration_id,
                action_id="act-1",
                intent_id=INTENT_ID,
                principal_user_id=principal,
            ),
            worker_id="worker-001",
            requested_capability=capability,
            authorized_capability=capability,
            policy_epoch=policy_epoch,
            authority_fence_id="fence-1",
        )
        assert result.trusted, result.verdict.reason
        metadata: dict = {}
        if self._marker:
            metadata[TRUSTED_ACT_MARKER_KEY] = result.evidence
        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=LoopStepName.ACT,
            status=LoopStepStatus.SUCCEEDED,
            output_summary="act_executed_effect",
            started_at=ctx.started_at,
            completed_at=None,
            metadata=metadata,
        )


def _real_verify(SessionLocal) -> VerifyStepImpl:
    """The production VERIFY step, deriving its signals from the trusted ACT
    evidence the runner admits (never caller-seeded)."""
    return VerifyStepImpl(
        verify_phase=VerifyPhase(ledger=PostgresVerdictLedger(session_factory=SessionLocal))
    )


def _runner(SessionLocal, act_step, verify_step=None) -> LoopRunner:
    return LoopRunner(
        prepare_context=_SucceedStep("prepare_context"),
        retrieve=_SucceedStep("retrieve"),
        reason=_SucceedStep("reason"),
        plan=_SucceedStep("plan"),
        act=act_step,
        observe=_ObserveStep(),
        verify=verify_step if verify_step is not None else _SucceedStep("verify"),
        update_memory=_SucceedStep("update_memory"),
        reflect=_ReflectStep(),
        next_step=_SucceedStep("next_step"),
    )


def _ctx() -> LoopContext:
    return LoopContext(
        iteration_id="iter-wp11-e2e",
        tenant_id=TENANT_ID,
        user_id=USER_ID,
        goal_summary="WP-11 verified-effect end-to-end iteration",
        started_at=_now_ctx(),
    )


def _scope() -> TenantScope:
    return TenantScope(tenant_id=TENANT_ID, user_id=USER_ID)


def test_iterate_admits_trusted_act_and_completes(session_local):
    _admit(session_local)
    # The production VERIFY derives its PASS from the trusted ACT evidence — no
    # caller-seeded signal. A trusted, independently-verified effect completes.
    runner = _runner(
        session_local,
        _TrustedActStep(session_local, marker=True),
        verify_step=_real_verify(session_local),
    )
    outcome = runner.iterate(_ctx(), _scope())

    by_step = {r.step: r for r in outcome.step_results}
    act = by_step[LoopStepName.ACT]
    # ACT was ADMITTED (not quarantined): status preserved + trusted audit summary.
    assert act.status == LoopStepStatus.SUCCEEDED, act.output_summary
    assert act.output_summary == "act_admitted: wp11_trusted_effect_verified"
    assert act.metadata.get("wp11_act_admission") == "trusted"
    assert len(act.metadata.get("wp11_receipt_digests", [])) == 2

    # VERIFY derived a required PASS from the trusted ACT (not caller input).
    verify = by_step[LoopStepName.VERIFY]
    marker = verify.metadata["verify_verdict"]
    assert marker["required"] is True
    assert marker["verdict"] == "pass"
    assert marker["may_complete"] is True

    # Canonical ordering: ACT before VERIFY before REFLECT; VERIFY present.
    order = [r.step for r in outcome.step_results]
    assert LoopStepName.VERIFY in order
    assert order.index(LoopStepName.ACT) < order.index(LoopStepName.VERIFY)
    assert order.index(LoopStepName.VERIFY) < order.index(LoopStepName.REFLECT)

    # The whole real iterate() completed via the trusted ACT + derived PASS.
    assert outcome.decision == LoopIterationDecision.COMPLETE, outcome.summary


def test_iterate_trusted_act_with_no_verify_marker_continues_fail_closed(session_local):
    """A trusted ACT whose VERIFY emits no verdict marker (a non-production stub)
    must NOT complete: the runner's evidence_required gate downgrades to CONTINUE,
    writes a resumable checkpoint, and emits the continued audit."""
    _admit(session_local)
    runner = _runner(session_local, _TrustedActStep(session_local, marker=True))
    outcome = runner.iterate(_ctx(), _scope())

    act = {r.step: r for r in outcome.step_results}[LoopStepName.ACT]
    assert act.metadata.get("wp11_act_admission") == "trusted"
    # No verdict backs the applied effect → fail-closed CONTINUE, never COMPLETE.
    assert outcome.decision == LoopIterationDecision.CONTINUE, outcome.summary
    assert "no VERIFY marker present" in outcome.summary


def test_iterate_without_marker_quarantines_act_and_stalls(session_local):
    _admit(session_local)
    runner = _runner(session_local, _TrustedActStep(session_local, marker=False))
    outcome = runner.iterate(_ctx(), _scope())

    by_step = {r.step: r for r in outcome.step_results}
    act = by_step[LoopStepName.ACT]
    # No marker -> legacy quarantine -> FAILED -> STALL. VERIFY/REFLECT never run.
    assert act.status == LoopStepStatus.FAILED
    assert act.metadata.get("failure_reason") == "legacy_act_success_quarantined"
    assert outcome.decision == LoopIterationDecision.STALL
    order = [r.step for r in outcome.step_results]
    assert LoopStepName.VERIFY not in order
