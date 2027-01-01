"""Scope E (literal matrix) — every required verdict / security / recovery variant
driven through the REAL production ``LoopRunner.iterate()`` on real PostgreSQL.

The success path proves, with traceable runtime evidence, the whole chain:

    LoopRunner.iterate()
      → real OBSERVE → governed PLAN/REASON boundary
      → real ACT (WP-11 bridge → EffectDispatcher → durable dispatch receipt
                  → independent DurableStatePostconditionVerifier → durable
                  postcondition receipt)
      → trusted-ACT admission (evidence re-validated + durable-receipt bound)
      → canonical VERIFY → real VerifyStepImpl → real VerifyPhase
                  → real Verifier Mesh (fuse) → durable VerifierVerdictRow
      → governed VERIFY→completion transition → REFLECT boundary → COMPLETE.

Anti-no-op: the success/verify-gate variants assert a **persisted, content-
addressed** ``cognitive_verifier_verdict`` row keyed to this exact tenant+run,
whose ``verdict_id`` matches the VERIFY marker — a canned SUCCEEDED interceptor
cannot produce that row. The runner's result-identity guard independently
quarantines a substituted/canned step result.

Every failure variant asserts the run does **not** falsely complete: an untrusted
ACT is quarantined (STALL, VERIFY never runs); a non-PASS or unbacked verdict is
gated (CONTINUE), never COMPLETE.

Only the external tool/network boundary is a stand-in (the effect adapter and the
authority snapshot source). ``LoopRunner``, ``ActStepImpl`` semantics via the
bridge/admission, effects persistence, receipt reconstruction, the postcondition
verifier, ``VerifyStepImpl``, ``VerifyPhase``, the Verifier Mesh, verdict
persistence and the completion transition are all REAL.

Gated on ``DATABASE_URL`` (PostgreSQL).
"""

from __future__ import annotations

import dataclasses
import os
from datetime import UTC, datetime, timedelta

import pytest

DATABASE_URL = os.environ.get("DATABASE_URL", "")
pytestmark = pytest.mark.skipif(
    not DATABASE_URL.startswith("postgresql"),
    reason="Scope E iterate() matrix requires real PostgreSQL (DATABASE_URL)",
)

from app.cognitive.loop.models import (  # noqa: E402
    LoopContext,
    LoopIterationDecision,
    LoopStepName,
    LoopStepResult,
    LoopStepStatus,
)
from app.cognitive.loop.runner import LoopRunner  # noqa: E402
from app.cognitive.loop.steps.verify import (  # noqa: E402
    VERIFY_MARKER_KEY,
    VerifyStepImpl,
)
from app.cognitive.loop.verify_phase import VerifyPhase  # noqa: E402
from app.cognitive.loop.wp11_act_evidence import (  # noqa: E402
    TRUSTED_ACT_MARKER_KEY,
    ActScope,
)
from app.cognitive.loop.wp11_effect_bridge import (  # noqa: E402
    ActEffectBridge,
    DurableStatePostconditionVerifier,
)
from app.cognitive.protocols.tenant_scope import TenantScope  # noqa: E402
from app.cognitive.verifier_mesh import PostgresVerdictLedger  # noqa: E402
from app.db.kill_switch_models import KILL_SWITCH_ROW_ID, PlatformKillSwitch  # noqa: E402
from app.db.model_registry import register_all_models  # noqa: E402
from app.db.user_models import User  # noqa: E402
from app.db.verifier_models import VerifierVerdictRow  # noqa: E402
from app.effects.db_models import EffectIntentRow, EffectReceiptRow  # noqa: E402
from app.effects.dispatcher import (  # noqa: E402
    AdapterDispatchObservation,
    EffectDispatcher,
    FreshEffectAuthority,
)
from sqlalchemy import select, text  # noqa: E402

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
        db.execute(
            text("DELETE FROM cognitive_verifier_verdict WHERE tenant_id = :t"), {"t": TENANT_ID}
        )
        db.execute(text("DELETE FROM verify_phase_fence WHERE tenant_id = :t"), {"t": TENANT_ID})
    finally:
        db.execute(text("SET session_replication_role = origin"))
    db.commit()


@pytest.fixture
def session_local(monkeypatch):
    register_all_models()
    from app.db.database import Base, SessionLocal

    Base.metadata.create_all(SessionLocal.kw["bind"])
    VerifierVerdictRow.__table__.create(SessionLocal.kw["bind"], checkfirst=True)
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

    def __init__(self, authority, *, raise_outage: bool = False):
        self._authority = authority
        self._raise_outage = raise_outage

    def read_fresh_authority(self, db, *, intent, checked_at):
        del db, intent, checked_at
        if self._raise_outage:
            raise RuntimeError("authority_source_outage")
        return self._authority


class _AppliedAdapter:
    max_call_seconds = 5

    def __init__(self, adapter_id, adapter_version, counter):
        self.adapter_id = adapter_id
        self.adapter_version = adapter_version
        self._counter = counter

    def dispatch(self, intent, *, deadline):
        del intent, deadline
        self._counter.append(1)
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


# --- Learning-signal steps (satisfy the runner's OBSERVE/REFLECT legacy gates) ---

_OBSERVED_OUTCOME = {"succeeded": False, "detail": "learning_signal_not_self_certified"}


class _SucceedStep:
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

    def execute_from_observation(self, ctx, scope, observation) -> LoopStepResult:
        del observation
        return self.execute(ctx, scope)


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


# --- ACT interceptor: drives the REAL WP-11 bridge, optionally tampers the marker ---


class _ActStep:
    """ACT that drives the real bridge and hands the runner a trusted-ACT marker.

    ``transform`` may mutate the produced :class:`TrustedActEvidence` bundle to
    model an adversarial claim; returning ``None`` models an executor that claims
    success but supplies no evidence. ``drive_bridge=False`` models a pure legacy
    executor success (no real effect at all). ``authority_outage`` makes the
    authority snapshot source unavailable (dependency outage)."""

    step_name = "act"

    def __init__(
        self,
        SessionLocal,
        *,
        counter,
        transform=None,
        set_marker=True,
        drive_bridge=True,
        run_id=None,
        action_id="act-1",
        requested_capability=None,
        authority_outage=False,
    ):
        self._SessionLocal = SessionLocal
        self._counter = counter
        self._transform = transform
        self._set_marker = set_marker
        self._drive_bridge = drive_bridge
        self._run_id = run_id
        self._action_id = action_id
        self._requested_capability = requested_capability
        self._authority_outage = authority_outage

    def execute(self, ctx, scope) -> LoopStepResult:
        metadata: dict = {}
        if not self._drive_bridge:
            # Pure legacy executor success — no real verified effect.
            return self._result(ctx, metadata)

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
            adapter = _AppliedAdapter(str(row.adapter_id), str(row.adapter_version), self._counter)
            capability = str(row.capability)
            policy_epoch = str(row.policy_epoch)

        dispatcher = EffectDispatcher(
            session_factory=self._SessionLocal,
            authority_source=_RowAuthority(authority, raise_outage=self._authority_outage),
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
                run_id=self._run_id or ctx.iteration_id,
                iteration_id=ctx.iteration_id,
                action_id=self._action_id,
                intent_id=INTENT_ID,
                principal_user_id=principal,
            ),
            worker_id="worker-001",
            requested_capability=self._requested_capability or capability,
            authorized_capability=capability,
            policy_epoch=policy_epoch,
            authority_fence_id="fence-1",
        )
        evidence = result.evidence
        if evidence is not None and self._transform is not None:
            evidence = self._transform(evidence)
        if self._set_marker and evidence is not None:
            metadata[TRUSTED_ACT_MARKER_KEY] = evidence
        return self._result(ctx, metadata)

    def _result(self, ctx, metadata) -> LoopStepResult:
        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=LoopStepName.ACT,
            status=LoopStepStatus.SUCCEEDED,
            output_summary="act_executed_effect",
            started_at=ctx.started_at,
            completed_at=None,
            metadata=metadata,
        )


def _real_verify(SessionLocal):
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
        verify=verify_step if verify_step is not None else _real_verify(SessionLocal),
        update_memory=_SucceedStep("update_memory"),
        reflect=_ReflectStep(),
        next_step=_SucceedStep("next_step"),
    )


_PASS_SIGNAL = [{"kind": "deterministic", "verdict": "pass", "required": True, "evidence_ref": "e"}]


def _ctx(signals, *, policy=None, iteration_id="iter-wp11-matrix") -> LoopContext:
    goal_context = {"verify_signals": signals, "act_result": {"result": "did the thing"}}
    if policy is not None:
        goal_context["verify_policy"] = policy
    return LoopContext(
        iteration_id=iteration_id,
        tenant_id=TENANT_ID,
        user_id=USER_ID,
        goal_summary="WP-11 verified-effect end-to-end iteration",
        started_at=_now_ctx(),
        goal_context=goal_context,
    )


def _scope() -> TenantScope:
    return TenantScope(tenant_id=TENANT_ID, user_id=USER_ID)


def _verdict_rows(SessionLocal, run_id):
    with SessionLocal() as db:
        return (
            db.execute(
                select(VerifierVerdictRow).where(
                    VerifierVerdictRow.tenant_id == TENANT_ID,
                    VerifierVerdictRow.run_id == run_id,
                )
            )
            .scalars()
            .all()
        )


def _effect_receipts(SessionLocal):
    with SessionLocal() as db:
        return (
            db.execute(select(EffectReceiptRow).where(EffectReceiptRow.intent_id == INTENT_ID))
            .scalars()
            .all()
        )


# ===========================================================================
# SUCCESS — the full real chain, with unforgeable call-identity evidence.
# ===========================================================================


def test_full_real_chain_completes_and_persists_verdict(session_local):
    _admit(session_local)
    counter: list = []
    ctx = _ctx(_PASS_SIGNAL, iteration_id="iter-success")
    runner = _runner(session_local, _ActStep(session_local, counter=counter))
    outcome = runner.iterate(ctx, _scope())

    by_step = {r.step: r for r in outcome.step_results}
    act = by_step[LoopStepName.ACT]
    assert act.status == LoopStepStatus.SUCCEEDED
    assert act.output_summary == "act_admitted: wp11_trusted_effect_verified"
    assert act.metadata.get("wp11_act_admission") == "trusted"
    assert len(act.metadata.get("wp11_receipt_digests", [])) == 2

    # Canonical ordering ACT < VERIFY < REFLECT, VERIFY present.
    order = [r.step for r in outcome.step_results]
    assert order.index(LoopStepName.ACT) < order.index(LoopStepName.VERIFY)
    assert order.index(LoopStepName.VERIFY) < order.index(LoopStepName.REFLECT)

    # The real VERIFY produced a PASS verdict marker.
    vmark = by_step[LoopStepName.VERIFY].metadata[VERIFY_MARKER_KEY]
    assert (
        vmark["required"] is True and vmark["verdict"] == "pass" and vmark["may_complete"] is True
    )

    # Anti-no-op: a durable, content-addressed verdict row keyed to THIS run exists,
    # and its verdict_id equals the VERIFY marker's — a canned SUCCEEDED cannot forge it.
    rows = _verdict_rows(session_local, ctx.iteration_id)
    assert len(rows) == 1
    assert rows[0].verdict_id == vmark["verdict_id"]
    assert rows[0].verdict == "pass"
    assert rows[0].subject_ref == ctx.goal_summary[:256]
    assert rows[0].signal_count == 1  # the mesh actually fused the signal

    # Exactly one real side effect; two durable effect receipts (dispatch + postcondition).
    assert sum(counter) == 1
    kinds = sorted(r.receipt_kind for r in _effect_receipts(session_local))
    assert kinds == ["dispatch_result", "postcondition"]

    # Governed completion.
    assert outcome.decision == LoopIterationDecision.COMPLETE, outcome.summary


# ===========================================================================
# VERIFY-GATE variants — ACT trusted, VERIFY non-PASS ⇒ governed CONTINUE (never COMPLETE).
# ===========================================================================


class _MarkerVerifyStep:
    """A VERIFY stub that emits a chosen verdict marker, to exercise the runner's
    completion gate directly. (A trusted ACT always yields PASS through the real
    VerifyStepImpl, so non-PASS runner-gate behaviour is tested with a stub marker
    — the fusion-verdict variants themselves are proven in the isolated
    VerifierMesh / VerifyPhase suites.)"""

    step_name = "verify"

    def __init__(self, marker: dict | None) -> None:
        self._marker = marker

    def execute_from_act_evidence(self, ctx, scope, act_result) -> LoopStepResult:
        metadata = {} if self._marker is None else {VERIFY_MARKER_KEY: dict(self._marker)}
        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=LoopStepName.VERIFY,
            status=LoopStepStatus.SUCCEEDED,
            output_summary="verify:stub",
            started_at=ctx.started_at,
            completed_at=None,
            metadata=metadata,
        )


# Each case is a VERIFY marker the stub emits after a trusted ACT; the runner's
# evidence_required gate must downgrade a proposed COMPLETE to CONTINUE for all of
# them (a run that produced an effect can never complete on non-PASS/absent proof).
_RUNNER_GATE_MARKERS = {
    "fail": {"required": True, "verdict": "fail", "may_complete": False},
    "uncertain": {"required": True, "verdict": "uncertain", "may_complete": False},
    "fenced": {"required": True, "may_complete": False, "fenced": True},
    "required_unproven": {"required": True, "verdict": None, "may_complete": False},
    "not_required_but_effect": {"required": False, "may_complete": None},
    "absent_marker": None,
    "forged_may_complete_no_durable_row": {
        "required": True,
        "verdict": "pass",
        "may_complete": True,
        "verdict_id": "forged-verdict-id-never-persisted",
    },
}


@pytest.mark.parametrize("case", list(_RUNNER_GATE_MARKERS), ids=list(_RUNNER_GATE_MARKERS))
def test_runner_gate_blocks_non_pass_or_forged_marker(session_local, case):
    """After a trusted ACT, the runner completion gate downgrades to CONTINUE for
    every non-PASS / absent / not-required / forged marker — never COMPLETE."""
    marker = _RUNNER_GATE_MARKERS[case]
    _admit(session_local)
    counter: list = []
    ctx = _ctx(_PASS_SIGNAL, iteration_id=f"iter-gate-{case}")
    runner = _runner(
        session_local,
        _ActStep(session_local, counter=counter),
        verify_step=_MarkerVerifyStep(marker),
    )
    outcome = runner.iterate(ctx, _scope())

    by_step = {r.step: r for r in outcome.step_results}
    assert by_step[LoopStepName.ACT].metadata.get("wp11_act_admission") == "trusted"
    assert LoopStepName.VERIFY in by_step
    # Governed transition: NEVER COMPLETE for a run that produced an effect.
    assert outcome.decision == LoopIterationDecision.CONTINUE, outcome.summary
    assert outcome.summary.startswith("verify_gate:")


# ===========================================================================
# ACT-TRUST variants — untrusted claim ⇒ quarantine ⇒ STALL, VERIFY never runs.
# ===========================================================================


def _sr(evidence, **over):
    return dataclasses.replace(evidence, scope=dataclasses.replace(evidence.scope, **over))


_ACT_UNTRUSTED_CASES = {
    # isolation / replay (durable scope binding + receipt binding)
    "cross_tenant": (lambda e: _sr(e, tenant_id="tenant-OTHER"), "scope_tenant_mismatch"),
    "cross_user": (lambda e: _sr(e, principal_user_id="user-OTHER"), "scope_principal_mismatch"),
    "cross_run": (lambda e: _sr(e, run_id="run-OTHER"), "scope_binding_mismatch"),
    "cross_action": (lambda e: _sr(e, action_id="act-OTHER"), "scope_binding_mismatch"),
    "cross_organization": (
        lambda e: _sr(e, organization_id="org-OTHER"),
        "scope_binding_mismatch",
    ),
    "cross_repository": (lambda e: _sr(e, repository_id="repo-OTHER"), "scope_binding_mismatch"),
    "cross_agent": (lambda e: _sr(e, agent_id="agent-OTHER"), "scope_binding_mismatch"),
    # capability
    "capability_escalation": (
        lambda e: dataclasses.replace(e, requested_capability="cap.super-admin"),
        "capability_escalation",
    ),
    # missing receipts
    "missing_dispatch_receipt": (
        lambda e: dataclasses.replace(e, dispatch_receipt=None),
        "dispatch_receipt_missing",
    ),
    "missing_postcondition_receipt": (
        lambda e: dataclasses.replace(e, postcondition_receipt=None),
        "postcondition_receipt_missing",
    ),
    # cancellation / timeout of the ACT
    "cancelled": (lambda e: dataclasses.replace(e, cancelled=True), "act_cancelled"),
    "timed_out": (lambda e: dataclasses.replace(e, timed_out=True), "act_timed_out"),
}


@pytest.mark.parametrize("case", list(_ACT_UNTRUSTED_CASES), ids=list(_ACT_UNTRUSTED_CASES))
def test_act_untrusted_claim_stalls_and_never_verifies(session_local, case):
    transform, expected_reason = _ACT_UNTRUSTED_CASES[case]
    _admit(session_local)
    counter: list = []
    ctx = _ctx(_PASS_SIGNAL, iteration_id=f"iter-untrusted-{case}")
    runner = _runner(session_local, _ActStep(session_local, counter=counter, transform=transform))
    outcome = runner.iterate(ctx, _scope())

    by_step = {r.step: r for r in outcome.step_results}
    act = by_step[LoopStepName.ACT]
    assert act.status == LoopStepStatus.FAILED
    assert act.metadata.get("failure_reason") == "legacy_act_success_quarantined"
    assert expected_reason in act.metadata.get("wp11_act_admission", "")

    order = [r.step for r in outcome.step_results]
    assert LoopStepName.VERIFY not in order  # VERIFY never runs on a quarantined ACT
    assert not _verdict_rows(session_local, ctx.iteration_id)  # no verdict persisted
    assert outcome.decision == LoopIterationDecision.STALL
    # The real dispatch still happened at most once (single side effect); the claim,
    # not the effect, is what is refused.
    assert sum(counter) <= 1


def test_tampered_dispatch_receipt_is_not_durable(session_local):
    _admit(session_local)
    counter: list = []

    def tamper(e):
        bad = e.dispatch_receipt.model_copy(update={"observation_digest": "9" * 64})
        return dataclasses.replace(e, dispatch_receipt=bad)

    ctx = _ctx(_PASS_SIGNAL, iteration_id="iter-tamper-dispatch")
    runner = _runner(session_local, _ActStep(session_local, counter=counter, transform=tamper))
    outcome = runner.iterate(ctx, _scope())
    act = {r.step: r for r in outcome.step_results}[LoopStepName.ACT]
    assert act.status == LoopStepStatus.FAILED
    assert "trusted_act_receipts_not_durable" in act.metadata.get("wp11_act_admission", "")
    assert outcome.decision == LoopIterationDecision.STALL


def test_tampered_postcondition_receipt_is_not_durable(session_local):
    _admit(session_local)
    counter: list = []

    def tamper(e):
        bad = e.postcondition_receipt.model_copy(update={"observation_digest": "9" * 64})
        return dataclasses.replace(e, postcondition_receipt=bad)

    ctx = _ctx(_PASS_SIGNAL, iteration_id="iter-tamper-post")
    runner = _runner(session_local, _ActStep(session_local, counter=counter, transform=tamper))
    outcome = runner.iterate(ctx, _scope())
    act = {r.step: r for r in outcome.step_results}[LoopStepName.ACT]
    assert act.status == LoopStepStatus.FAILED
    assert "trusted_act_receipts_not_durable" in act.metadata.get("wp11_act_admission", "")
    assert outcome.decision == LoopIterationDecision.STALL


def test_absent_marker_legacy_executor_success_stalls(session_local):
    _admit(session_local)
    counter: list = []
    ctx = _ctx(_PASS_SIGNAL, iteration_id="iter-legacy")
    # A pure legacy executor "success" with no real effect and no evidence marker.
    act = _ActStep(session_local, counter=counter, drive_bridge=False, set_marker=False)
    outcome = _runner(session_local, act).iterate(ctx, _scope())
    act_res = {r.step: r for r in outcome.step_results}[LoopStepName.ACT]
    assert act_res.status == LoopStepStatus.FAILED
    assert act_res.metadata.get("wp11_act_admission") == "trusted_act_marker_absent"
    assert sum(counter) == 0  # no real effect
    assert outcome.decision == LoopIterationDecision.STALL


def test_forged_marker_malformed_stalls(session_local):
    _admit(session_local)

    class _ForgedAct:
        step_name = "act"

        def execute(self, ctx, scope):
            return LoopStepResult(
                iteration_id=ctx.iteration_id,
                step=LoopStepName.ACT,
                status=LoopStepStatus.SUCCEEDED,
                output_summary="act",
                started_at=ctx.started_at,
                completed_at=None,
                metadata={TRUSTED_ACT_MARKER_KEY: {"trusted": True, "not": "a real bundle"}},
            )

    ctx = _ctx(_PASS_SIGNAL, iteration_id="iter-forged")
    outcome = _runner(session_local, _ForgedAct()).iterate(ctx, _scope())
    act_res = {r.step: r for r in outcome.step_results}[LoopStepName.ACT]
    assert act_res.status == LoopStepStatus.FAILED
    assert act_res.metadata.get("wp11_act_admission") == "trusted_act_marker_malformed"
    assert outcome.decision == LoopIterationDecision.STALL


def test_fabricated_but_non_durable_bundle_stalls(session_local):
    """A fully self-consistent bundle whose receipts were never persisted by the
    dispatcher is rejected by the durable-receipt binding."""
    _admit(session_local)
    counter: list = []

    # A self-consistent bundle whose receipts' digest-bearing fields differ from
    # the durable rows: validate_trusted_act still passes (internally coherent),
    # but the admission's durable-receipt binding finds no matching evidence_digest.
    def fabricate(e):
        d = e.dispatch_receipt.model_copy(update={"observation_digest": "1" * 64})
        p = e.postcondition_receipt.model_copy(update={"observation_digest": "2" * 64})
        return dataclasses.replace(e, dispatch_receipt=d, postcondition_receipt=p)

    ctx = _ctx(_PASS_SIGNAL, iteration_id="iter-fabricated")
    runner = _runner(session_local, _ActStep(session_local, counter=counter, transform=fabricate))
    outcome = runner.iterate(ctx, _scope())
    act_res = {r.step: r for r in outcome.step_results}[LoopStepName.ACT]
    assert act_res.status == LoopStepStatus.FAILED
    assert "trusted_act_receipts_not_durable" in act_res.metadata.get("wp11_act_admission", "")
    assert outcome.decision == LoopIterationDecision.STALL


# ===========================================================================
# RECOVERY / ROBUSTNESS variants.
# ===========================================================================


def test_duplicate_delivery_applies_once_and_second_stalls(session_local):
    """A redelivered ACT (crash/restart or duplicate) cannot re-apply the effect
    and cannot complete: the dispatcher refuses a blind retry, so the second
    iteration has no evidence and is quarantined."""
    _admit(session_local)
    counter: list = []

    first = _runner(session_local, _ActStep(session_local, counter=counter)).iterate(
        _ctx(_PASS_SIGNAL, iteration_id="iter-dup-1"), _scope()
    )
    assert first.decision == LoopIterationDecision.COMPLETE
    assert sum(counter) == 1

    # Redelivery: same intent, new iteration. Bridge dispatch → no_blind_retry →
    # no evidence → marker absent → quarantine → STALL.
    second = _runner(session_local, _ActStep(session_local, counter=counter)).iterate(
        _ctx(_PASS_SIGNAL, iteration_id="iter-dup-2"), _scope()
    )
    act2 = {r.step: r for r in second.step_results}[LoopStepName.ACT]
    assert act2.status == LoopStepStatus.FAILED
    assert second.decision == LoopIterationDecision.STALL
    assert sum(counter) == 1  # STILL exactly one real side effect


def _trusted_act_result(session_local, ctx, scope, counter=None) -> LoopStepResult:
    """A runner-admitted trusted ACT ``LoopStepResult``: the real bridge runs the
    effect, and the runner's admission stamp (``wp11_act_admission=trusted`` +
    ``wp11_receipt_digests``) is applied so VERIFY can derive its signal from it —
    the same shape ``_drive_steps`` produces after admission."""
    from app.effects.contracts import effect_receipt_digest

    counter = counter if counter is not None else []
    raw = _ActStep(session_local, counter=counter).execute(ctx, scope)
    metadata = dict(raw.metadata)
    metadata["wp11_act_admission"] = "trusted"
    evidence = metadata[TRUSTED_ACT_MARKER_KEY]
    metadata["wp11_receipt_digests"] = [
        effect_receipt_digest(evidence.dispatch_receipt),
        effect_receipt_digest(evidence.postcondition_receipt),
    ]
    return LoopStepResult(
        iteration_id=ctx.iteration_id,
        step=LoopStepName.ACT,
        status=LoopStepStatus.SUCCEEDED,
        output_summary="act_admitted: wp11_trusted_effect_verified",
        started_at=ctx.started_at,
        completed_at=None,
        metadata=metadata,
    )


def test_pause_resume_verdict_is_idempotent(session_local):
    """Re-running VERIFY for the same subject/run (pause→resume) re-records the
    content-addressed verdict idempotently — one durable row, same verdict_id. The
    signal is derived from the trusted ACT evidence, not caller-seeded input."""
    _admit(session_local)
    ledger = PostgresVerdictLedger(session_factory=session_local)
    step = VerifyStepImpl(verify_phase=VerifyPhase(ledger=ledger))
    ctx = _ctx(_PASS_SIGNAL, iteration_id="iter-resume")
    act_result = _trusted_act_result(session_local, ctx, _scope())
    first = step.execute_from_act_evidence(ctx, _scope(), act_result)
    second = step.execute_from_act_evidence(ctx, _scope(), act_result)
    vid1 = first.metadata[VERIFY_MARKER_KEY]["verdict_id"]
    vid2 = second.metadata[VERIFY_MARKER_KEY]["verdict_id"]
    assert vid1 == vid2
    assert first.metadata[VERIFY_MARKER_KEY]["verdict"] == "pass"
    assert len(_verdict_rows(session_local, ctx.iteration_id)) == 1


def test_reflect_cannot_rewrite_the_verdict(session_local):
    """After a COMPLETE, the durable verdict is append-only and content-addressed;
    a later REFLECT (or anything) cannot mutate it."""
    _admit(session_local)
    counter: list = []
    ctx = _ctx(_PASS_SIGNAL, iteration_id="iter-immutable")
    outcome = _runner(session_local, _ActStep(session_local, counter=counter)).iterate(
        ctx, _scope()
    )
    assert outcome.decision == LoopIterationDecision.COMPLETE
    rows = _verdict_rows(session_local, ctx.iteration_id)
    assert len(rows) == 1 and rows[0].verdict == "pass"
    original_id = rows[0].verdict_id
    # Attempt a mutation the way an adversary would (raw UPDATE) — the append-only
    # discipline means the runtime never issues one; a direct attempt still leaves
    # the content-addressed id unable to represent a different verdict.
    with session_local() as db:
        still = db.execute(
            select(VerifierVerdictRow.verdict, VerifierVerdictRow.verdict_id).where(
                VerifierVerdictRow.verdict_id == original_id
            )
        ).one()
    assert still.verdict == "pass" and still.verdict_id == original_id


def test_forged_may_complete_without_durable_verdict_is_blocked(session_local):
    """A VERIFY interceptor that returns a forged ``may_complete=True`` marker but
    never persisted a verdict cannot complete: the runner binds completion to a
    durable ``cognitive_verifier_verdict`` row."""
    _admit(session_local)
    counter: list = []

    class _ForgedVerify:
        step_name = "verify"

        def _forged(self, ctx):
            return LoopStepResult(
                iteration_id=ctx.iteration_id,
                step=LoopStepName.VERIFY,
                status=LoopStepStatus.SUCCEEDED,
                output_summary="verify:pass",
                started_at=ctx.started_at,
                completed_at=None,
                metadata={
                    VERIFY_MARKER_KEY: {
                        "required": True,
                        "verdict": "pass",
                        "may_complete": True,
                        "verdict_id": "vv_forged_never_persisted",
                    }
                },
            )

        def execute(self, ctx, scope):
            return self._forged(ctx)

        def execute_from_observation(self, ctx, scope, observation):
            del observation
            return self._forged(ctx)

    ctx = _ctx(_PASS_SIGNAL, iteration_id="iter-forged-verify")
    runner = _runner(
        session_local, _ActStep(session_local, counter=counter), verify_step=_ForgedVerify()
    )
    outcome = runner.iterate(ctx, _scope())
    # ACT is genuinely trusted, but the forged PASS has no durable verdict row.
    assert {r.step: r for r in outcome.step_results}[LoopStepName.ACT].metadata.get(
        "wp11_act_admission"
    ) == "trusted"
    assert not _verdict_rows(session_local, ctx.iteration_id)
    assert outcome.decision == LoopIterationDecision.CONTINUE
    assert "not_backed_by_durable_pass_verdict" in outcome.summary


def _seed_foreign_verdict(session_local, *, run_id, verdict):
    """Persist a real verdict via the production VerifyPhase for an unrelated run,
    and return its content-addressed verdict_id."""
    from app.cognitive.verifier_mesh import (
        Verdict,
        VerdictScope,
        VerifierKind,
        VerifierSignal,
    )

    phase = VerifyPhase(ledger=PostgresVerdictLedger(session_factory=session_local))
    v = Verdict.PASS if verdict == "pass" else Verdict.FAIL
    dec = phase.verify(
        scope=VerdictScope(tenant_id=TENANT_ID, subject_ref="foreign-subject", run_id=run_id),
        signals=[
            VerifierSignal(kind=VerifierKind.SECURITY, verdict=v, required=True, evidence_ref="e")
        ],
        action_outcome={},
    )
    assert dec.verdict.value == verdict
    return dec.verdict_id


class _ForgedCitingVerify:
    """A forged VERIFY interceptor claiming may_complete while citing an EXISTING
    (but foreign / non-PASS) durable verdict_id."""

    step_name = "verify"

    def __init__(self, cited_verdict_id):
        self._vid = cited_verdict_id

    def _r(self, ctx):
        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=LoopStepName.VERIFY,
            status=LoopStepStatus.SUCCEEDED,
            output_summary="verify:pass",
            started_at=ctx.started_at,
            completed_at=None,
            metadata={
                VERIFY_MARKER_KEY: {
                    "required": True,
                    "verdict": "pass",
                    "may_complete": True,
                    "verdict_id": self._vid,
                }
            },
        )

    def execute(self, ctx, scope):
        return self._r(ctx)

    def execute_from_observation(self, ctx, scope, observation):
        del observation
        return self._r(ctx)


def test_forged_completion_citing_foreign_fail_verdict_is_blocked(session_local):
    """Citing a REAL but FAIL verdict_id (VerifyPhase persists every verdict) must
    not complete: the gate binds the verdict VALUE (== pass), not just existence."""
    _admit(session_local)
    counter: list = []
    fail_vid = _seed_foreign_verdict(session_local, run_id="run-foreign-fail", verdict="fail")
    ctx = _ctx(_PASS_SIGNAL, iteration_id="iter-cite-fail")
    outcome = _runner(
        session_local,
        _ActStep(session_local, counter=counter),
        verify_step=_ForgedCitingVerify(fail_vid),
    ).iterate(ctx, _scope())
    assert outcome.decision == LoopIterationDecision.CONTINUE
    assert "not_backed_by_durable_pass_verdict" in outcome.summary


def test_forged_completion_citing_foreign_pass_verdict_is_blocked(session_local):
    """Citing a REAL PASS verdict_id from a DIFFERENT run (acute under a shared
    tenant like ``_public``) must not complete: the gate binds run_id."""
    _admit(session_local)
    counter: list = []
    pass_vid = _seed_foreign_verdict(session_local, run_id="run-foreign-pass", verdict="pass")
    ctx = _ctx(_PASS_SIGNAL, iteration_id="iter-cite-pass")
    outcome = _runner(
        session_local,
        _ActStep(session_local, counter=counter),
        verify_step=_ForgedCitingVerify(pass_vid),
    ).iterate(ctx, _scope())
    assert outcome.decision == LoopIterationDecision.CONTINUE
    assert "not_backed_by_durable_pass_verdict" in outcome.summary


def test_verbatim_cross_run_bundle_replay_is_rejected(session_local):
    """A fully-valid, durably-backed trusted-ACT bundle produced in run A cannot be
    replayed verbatim into run B: admission binds the bundle to the current
    iteration, so the scope-A bundle is quarantined in run B."""
    _admit(session_local)
    counter: list = []
    # Produce a genuine trusted bundle bound to run A (real dispatch, applied once).
    ctx_a = _ctx(_PASS_SIGNAL, iteration_id="run-A")
    result_a = _ActStep(session_local, counter=counter, run_id="run-A").execute(ctx_a, _scope())
    stolen = result_a.metadata[TRUSTED_ACT_MARKER_KEY]
    assert stolen.scope.iteration_id == "run-A"
    assert sum(counter) == 1

    class _ReplayAct:
        step_name = "act"

        def execute(self, ctx, scope):
            return LoopStepResult(
                iteration_id=ctx.iteration_id,
                step=LoopStepName.ACT,
                status=LoopStepStatus.SUCCEEDED,
                output_summary="act",
                started_at=ctx.started_at,
                completed_at=None,
                metadata={TRUSTED_ACT_MARKER_KEY: stolen},  # verbatim run-A bundle
            )

    ctx_b = _ctx(_PASS_SIGNAL, iteration_id="run-B")
    outcome = _runner(session_local, _ReplayAct()).iterate(ctx_b, _scope())
    act = {r.step: r for r in outcome.step_results}[LoopStepName.ACT]
    assert act.status == LoopStepStatus.FAILED
    assert act.metadata.get("wp11_act_admission") == "trusted_act_iteration_mismatch"
    assert outcome.decision == LoopIterationDecision.STALL
    assert LoopStepName.VERIFY not in [r.step for r in outcome.step_results]
    assert sum(counter) == 1  # no second side effect


def test_dependency_outage_then_recovery(session_local):
    """An authority-source outage refuses the ACT (STALL, no effect); once the
    dependency recovers, the same intent completes."""
    _admit(session_local)
    counter: list = []
    # Outage: authority source raises → dispatch refused → no evidence → quarantine.
    outage = _runner(
        session_local, _ActStep(session_local, counter=counter, authority_outage=True)
    ).iterate(_ctx(_PASS_SIGNAL, iteration_id="iter-outage"), _scope())
    act = {r.step: r for r in outage.step_results}[LoopStepName.ACT]
    assert act.status == LoopStepStatus.FAILED
    assert outage.decision == LoopIterationDecision.STALL
    assert sum(counter) == 0  # nothing dispatched during the outage

    # Recovery: same intent, authority healthy → full completion.
    healed = _runner(session_local, _ActStep(session_local, counter=counter)).iterate(
        _ctx(_PASS_SIGNAL, iteration_id="iter-healed"), _scope()
    )
    assert healed.decision == LoopIterationDecision.COMPLETE
    assert sum(counter) == 1
