"""Scope B — Cognitive Loop ↔ verified-effect bridge (logic matrix).

Drives the REAL :class:`EffectDispatcher` and reconstructs the durable receipts,
runs an INDEPENDENT postcondition verifier, and checks the trusted-ACT verdict.
The durable store here is the same in-memory StaticPool harness the dispatcher's
own suite uses (``tests/effects/test_dispatcher.py``): it exercises the real
dispatch → receipt → attempt watermark path without re-proving the admission
FK graph, which is proven separately and, end to end, on real PostgreSQL in
``test_wp11_effect_bridge_pg.py``.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from app.cognitive.loop.wp11_act_evidence import ActScope, validate_trusted_act
from app.cognitive.loop.wp11_effect_bridge import (
    ActEffectBridge,
    DurableStatePostconditionVerifier,
    EffectBridgeError,
    reconstruct_receipt,
)
from app.db.database import Base
from app.db.kill_switch_models import KILL_SWITCH_ROW_ID, PlatformKillSwitch
from app.db.model_registry import register_all_models
from app.effects.db_models import EffectAttemptRow, EffectIntentRow, EffectReceiptRow
from app.effects.dispatcher import (
    AdapterDispatchObservation,
    EffectDispatcher,
    FreshEffectAuthority,
)
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

NOW = datetime(2026, 8, 19, 10, 0, tzinfo=UTC)
ADAPTER_KEY = ("outbound-message", "message-v1", "1.0", "adapter-001", "1.0")
VERIFIER_ID = "postcondition-verifier-001"


@pytest.fixture
def sessions(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    register_all_models()
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr("app.effects.dispatcher._now", lambda: NOW)
    with factory() as db:
        db.add(PlatformKillSwitch(id=KILL_SWITCH_ROW_ID, armed=False, version=9))
        db.commit()
    return factory


def _intent(intent_id: str) -> EffectIntentRow:
    return EffectIntentRow(
        id=intent_id,
        tenant_id="tenant-001",
        principal_user_id="user-001",
        actor_kind="agent",
        actor_id="agent-001",
        agent_id="agent-001",
        agent_goal_run_id=None,
        delegation_lease_id="lease-001",
        delegation_epoch="delegation-v1",
        operation_key="message.send",
        operation_version="operation-v1",
        effect_kind="outbound-message",
        schema_id="message-v1",
        schema_version="1.0",
        resource_ref="resource-001",
        resource_version="resource-v1",
        arguments_ref="arguments-001",
        arguments_digest="1" * 64,
        capability="send-message",
        delegation_authority_epoch="authority-v1",
        policy_epoch="policy-v1",
        adapter_id="adapter-001",
        adapter_version="1.0",
        credential_scope_ref="credential-scope-001",
        credential_version="credential-v1",
        risk="low",
        budget_microunits=100,
        preconditions_ref="preconditions-001",
        preconditions_digest="2" * 64,
        postconditions_ref="postconditions-001",
        postconditions_digest="3" * 64,
        reversibility="reversible",
        approval_required=True,
        approval_checkpoint_id=None,
        approval_decision_id=None,
        approval_decision_kind=None,
        approval_reviewer_user_id="reviewer-002",
        approval_effect_digest="4" * 64,
        approval_policy_epoch="policy-v1",
        approval_delegation_authority_epoch="authority-v1",
        approval_reviewer_authority_epoch="reviewer-authority-v1",
        authorization_kind="human_review",
        authorization_actor_id="reviewer-002",
        machine_authority_id="not-applicable",
        machine_authority_version="not-applicable",
        approval_expires_at=NOW + timedelta(hours=1),
        approval_request_id="approval-request-001",
        approval_consumption_id="approval-consumption-001",
        idempotency_key="test-idem-1",
        intent_digest="4" * 64,
        max_attempts=1,
        created_at=NOW - timedelta(minutes=1),
    )


def _authority(intent_id: str, **changes) -> FreshEffectAuthority:
    values = {
        "tenant_id": "tenant-001",
        "principal_user_id": "user-001",
        "actor_kind": "agent",
        "actor_id": "agent-001",
        "delegation_lease_id": "lease-001",
        "delegation_epoch": "delegation-v1",
        "operation_key": "message.send",
        "operation_version": "operation-v1",
        "delegation_authority_epoch": "authority-v1",
        "policy_epoch": "policy-v1",
        "capability": "send-message",
        "adapter_id": "adapter-001",
        "adapter_version": "1.0",
        "credential_scope_ref": "credential-scope-001",
        "credential_version": "credential-v1",
        "resource_version": "resource-v1",
        "intent_digest": "4" * 64,
        "checked_at": NOW,
        "expires_at": NOW + timedelta(minutes=1),
        "source_id": "authority-source-001",
        "source_version": "1.0",
    }
    values.update(changes)
    return FreshEffectAuthority(**values)


class Authority:
    source_id = "authority-source-001"
    source_version = "1.0"

    def read_fresh_authority(self, db, *, intent, checked_at):
        del db, checked_at
        return _authority(intent.id, intent_digest=intent.intent_digest)


class Adapter:
    adapter_id = "adapter-001"
    adapter_version = "1.0"
    max_call_seconds = 5

    def __init__(self, outcome: str = "applied"):
        self.outcome = outcome

    def dispatch(self, intent, *, deadline):
        del intent, deadline
        return AdapterDispatchObservation(
            outcome=self.outcome,
            observation_digest="5" * 64,
            provider_operation_ref_digest="7" * 64,
            provider_receipt_digest="6" * 64,
        )


class InlineRunner:
    runner_id = "inline-test-call-runner"
    runner_version = "1.0"

    def require_ready(self, adapter):
        assert adapter.max_call_seconds <= 30

    def invoke(self, adapter, intent, *, deadline):
        return adapter.dispatch(intent, deadline=deadline)


def _new_intent(sessions) -> str:
    intent_id = f"intent-{uuid.uuid4().hex[:12]}"
    with sessions() as db:
        db.add(_intent(intent_id))
        db.commit()
    return intent_id


def _bridge(sessions, *, outcome="applied", verifier_id=VERIFIER_ID):
    dispatcher = EffectDispatcher(
        session_factory=sessions,
        authority_source=Authority(),
        adapters={ADAPTER_KEY: Adapter(outcome=outcome)},
        call_runner=InlineRunner(),
    )
    verifier = DurableStatePostconditionVerifier(verifier_id=verifier_id)
    return ActEffectBridge(dispatcher=dispatcher, verifier=verifier, session_factory=sessions)


def _scope(intent_id: str) -> ActScope:
    return ActScope(
        tenant_id="tenant-001",
        run_id="run-1",
        iteration_id="it-1",
        action_id="act-1",
        intent_id=intent_id,
        principal_user_id="user-001",
    )


def _run(bridge, intent_id, **over):
    kwargs = {
        "scope": _scope(intent_id),
        "worker_id": "worker-001",
        "requested_capability": "send-message",
        "authorized_capability": "send-message",
        "policy_epoch": "policy-v1",
        "authority_fence_id": "fence-1",
    }
    kwargs.update(over)
    return bridge.dispatch_and_verify(**kwargs)


# ---------------------------------------------------------------------------
# Happy path — a real applied effect independently verified is TRUSTED.
# ---------------------------------------------------------------------------


def test_applied_effect_is_trusted_with_durable_receipts(sessions):
    intent_id = _new_intent(sessions)
    result = _run(_bridge(sessions), intent_id)
    assert result.trusted, result.verdict.reason
    assert result.verdict.reason == "trusted_act_verified"
    assert len(result.verdict.receipt_digests) == 2
    with sessions() as db:
        rows = (
            db.execute(select(EffectReceiptRow).where(EffectReceiptRow.intent_id == intent_id))
            .scalars()
            .all()
        )
    kinds = sorted(r.receipt_kind for r in rows)
    assert kinds == ["dispatch_result", "postcondition"]
    post = next(r for r in rows if r.receipt_kind == "postcondition")
    assert post.verifier_name == VERIFIER_ID and post.outcome == "verified"


# ---------------------------------------------------------------------------
# Fail-closed cases.
# ---------------------------------------------------------------------------


def test_not_applied_effect_is_untrusted_and_writes_no_postcondition(sessions):
    intent_id = _new_intent(sessions)
    result = _run(_bridge(sessions, outcome="not_applied"), intent_id)
    assert not result.trusted
    assert result.verdict.reason.startswith("dispatch_not_applied") or (
        result.verdict.reason == "postcondition_receipt_missing"
    )
    with sessions() as db:
        rows = (
            db.execute(select(EffectReceiptRow).where(EffectReceiptRow.intent_id == intent_id))
            .scalars()
            .all()
        )
    assert all(r.receipt_kind != "postcondition" for r in rows)


def test_non_independent_verifier_is_refused(sessions):
    intent_id = _new_intent(sessions)
    bridge = _bridge(sessions, verifier_id="adapter-001")  # == adapter → not independent
    with pytest.raises(EffectBridgeError, match="not_independent"):
        _run(bridge, intent_id)


def test_verifier_equal_to_principal_is_refused(sessions):
    intent_id = _new_intent(sessions)
    bridge = _bridge(sessions, verifier_id="user-001")  # == principal → not independent
    with pytest.raises(EffectBridgeError, match="not_independent"):
        _run(bridge, intent_id)


def test_capability_escalation_is_untrusted(sessions):
    intent_id = _new_intent(sessions)
    result = _run(_bridge(sessions), intent_id, requested_capability="admin")
    assert not result.trusted and result.verdict.reason == "capability_escalation"


def test_missing_authority_fence_is_untrusted(sessions):
    intent_id = _new_intent(sessions)
    result = _run(_bridge(sessions), intent_id, authority_fence_id="")
    assert not result.trusted and result.verdict.reason == "authority_fence_missing"


def test_missing_policy_epoch_is_untrusted(sessions):
    intent_id = _new_intent(sessions)
    result = _run(_bridge(sessions), intent_id, policy_epoch="")
    assert not result.trusted and result.verdict.reason == "policy_epoch_missing"


def test_tampered_dispatch_receipt_fails_closed(sessions):
    intent_id = _new_intent(sessions)
    _run(_bridge(sessions), intent_id)
    with sessions() as db:
        row = db.execute(
            select(EffectReceiptRow).where(
                EffectReceiptRow.intent_id == intent_id,
                EffectReceiptRow.receipt_kind == "dispatch_result",
            )
        ).scalar_one()
        attempt = db.execute(
            select(EffectAttemptRow).where(EffectAttemptRow.id == row.attempt_id)
        ).scalar_one()
        row.outcome = "not_applied"  # tamper: body no longer matches evidence_digest
        db.flush()
        with pytest.raises(EffectBridgeError, match="tampered"):
            reconstruct_receipt(
                row,
                principal_user_id="user-001",
                intent_digest="4" * 64,
                attempt_number=int(attempt.attempt_number),
            )
        db.rollback()


def test_second_dispatch_is_idempotent_not_double_applied(sessions):
    # The dispatcher refuses a blind retry; the bridge surfaces that as a
    # fail-closed untrusted result, never a second applied effect.
    intent_id = _new_intent(sessions)
    bridge = _bridge(sessions)
    first = _run(bridge, intent_id)
    assert first.trusted
    second = _run(bridge, intent_id)
    assert not second.trusted
    with sessions() as db:
        dispatch_rows = (
            db.execute(
                select(EffectReceiptRow).where(
                    EffectReceiptRow.intent_id == intent_id,
                    EffectReceiptRow.receipt_kind == "dispatch_result",
                )
            )
            .scalars()
            .all()
        )
    assert len(dispatch_rows) == 1  # no duplicate side effect


def test_validation_is_deterministic(sessions):
    intent_id = _new_intent(sessions)
    first = _run(_bridge(sessions), intent_id)
    again = validate_trusted_act(first.evidence)
    assert (again.trusted, again.reason) == (first.trusted, first.verdict.reason)


# ---------------------------------------------------------------------------
# Scope C — runner two-path trusted-ACT admission (evaluate_act_admission).
# ---------------------------------------------------------------------------

import dataclasses  # noqa: E402

from app.cognitive.loop.wp11_act_admission import evaluate_act_admission  # noqa: E402
from app.cognitive.loop.wp11_act_evidence import TRUSTED_ACT_MARKER_KEY  # noqa: E402


def _durable_bundle(sessions):
    """Produce a real durable trusted bundle + open a session over the same store."""
    intent_id = _new_intent(sessions)
    result = _run(_bridge(sessions), intent_id)
    assert result.trusted
    return result.evidence


def test_admission_admits_trusted_durable_bundle(sessions):
    evidence = _durable_bundle(sessions)
    with sessions() as db:
        decision = evaluate_act_admission(db, {TRUSTED_ACT_MARKER_KEY: evidence})
    assert decision.admitted and decision.reason == "trusted_act_admitted"
    assert len(decision.receipt_digests) == 2


def test_admission_without_marker_is_legacy_quarantine(sessions):
    with sessions() as db:
        decision = evaluate_act_admission(db, {"execution": {"succeeded": True}})
    assert not decision.admitted and decision.reason == "trusted_act_marker_absent"


def test_admission_rejects_malformed_marker(sessions):
    with sessions() as db:
        decision = evaluate_act_admission(db, {TRUSTED_ACT_MARKER_KEY: {"trusted": True}})
    assert not decision.admitted and decision.reason == "trusted_act_marker_malformed"


def test_admission_rejects_boolean_trusted_shortcut(sessions):
    # A caller-supplied truthy flag must NOT admit anything.
    with sessions() as db:
        decision = evaluate_act_admission(db, {TRUSTED_ACT_MARKER_KEY: True})
    assert not decision.admitted


def test_admission_rejects_untrusted_bundle(sessions):
    evidence = _durable_bundle(sessions)
    # Capability escalation makes validate_trusted_act fail.
    escalated = dataclasses.replace(evidence, requested_capability="admin")
    with sessions() as db:
        decision = evaluate_act_admission(db, {TRUSTED_ACT_MARKER_KEY: escalated})
    assert not decision.admitted and decision.reason.startswith("trusted_act_invalid")


def test_admission_rejects_fabricated_bundle_not_durably_backed(sessions):
    # A self-consistent bundle that never went through the dispatcher: build a
    # durable bundle, then evaluate it against a DIFFERENT, empty store. The
    # receipts do not exist there, so admission fails closed.
    evidence = _durable_bundle(sessions)
    other = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(other)
    other_factory = sessionmaker(bind=other, expire_on_commit=False)
    with other_factory() as db:
        decision = evaluate_act_admission(db, {TRUSTED_ACT_MARKER_KEY: evidence})
    assert not decision.admitted and decision.reason == "trusted_act_receipts_not_durable"


# ---------------------------------------------------------------------------
# Scope D — durability / recovery / idempotency at the bridge surface.
# Scope G — adversarial: independence, cross-tenant replay, tamper, no-upgrade.
# (The dispatcher's own suite proves the low-level lease/watermark/kill-switch
#  durability; these target the bridge's postcondition + admission surface.)
# ---------------------------------------------------------------------------

from app.cognitive.loop.wp11_effect_bridge import (  # noqa: E402
    DurableStatePostconditionVerifier as _Verifier,
)
from app.effects.db_models import EffectAttemptRow as _AttemptRow  # noqa: E402


def _dispatch_and_load(sessions, *, outcome="applied"):
    """Drive a real dispatch and return (intent_id, dispatch EffectReceipt, attempt row)."""
    intent_id = _new_intent(sessions)
    bridge = _bridge(sessions, outcome=outcome)
    result = bridge.dispatch_and_verify(
        scope=_scope(intent_id),
        worker_id="worker-001",
        requested_capability="send-message",
        authorized_capability="send-message",
        policy_epoch="policy-v1",
        authority_fence_id="fence-1",
    )
    return intent_id, result


def test_D_postcondition_inconclusive_when_terminal_receipt_mismatch(sessions):
    # Recovery: an independent verifier must NOT upgrade to verified when the
    # durable attempt's terminal receipt does not match this dispatch receipt.
    intent_id = _new_intent(sessions)
    # Dispatch directly so we hold the attempt + dispatch receipt.
    dispatcher = EffectDispatcher(
        session_factory=sessions,
        authority_source=Authority(),
        adapters={ADAPTER_KEY: Adapter(outcome="applied")},
        call_runner=InlineRunner(),
    )
    res = dispatcher.dispatch(tenant_id="tenant-001", intent_id=intent_id, worker_id="worker-001")
    with sessions() as db:
        intent = db.get(EffectIntentRow, intent_id)
        attempt = db.execute(
            select(_AttemptRow).where(_AttemptRow.id == res.attempt_id)
        ).scalar_one()
        row = db.execute(
            select(EffectReceiptRow).where(EffectReceiptRow.id == res.receipt_id)
        ).scalar_one()
        dispatch_receipt = reconstruct_receipt(
            row,
            principal_user_id="user-001",
            intent_digest="4" * 64,
            attempt_number=int(attempt.attempt_number),
        )
        # Simulate a recovery inconsistency: terminal receipt points elsewhere.
        attempt.terminal_receipt_id = "some-other-receipt"
        db.flush()
        judgement = _Verifier(verifier_id=VERIFIER_ID).verify(
            db, intent=intent, attempt=attempt, dispatch_receipt=dispatch_receipt
        )
        db.rollback()
    assert judgement.outcome == "inconclusive"


def test_D_postcondition_rejected_on_durable_not_applied(sessions):
    intent_id = _new_intent(sessions)
    dispatcher = EffectDispatcher(
        session_factory=sessions,
        authority_source=Authority(),
        adapters={ADAPTER_KEY: Adapter(outcome="not_applied")},
        call_runner=InlineRunner(),
    )
    res = dispatcher.dispatch(tenant_id="tenant-001", intent_id=intent_id, worker_id="worker-001")
    with sessions() as db:
        intent = db.get(EffectIntentRow, intent_id)
        attempt = db.execute(
            select(_AttemptRow).where(_AttemptRow.id == res.attempt_id)
        ).scalar_one()
        row = db.execute(
            select(EffectReceiptRow).where(EffectReceiptRow.id == res.receipt_id)
        ).scalar_one()
        dispatch_receipt = reconstruct_receipt(
            row,
            principal_user_id="user-001",
            intent_digest="4" * 64,
            attempt_number=int(attempt.attempt_number),
        )
        judgement = _Verifier(verifier_id=VERIFIER_ID).verify(
            db, intent=intent, attempt=attempt, dispatch_receipt=dispatch_receipt
        )
    assert judgement.outcome == "rejected"


def test_G_cross_tenant_receipt_replay_is_untrusted(sessions):
    # Adversary replays a real trusted bundle under a DIFFERENT tenant scope.
    _intent_id, result = _dispatch_and_load(sessions)
    assert result.trusted
    replayed = dataclasses.replace(
        result.evidence,
        scope=dataclasses.replace(result.evidence.scope, tenant_id="tenant-attacker"),
    )
    assert not validate_trusted_act(replayed).trusted
    assert validate_trusted_act(replayed).reason == "scope_tenant_mismatch"


def test_G_tampered_postcondition_receipt_breaks_digest(sessions):
    # Mutating the persisted postcondition receipt body invalidates reconstruction.
    intent_id, result = _dispatch_and_load(sessions)
    assert result.trusted
    with sessions() as db:
        row = db.execute(
            select(EffectReceiptRow).where(
                EffectReceiptRow.intent_id == intent_id,
                EffectReceiptRow.receipt_kind == "postcondition",
            )
        ).scalar_one()
        attempt = db.execute(
            select(_AttemptRow).where(_AttemptRow.id == row.attempt_id)
        ).scalar_one()
        row.outcome = "rejected"  # tamper without recomputing evidence_digest
        db.flush()
        with pytest.raises(EffectBridgeError, match="tampered"):
            reconstruct_receipt(
                row,
                principal_user_id="user-001",
                intent_digest="4" * 64,
                attempt_number=int(attempt.attempt_number),
            )
        db.rollback()
