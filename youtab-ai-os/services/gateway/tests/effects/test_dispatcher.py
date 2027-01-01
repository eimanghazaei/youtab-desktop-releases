from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from app.db.database import Base
from app.db.kill_switch_models import KILL_SWITCH_ROW_ID, PlatformKillSwitch
from app.db.model_registry import register_all_models
from app.effects.contracts import EffectReceipt, effect_receipt_digest
from app.effects.db_models import EffectAttemptRow, EffectIntentRow, EffectReceiptRow
from app.effects.dispatcher import (
    AdapterDispatchObservation,
    EffectDispatcher,
    EffectDispatchRefused,
    FreshEffectAuthority,
)
from app.security.effect_kill_switch import EffectKillSwitchRefused, EffectKillSwitchSnapshot
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

NOW = datetime(2026, 8, 19, 10, 0, tzinfo=UTC)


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
        db.add(_intent())
        db.commit()
    return factory


def _intent() -> EffectIntentRow:
    return EffectIntentRow(
        id="intent-001",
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


def _authority(**changes) -> FreshEffectAuthority:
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

    def __init__(
        self,
        *,
        fail_on: int | None = None,
        mismatch: bool = False,
        stale: bool = False,
        digest_mismatch: bool = False,
    ):
        self.calls = 0
        self.fail_on = fail_on
        self.mismatch = mismatch
        self.stale = stale
        self.digest_mismatch = digest_mismatch

    def read_fresh_authority(self, db, *, intent, checked_at):
        del db, checked_at
        self.calls += 1
        if self.calls == self.fail_on:
            raise RuntimeError("authority database unavailable")
        return _authority(
            tenant_id="tenant-other" if self.mismatch else "tenant-001",
            checked_at=NOW - timedelta(seconds=6) if self.stale else NOW,
            intent_digest="9" * 64 if self.digest_mismatch else intent.intent_digest,
        )


class Adapter:
    adapter_id = "adapter-001"
    adapter_version = "1.0"
    max_call_seconds = 5

    def __init__(self, outcome: str = "applied", *, raises: BaseException | None = None):
        self.outcome = outcome
        self.raises = raises
        self.calls = 0

    def dispatch(self, intent, *, deadline):
        del intent, deadline
        self.calls += 1
        if self.raises is not None:
            raise self.raises
        return AdapterDispatchObservation(
            outcome=self.outcome,
            observation_digest="5" * 64,
            provider_operation_ref_digest="7" * 64,
            provider_receipt_digest="6" * 64,
        )


class InlineTestCallRunner:
    runner_id = "inline-test-call-runner"
    runner_version = "1.0"

    def require_ready(self, adapter):
        assert adapter.max_call_seconds <= 30

    def invoke(self, adapter, intent, *, deadline):
        return adapter.dispatch(intent, deadline=deadline)


def _dispatcher(sessions, authority, adapter, *, runner=None) -> EffectDispatcher:
    return EffectDispatcher(
        session_factory=sessions,
        authority_source=authority,
        adapters={("outbound-message", "message-v1", "1.0", "adapter-001", "1.0"): adapter},
        call_runner=runner or InlineTestCallRunner(),
    )


def _dispatch(dispatcher: EffectDispatcher):
    return dispatcher.dispatch(
        tenant_id="tenant-001",
        intent_id="intent-001",
        worker_id="worker-001",
    )


def test_applied_is_durable_but_never_independently_verified(sessions) -> None:
    authority = Authority()
    adapter = Adapter()
    result = _dispatch(_dispatcher(sessions, authority, adapter))

    assert result.outcome == "applied"
    assert result.externalization_attempted is True
    assert result.independently_verified is False
    assert authority.calls == 2
    assert adapter.calls == 1
    with sessions() as db:
        attempt = db.scalar(select(EffectAttemptRow))
        receipt = db.scalar(select(EffectReceiptRow))
        assert attempt is not None and attempt.state == "closed"
        assert attempt.dispatch_started_at is not None
        assert receipt is not None and receipt.outcome == "applied"
        assert receipt.provider_operation_ref is None
        assert receipt.provider_operation_ref_digest == "7" * 64
        assert receipt.provider_receipt_digest == "6" * 64
        assert receipt.observation_digest == "5" * 64
        observed_at = receipt.observed_at
        if observed_at.tzinfo is None:
            observed_at = observed_at.replace(tzinfo=UTC)
        reconstructed = EffectReceipt(
            receipt_id=receipt.id,
            intent_id=receipt.intent_id,
            tenant_id=receipt.tenant_id,
            principal_user_id="user-001",
            intent_digest="4" * 64,
            attempt_number=attempt.attempt_number,
            receipt_number=receipt.receipt_number,
            receipt_kind=receipt.receipt_kind,
            outcome=receipt.outcome,
            adapter_id=receipt.adapter_name,
            adapter_version=receipt.adapter_version,
            provider_effect_ref_digest=receipt.provider_operation_ref_digest,
            provider_receipt_digest=receipt.provider_receipt_digest,
            observation_digest=receipt.observation_digest,
            observed_at=observed_at,
        )
        assert effect_receipt_digest(reconstructed) == receipt.evidence_digest
        assert effect_receipt_digest(
            reconstructed.model_copy(update={"provider_receipt_digest": "8" * 64})
        ) != effect_receipt_digest(reconstructed)


def test_no_adapter_and_no_authority_source_fail_closed_before_claim(sessions) -> None:
    dispatcher = EffectDispatcher(session_factory=sessions)
    with pytest.raises(EffectDispatchRefused, match="adapter_not_registered"):
        _dispatch(dispatcher)
    with sessions() as db:
        assert db.scalar(select(EffectAttemptRow)) is None


def test_registered_adapter_without_enforcing_runner_fails_before_claim(sessions) -> None:
    adapter = Adapter()
    dispatcher = EffectDispatcher(
        session_factory=sessions,
        authority_source=Authority(),
        adapters={("outbound-message", "message-v1", "1.0", "adapter-001", "1.0"): adapter},
    )
    with pytest.raises(EffectDispatchRefused, match="call_runner_unavailable"):
        _dispatch(dispatcher)
    assert adapter.calls == 0
    with sessions() as db:
        assert db.scalar(select(EffectAttemptRow)) is None


def test_authority_mismatch_makes_zero_adapter_calls(sessions) -> None:
    authority = Authority(mismatch=True)
    adapter = Adapter()
    with pytest.raises(EffectDispatchRefused, match="authority_mismatch"):
        _dispatch(_dispatcher(sessions, authority, adapter))
    assert adapter.calls == 0


def test_authority_for_another_intent_digest_makes_zero_adapter_calls(sessions) -> None:
    authority = Authority(digest_mismatch=True)
    adapter = Adapter()
    with pytest.raises(EffectDispatchRefused, match="authority_mismatch"):
        _dispatch(_dispatcher(sessions, authority, adapter))
    assert adapter.calls == 0


def test_stale_authority_snapshot_makes_zero_adapter_calls(sessions) -> None:
    authority = Authority(stale=True)
    adapter = Adapter()
    with pytest.raises(EffectDispatchRefused, match="authority_expired_or_future"):
        _dispatch(_dispatcher(sessions, authority, adapter))
    assert adapter.calls == 0


def test_existing_attempt_refuses_blind_retry(sessions) -> None:
    authority = Authority()
    adapter = Adapter("unknown")
    dispatcher = _dispatcher(sessions, authority, adapter)
    first = _dispatch(dispatcher)
    assert first.outcome == "unknown"
    with pytest.raises(EffectDispatchRefused, match="no_blind_retry"):
        _dispatch(dispatcher)
    assert adapter.calls == 1


def test_authority_database_failure_after_watermark_never_calls_adapter(sessions) -> None:
    authority = Authority(fail_on=2)
    adapter = Adapter()
    dispatcher = _dispatcher(sessions, authority, adapter)
    with pytest.raises(RuntimeError, match="authority database unavailable"):
        _dispatch(dispatcher)
    assert adapter.calls == 0
    with sessions() as db:
        attempt = db.scalar(select(EffectAttemptRow))
        assert attempt is not None and attempt.state == "dispatching"
        assert attempt.dispatch_started_at is not None


def test_second_kill_switch_database_failure_retains_watermark_and_raises(
    sessions, monkeypatch
) -> None:
    calls = 0

    def gate(_db):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise EffectKillSwitchRefused("kill_switch_state_unavailable")
        return EffectKillSwitchSnapshot(version=9)

    monkeypatch.setattr("app.effects.dispatcher.require_effect_execution_enabled", gate)
    authority = Authority()
    adapter = Adapter()
    with pytest.raises(EffectKillSwitchRefused, match="kill_switch_state_unavailable"):
        _dispatch(_dispatcher(sessions, authority, adapter))
    assert adapter.calls == 0
    with sessions() as db:
        attempt = db.scalar(select(EffectAttemptRow))
        assert attempt is not None and attempt.state == "dispatching"


def test_late_runner_result_is_indeterminate_not_closed(sessions, monkeypatch) -> None:
    clock = type("Clock", (), {"now": NOW})()
    monkeypatch.setattr("app.effects.dispatcher._now", lambda: clock.now)

    class LateRunner(InlineTestCallRunner):
        def invoke(self, adapter, intent, *, deadline):
            result = super().invoke(adapter, intent, deadline=deadline)
            clock.now = deadline + timedelta(seconds=1)
            return result

    adapter = Adapter()
    result = _dispatch(_dispatcher(sessions, Authority(), adapter, runner=LateRunner()))
    assert result.outcome == "unknown"
    assert result.reason_code == "adapter_returned_after_deadline"
    with sessions() as db:
        attempt = db.scalar(select(EffectAttemptRow))
        assert attempt is not None and attempt.state == "unknown"


def test_signal_is_reraised_and_attempt_remains_indeterminate(sessions) -> None:
    authority = Authority()
    adapter = Adapter(raises=KeyboardInterrupt())
    dispatcher = _dispatcher(sessions, authority, adapter)
    with pytest.raises(KeyboardInterrupt):
        _dispatch(dispatcher)
    with sessions() as db:
        attempt = db.scalar(select(EffectAttemptRow))
        receipt = db.scalar(select(EffectReceiptRow))
        assert attempt is not None and attempt.state == "unknown"
        assert receipt is not None and receipt.outcome == "unknown"


def test_expired_watermark_is_indeterminate_without_adapter_call(sessions, monkeypatch) -> None:
    authority = Authority(fail_on=2)
    adapter = Adapter()
    dispatcher = _dispatcher(sessions, authority, adapter)
    with pytest.raises(RuntimeError):
        _dispatch(dispatcher)
    monkeypatch.setattr("app.effects.dispatcher._now", lambda: NOW + timedelta(minutes=2))

    assert dispatcher.mark_expired_dispatches_unknown(tenant_id="tenant-001") == 1
    assert adapter.calls == 0
    with sessions() as db:
        attempt = db.scalar(select(EffectAttemptRow))
        receipt = db.scalar(select(EffectReceiptRow))
        assert attempt is not None and attempt.state == "unknown"
        assert receipt is not None
        assert receipt.receipt_kind == "indeterminate_classification"
