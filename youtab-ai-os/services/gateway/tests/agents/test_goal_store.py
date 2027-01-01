from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta

import pytest
from app.agents.goal_contracts import (
    BooleanPostcondition,
    BoundedExecutionPolicy,
    DelegationRequest,
    GoalContract,
    VerifierPolicy,
)
from app.agents.goal_db_models import (
    AgentGoalAttempt,
    AgentGoalCheckpoint,
    AgentGoalEvidence,
    AgentGoalIterationWork,
    AgentGoalQueueItem,
    AgentGoalRun,
)
from app.agents.goal_store import (
    GoalStoreRefused,
    checkpoint,
    claim_run,
    continuation_signing_keyring,
    create_or_get_run,
    finish,
    heartbeat,
    reap_expired_leases,
    record_iteration_observation,
    request_cancel,
    reserve_iteration_budget,
    validate_continuation_signing_config,
)
from app.agents.verification import (
    GoalVerificationStatus,
    VerificationEvidence,
    VerificationReason,
    VerificationResult,
)
from app.db.database import Base
from sqlalchemy import create_engine, event, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

NOW = datetime(2026, 8, 18, 12, 0, tzinfo=UTC)


def test_continuation_signing_has_no_jwt_or_random_fallback(monkeypatch) -> None:
    monkeypatch.delenv("AGENT_CONTINUATION_SIGNING_KEY", raising=False)
    monkeypatch.delenv("AGENT_CONTINUATION_SIGNING_KEY_VERSION", raising=False)
    monkeypatch.setenv("JWT_SECRET", "this-must-never-sign-agent-continuations")
    with pytest.raises(GoalStoreRefused, match="continuation_signing_key_unavailable"):
        validate_continuation_signing_config()


def test_continuation_key_rotation_is_versioned_and_old_keys_verify_only(monkeypatch) -> None:
    old_key = "old-dedicated-continuation-key-" + "a" * 32
    new_key = "new-dedicated-continuation-key-" + "b" * 32
    monkeypatch.setenv("AGENT_CONTINUATION_SIGNING_KEY", new_key)
    monkeypatch.setenv("AGENT_CONTINUATION_SIGNING_KEY_VERSION", "2")
    monkeypatch.setenv("AGENT_CONTINUATION_VERIFY_KEYS", '{"1":"' + old_key + '"}')
    keyring = continuation_signing_keyring()
    assert keyring.current_version == 2
    assert keyring.current_key == new_key.encode()
    assert keyring.keys[1] == old_key.encode()


@pytest.mark.parametrize(
    ("version", "previous", "reason"),
    [
        ("", "{}", "version_invalid"),
        ("0", "{}", "version_invalid"),
        ("2", "not-json", "verify_keyring_invalid"),
        ("2", '{"2":"different-key-value-that-is-long-enough-aaaa"}', "version_conflict"),
    ],
)
def test_continuation_key_configuration_refuses_ambiguous_rotation(
    monkeypatch, version, previous, reason
) -> None:
    monkeypatch.setenv(
        "AGENT_CONTINUATION_SIGNING_KEY", "current-key-value-that-is-long-enough-aaaaaaaa"
    )
    monkeypatch.setenv("AGENT_CONTINUATION_SIGNING_KEY_VERSION", version)
    monkeypatch.setenv("AGENT_CONTINUATION_VERIFY_KEYS", previous)
    with pytest.raises(
        GoalStoreRefused, match=f"continuation_signing_key_{reason}|continuation_{reason}"
    ):
        continuation_signing_keyring()


@pytest.fixture
def sessions(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(
        engine,
        tables=[
            AgentGoalRun.__table__,
            AgentGoalAttempt.__table__,
            AgentGoalCheckpoint.__table__,
            AgentGoalEvidence.__table__,
            AgentGoalIterationWork.__table__,
            AgentGoalQueueItem.__table__,
        ],
    )
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr("app.agents.goal_store._now", lambda: NOW)
    return factory


def goal(
    *, tenant: str = "tenant-001", user: str = "user-001", lease: str = "lease-001"
) -> GoalContract:
    return GoalContract(
        tenant_id=tenant,
        user_id=user,
        goal_id="goal-001",
        objective_sha256="0" * 64,
        agent_id="agent-001",
        delegation=DelegationRequest(
            lease_id=lease,
            capabilities=("read_rag",),
            ttl_seconds=60,
        ),
        execution_policy=BoundedExecutionPolicy(
            max_iterations=3,
            max_elapsed_seconds=60,
            max_cost_microunits=100,
            max_input_tokens=100,
            max_output_tokens=100,
            max_retries=1,
        ),
        verifier_policy=VerifierPolicy(
            verifier_id="verifier-001",
            verifier_version="verifier-v1",
            policy_version="policy-v1",
            max_evidence_age_seconds=30,
        ),
        success_postconditions=(BooleanPostcondition(criterion_id="done", expected=True),),
        failure_postconditions=(BooleanPostcondition(criterion_id="unsafe", expected=True),),
    )


def verified(run_id: str, attempt: int = 1) -> VerificationResult:
    return VerificationResult(
        tenant_id="tenant-001",
        user_id="user-001",
        run_id=run_id,
        goal_id="goal-001",
        attempt=attempt,
        verifier_id="verifier-001",
        verifier_version="verifier-v1",
        policy_version="policy-v1",
        status=GoalVerificationStatus.SUCCEEDED,
        reasons=(VerificationReason.VERIFIED,),
        evidence_ids=("evidence-00000001",),
        verified_at=NOW,
    )


def proof(run_id: str, attempt: int = 1) -> tuple[VerificationEvidence, ...]:
    return (
        VerificationEvidence(
            evidence_id="evidence-00000001",
            tenant_id="tenant-001",
            user_id="user-001",
            run_id=run_id,
            goal_id="goal-001",
            attempt=attempt,
            criterion_id="done",
            verifier_id="verifier-001",
            verifier_version="verifier-v1",
            policy_version="policy-v1",
            observed_at=NOW,
            valid_until=NOW + timedelta(seconds=30),
            observation=True,
        ),
    )


def test_idempotency_is_claimed_before_execution_and_replays_same_goal(sessions) -> None:
    run_id, created = create_or_get_run(
        goal(), idempotency_key="request-0001", session_factory=sessions
    )
    replay_id, replay_created = create_or_get_run(
        goal(), idempotency_key="request-0001", session_factory=sessions
    )
    assert created is True
    assert replay_created is False
    assert replay_id == run_id


def test_a_delegation_lease_cannot_execute_under_a_second_idempotency_key(sessions) -> None:
    create_or_get_run(goal(), idempotency_key="request-0001", session_factory=sessions)
    with pytest.raises(GoalStoreRefused, match="delegation_lease_replay_refused"):
        create_or_get_run(goal(), idempotency_key="request-0002", session_factory=sessions)


def test_idempotency_is_scoped_to_a_principal_and_mismatched_contract_is_refused(sessions) -> None:
    create_or_get_run(goal(), idempotency_key="request-0001", session_factory=sessions)
    _, created = create_or_get_run(
        goal(user="user-002"),
        idempotency_key="request-0001",
        session_factory=sessions,
    )
    assert created is True

    changed = goal().model_copy(update={"goal_id": "goal-002"})
    with pytest.raises(GoalStoreRefused, match="different_goal"):
        create_or_get_run(
            changed,
            idempotency_key="request-0001",
            session_factory=sessions,
        )


def test_only_one_live_worker_claims_a_run(sessions) -> None:
    run_id, _ = create_or_get_run(goal(), idempotency_key="request-0001", session_factory=sessions)
    claim = claim_run(
        run_id=run_id,
        tenant_id="tenant-001",
        user_id="user-001",
        worker_id="worker-001",
        session_factory=sessions,
    )
    assert claim.attempt_number == 1
    with pytest.raises(GoalStoreRefused, match="already_leased"):
        claim_run(
            run_id=run_id,
            tenant_id="tenant-001",
            user_id="user-001",
            worker_id="worker-002",
            session_factory=sessions,
        )


def test_cross_tenant_or_cross_user_claim_is_indistinguishable_not_found(sessions) -> None:
    run_id, _ = create_or_get_run(goal(), idempotency_key="request-0001", session_factory=sessions)
    for tenant, user in (("tenant-002", "user-001"), ("tenant-001", "user-002")):
        with pytest.raises(GoalStoreRefused, match="not_found"):
            claim_run(
                run_id=run_id,
                tenant_id=tenant,
                user_id=user,
                worker_id="worker-001",
                session_factory=sessions,
            )


def test_checkpoint_is_append_only_and_counters_never_decrease(sessions) -> None:
    run_id, _ = create_or_get_run(goal(), idempotency_key="request-0001", session_factory=sessions)
    claim = claim_run(
        run_id=run_id,
        tenant_id="tenant-001",
        user_id="user-001",
        worker_id="worker-001",
        session_factory=sessions,
    )
    digest = hashlib.sha256(b"iteration-1").hexdigest()
    reservation = reserve_iteration_budget(
        claim,
        tenant_id="tenant-001",
        user_id="user-001",
        session_factory=sessions,
    )
    record_iteration_observation(
        claim,
        reservation,
        tenant_id="tenant-001",
        user_id="user-001",
        observation_digest=digest,
        session_factory=sessions,
    )
    assert (
        checkpoint(
            claim,
            tenant_id="tenant-001",
            user_id="user-001",
            checkpoint_kind="iteration",
            checkpoint_digest=digest,
            cost_microunits=reservation.cost_microunits,
            input_tokens=reservation.input_tokens,
            output_tokens=reservation.output_tokens,
            session_factory=sessions,
        )
        == 1
    )
    with pytest.raises(GoalStoreRefused, match="counters_invalid"):
        checkpoint(
            claim,
            tenant_id="tenant-001",
            user_id="user-001",
            checkpoint_kind="iteration",
            checkpoint_digest=hashlib.sha256(b"iteration-2").hexdigest(),
            cost_microunits=9,
            input_tokens=10,
            output_tokens=10,
            session_factory=sessions,
        )


def test_database_itself_refuses_success_without_verifier_receipt(sessions) -> None:
    run_id, _ = create_or_get_run(goal(), idempotency_key="request-0001", session_factory=sessions)
    with sessions() as db:
        row = db.get(AgentGoalRun, run_id)
        row.state = "succeeded"
        row.terminal_at = NOW
        with pytest.raises(IntegrityError):
            db.commit()


def test_database_refuses_fabricated_receipt_markers_without_evidence_row(sessions) -> None:
    run_id, _ = create_or_get_run(
        goal(), idempotency_key="request-forged-markers", session_factory=sessions
    )
    with sessions() as db:
        row = db.get(AgentGoalRun, run_id)
        row.state = "succeeded"
        row.verified_marker = True
        row.verifier_receipt_id = "receipt-does-not-exist"
        row.verifier_receipt_digest = hashlib.sha256(b"fabricated").hexdigest()
        row.verified_at = NOW
        row.terminal_at = NOW
        with pytest.raises(IntegrityError):
            db.commit()


def test_verified_success_commits_receipt_and_terminal_atomically(sessions) -> None:
    run_id, _ = create_or_get_run(goal(), idempotency_key="request-0001", session_factory=sessions)
    claim = claim_run(
        run_id=run_id,
        tenant_id="tenant-001",
        user_id="user-001",
        worker_id="worker-001",
        session_factory=sessions,
    )
    state = finish(
        claim,
        verified(run_id),
        contract=goal(),
        evidence=proof(run_id),
        evidence_digest=hashlib.sha256(b"verified receipt").hexdigest(),
        tenant_id="tenant-001",
        user_id="user-001",
        session_factory=sessions,
    )
    assert state == "succeeded"
    with sessions() as db:
        row = db.get(AgentGoalRun, run_id)
        assert row.verified_marker is True
        assert row.verifier_receipt_digest is not None
        receipts = db.scalars(
            select(AgentGoalEvidence).where(AgentGoalEvidence.run_id == run_id)
        ).all()
        assert len(receipts) == 2
        assert {item.evidence_kind for item in receipts} == {
            "verifier_observation",
            "verifier_receipt",
        }
        assert {item.verdict for item in receipts} == {"verified"}
        assert any(item.source_evidence_id == "evidence-00000001" for item in receipts)


def test_success_without_independent_evidence_receipt_is_refused(sessions) -> None:
    contract = goal()
    run_id, _ = create_or_get_run(
        contract, idempotency_key="request-no-proof", session_factory=sessions
    )
    claim = claim_run(
        run_id=run_id,
        tenant_id=contract.tenant_id,
        user_id=contract.user_id,
        worker_id="worker-001",
        session_factory=sessions,
    )
    forged = verified(run_id).model_copy(update={"evidence_ids": ()})

    with pytest.raises(GoalStoreRefused, match="verified_success_requires_evidence_receipt"):
        finish(
            claim,
            forged,
            contract=contract,
            evidence_digest=hashlib.sha256(b"forged receipt").hexdigest(),
            tenant_id=contract.tenant_id,
            user_id=contract.user_id,
            session_factory=sessions,
        )


def test_success_claim_with_only_evidence_identifiers_is_reverified_and_refused(sessions) -> None:
    contract = goal()
    run_id, _ = create_or_get_run(
        contract, idempotency_key="request-identifiers-only", session_factory=sessions
    )
    claim = claim_run(
        run_id=run_id,
        tenant_id=contract.tenant_id,
        user_id=contract.user_id,
        worker_id="worker-001",
        session_factory=sessions,
    )

    with pytest.raises(GoalStoreRefused, match="verified_success_reverification_failed"):
        finish(
            claim,
            verified(run_id),
            contract=contract,
            evidence_digest=hashlib.sha256(b"identifiers only").hexdigest(),
            tenant_id=contract.tenant_id,
            user_id=contract.user_id,
            session_factory=sessions,
        )


def test_success_from_a_verifier_not_pinned_by_the_contract_is_refused(sessions) -> None:
    contract = goal()
    run_id, _ = create_or_get_run(
        contract, idempotency_key="request-wrong-verifier", session_factory=sessions
    )
    claim = claim_run(
        run_id=run_id,
        tenant_id=contract.tenant_id,
        user_id=contract.user_id,
        worker_id="worker-001",
        session_factory=sessions,
    )
    forged = verified(run_id).model_copy(update={"verifier_id": "verifier-attacker"})

    with pytest.raises(GoalStoreRefused, match="verification_result_binding_mismatch"):
        finish(
            claim,
            forged,
            contract=contract,
            evidence_digest=hashlib.sha256(b"wrong verifier").hexdigest(),
            tenant_id=contract.tenant_id,
            user_id=contract.user_id,
            session_factory=sessions,
        )


def test_cancellation_is_cooperative_for_running_and_terminal_for_queued(sessions) -> None:
    queued_id, _ = create_or_get_run(
        goal(), idempotency_key="request-queued", session_factory=sessions
    )
    assert (
        request_cancel(
            run_id=queued_id,
            tenant_id="tenant-001",
            user_id="user-001",
            requested_by_user_id="user-001",
            session_factory=sessions,
        )
        == "cancelled"
    )

    running_id, _ = create_or_get_run(
        goal(lease="lease-running"),
        idempotency_key="request-running",
        session_factory=sessions,
    )
    claim_run(
        run_id=running_id,
        tenant_id="tenant-001",
        user_id="user-001",
        worker_id="worker-001",
        session_factory=sessions,
    )
    assert (
        request_cancel(
            run_id=running_id,
            tenant_id="tenant-001",
            user_id="user-001",
            requested_by_user_id="user-001",
            session_factory=sessions,
        )
        == "running"
    )


def test_cancellation_wins_an_atomic_race_against_verified_success(sessions) -> None:
    run_id, _ = create_or_get_run(
        goal(), idempotency_key="request-cancel-race", session_factory=sessions
    )
    claim = claim_run(
        run_id=run_id,
        tenant_id="tenant-001",
        user_id="user-001",
        worker_id="worker-001",
        session_factory=sessions,
    )
    request_cancel(
        run_id=run_id,
        tenant_id="tenant-001",
        user_id="user-001",
        requested_by_user_id="user-001",
        session_factory=sessions,
    )
    state = finish(
        claim,
        verified(run_id),
        contract=goal(),
        evidence=proof(run_id),
        evidence_digest=hashlib.sha256(b"late success").hexdigest(),
        tenant_id="tenant-001",
        user_id="user-001",
        session_factory=sessions,
    )
    assert state == "cancelled"
    with sessions() as db:
        row = db.get(AgentGoalRun, run_id)
        assert row.verified_marker is False
        assert row.verifier_receipt_id is None


def test_deadline_wins_an_atomic_race_against_verified_success(sessions, monkeypatch) -> None:
    run_id, _ = create_or_get_run(
        goal(), idempotency_key="request-deadline-race", session_factory=sessions
    )
    claim = claim_run(
        run_id=run_id,
        tenant_id="tenant-001",
        user_id="user-001",
        worker_id="worker-001",
        session_factory=sessions,
    )
    for elapsed in (20, 40, 59):
        monkeypatch.setattr(
            "app.agents.goal_store._now",
            lambda elapsed=elapsed: NOW + timedelta(seconds=elapsed),
        )
        claim = heartbeat(
            claim,
            tenant_id="tenant-001",
            user_id="user-001",
            session_factory=sessions,
        )
    monkeypatch.setattr("app.agents.goal_store._now", lambda: NOW + timedelta(seconds=61))
    state = finish(
        claim,
        verified(run_id),
        contract=goal(),
        evidence=proof(run_id),
        evidence_digest=hashlib.sha256(b"late success").hexdigest(),
        tenant_id="tenant-001",
        user_id="user-001",
        session_factory=sessions,
    )
    assert state == "expired"
    with sessions() as db:
        row = db.get(AgentGoalRun, run_id)
        assert row.verified_marker is False


def test_crash_reaper_never_invents_success_and_allows_bounded_retry(sessions, monkeypatch) -> None:
    run_id, _ = create_or_get_run(goal(), idempotency_key="request-0001", session_factory=sessions)
    claim_run(
        run_id=run_id,
        tenant_id="tenant-001",
        user_id="user-001",
        worker_id="worker-001",
        lease_seconds=5,
        session_factory=sessions,
    )
    monkeypatch.setattr("app.agents.goal_store._now", lambda: NOW + timedelta(seconds=6))
    assert reap_expired_leases(
        tenant_id="tenant-001", user_id="user-001", session_factory=sessions
    ) == (run_id,)
    with sessions() as db:
        row = db.get(AgentGoalRun, run_id)
        assert row.state == "blocked"
        assert row.verified_marker is False
    retry = claim_run(
        run_id=run_id,
        tenant_id="tenant-001",
        user_id="user-001",
        worker_id="worker-002",
        session_factory=sessions,
    )
    assert retry.attempt_number == 2


def test_opportunistic_reaper_cannot_mutate_another_principal(sessions, monkeypatch) -> None:
    other = goal(tenant="tenant-002", user="user-002", lease="lease-other")
    run_id, _ = create_or_get_run(other, idempotency_key="request-other", session_factory=sessions)
    claim_run(
        run_id=run_id,
        tenant_id=other.tenant_id,
        user_id=other.user_id,
        worker_id="worker-other",
        lease_seconds=5,
        session_factory=sessions,
    )
    monkeypatch.setattr("app.agents.goal_store._now", lambda: NOW + timedelta(seconds=6))

    assert (
        reap_expired_leases(tenant_id="tenant-001", user_id="user-001", session_factory=sessions)
        == ()
    )
    with sessions() as db:
        assert db.get(AgentGoalRun, run_id).state == "running"


def test_reaper_fails_after_attempt_budget_without_duplicate_execution(
    sessions, monkeypatch
) -> None:
    run_id, _ = create_or_get_run(goal(), idempotency_key="request-0001", session_factory=sessions)
    first = claim_run(
        run_id=run_id,
        tenant_id="tenant-001",
        user_id="user-001",
        worker_id="worker-001",
        lease_seconds=5,
        session_factory=sessions,
    )
    monkeypatch.setattr("app.agents.goal_store._now", lambda: NOW + timedelta(seconds=6))
    reap_expired_leases(tenant_id="tenant-001", user_id="user-001", session_factory=sessions)
    second = claim_run(
        run_id=run_id,
        tenant_id="tenant-001",
        user_id="user-001",
        worker_id="worker-002",
        lease_seconds=5,
        session_factory=sessions,
    )
    assert second.attempt_number == first.attempt_number + 1
    monkeypatch.setattr("app.agents.goal_store._now", lambda: NOW + timedelta(seconds=12))
    reap_expired_leases(tenant_id="tenant-001", user_id="user-001", session_factory=sessions)
    with sessions() as db:
        row = db.get(AgentGoalRun, run_id)
        assert row.state == "failed"
        assert row.failure_code == "lease_expired_attempts_exhausted"
