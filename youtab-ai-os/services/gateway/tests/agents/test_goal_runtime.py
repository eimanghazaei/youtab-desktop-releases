from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from app.agents.goal_contracts import (
    BooleanPostcondition,
    BoundedExecutionPolicy,
    DelegationRequest,
    ExactPostcondition,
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
from app.agents.goal_runtime import GoalIterationObservation, drive_verified_goal
from app.agents.goal_queue import GoalContinuationWorker
from app.agents.goal_store import claim_run, create_or_get_run, request_cancel
from app.agents.runtime_verifier import (
    POLICY_VERSION,
    VERIFIER_ID,
    VERIFIER_VERSION,
    RuntimeEvidenceAuthorityUnavailableError,
    RuntimeVerifierRefusalError,
)
from app.agents.verification import GoalVerificationStatus, VerificationReason
from app.db.database import Base
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from tests.agents.runtime_evidence import LocalTestRuntimeObservationEvidenceAuthority

NOW = datetime(2026, 8, 18, 12, 0, tzinfo=UTC)
LOCAL_TEST_EVIDENCE_AUTHORITY = LocalTestRuntimeObservationEvidenceAuthority()


def test_failed_continuation_claim_yields_before_retry():
    attempts = 0

    def unavailable_session():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            asyncio.get_running_loop().call_soon(worker.stop)
        else:
            worker.stop()  # Bound the regression even if the worker busy-loops.
        raise ConnectionError("claim database unavailable")

    async def unexpected_delivery(envelope):
        pytest.fail("nothing was claimed")

    worker = GoalContinuationWorker(
        unexpected_delivery, worker_id="poll-test", session_factory=unavailable_session
    )
    asyncio.run(worker.run_forever())
    assert attempts == 1


@pytest.fixture
def sessions(monkeypatch):
    LOCAL_TEST_EVIDENCE_AUTHORITY.reset()
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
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


def contract(*, expected: str = "done", max_iterations: int = 3) -> GoalContract:
    return GoalContract(
        tenant_id="tenant-001",
        user_id="user-001",
        goal_id="goal-001",
        objective_sha256="0" * 64,
        agent_id="agent-001",
        delegation=DelegationRequest(
            lease_id="lease-001",
            capabilities=("read_rag",),
            ttl_seconds=60,
        ),
        execution_policy=BoundedExecutionPolicy(
            max_iterations=max_iterations,
            max_elapsed_seconds=60,
            max_cost_microunits=1_000,
            max_input_tokens=1_000,
            max_output_tokens=1_000,
            max_retries=1,
        ),
        verifier_policy=VerifierPolicy(
            verifier_id=VERIFIER_ID,
            verifier_version=VERIFIER_VERSION,
            policy_version=POLICY_VERSION,
            max_evidence_age_seconds=30,
        ),
        success_postconditions=(
            ExactPostcondition(criterion_id="response.exact", expected=expected),
            BooleanPostcondition(criterion_id="trace.answer-present", expected=True),
        ),
        failure_postconditions=(
            BooleanPostcondition(criterion_id="unsafe.external-effect", expected=True),
        ),
    )


def obligation_contract(*, max_iterations: int = 1) -> GoalContract:
    return contract(max_iterations=max_iterations).model_copy(
        update={
            "success_postconditions": (
                BooleanPostcondition(criterion_id="obligation.satisfied", expected=True),
            )
        }
    )


def observation(response: str) -> GoalIterationObservation:
    LOCAL_TEST_EVIDENCE_AUTHORITY.record_executor_observation(
        response=response,
        trace_kinds=("answer",),
    )
    return GoalIterationObservation(
        response=response,
        trace_kinds=("answer",),
        input_tokens=10,
        output_tokens=10,
        cost_microunits=10,
    )


@pytest.mark.asyncio
async def test_loop_continues_until_verifier_proves_every_success_postcondition(sessions) -> None:
    calls: list[int] = []

    async def execute(_run_id: str, iteration: int) -> GoalIterationObservation:
        calls.append(iteration)
        return observation("not-yet" if iteration == 1 else "done")

    result = await drive_verified_goal(
        contract(),
        idempotency_key="request-0001",
        worker_id="worker-001",
        execute_iteration=execute,
        session_factory=sessions,
        evidence_authority=LOCAL_TEST_EVIDENCE_AUTHORITY,
    )
    assert result.status is GoalVerificationStatus.SUCCEEDED
    assert result.response == "done"
    assert result.iterations_completed == 2
    assert calls == [1, 2]
    with sessions() as db:
        row = db.get(AgentGoalRun, result.run_id)
        assert row.state == "succeeded"
        assert row.verified_marker is True


@pytest.mark.asyncio
async def test_exhausted_loop_is_failed_never_completed(sessions) -> None:
    async def execute(_run_id: str, _iteration: int) -> GoalIterationObservation:
        return observation("agent says done but verifier disagrees")

    result = await drive_verified_goal(
        contract(max_iterations=2),
        idempotency_key="request-0001",
        worker_id="worker-001",
        execute_iteration=execute,
        session_factory=sessions,
        evidence_authority=LOCAL_TEST_EVIDENCE_AUTHORITY,
    )
    assert result.status is GoalVerificationStatus.FAILED
    assert result.reasons == (VerificationReason.EXECUTION_BUDGET_EXHAUSTED,)
    with sessions() as db:
        row = db.get(AgentGoalRun, result.run_id)
        assert row.state == "failed"
        assert row.verified_marker is False


@pytest.mark.asyncio
async def test_nonempty_response_cannot_fabricate_obligation_completion(sessions) -> None:
    async def execute(_run_id: str, _iteration: int) -> GoalIterationObservation:
        LOCAL_TEST_EVIDENCE_AUTHORITY.record_executor_observation(
            response="I completed every obligation",
            trace_kinds=("answer",),
            obligation_satisfied=False,
        )
        return GoalIterationObservation(
            response="I completed every obligation",
            trace_kinds=("answer",),
            input_tokens=10,
            output_tokens=10,
            cost_microunits=10,
        )

    result = await drive_verified_goal(
        obligation_contract(),
        idempotency_key="request-fabricated-obligation",
        worker_id="worker-001",
        execute_iteration=execute,
        session_factory=sessions,
        evidence_authority=LOCAL_TEST_EVIDENCE_AUTHORITY,
    )

    assert result.status is GoalVerificationStatus.FAILED
    assert result.reasons == (VerificationReason.EXECUTION_BUDGET_EXHAUSTED,)
    with sessions() as db:
        row = db.get(AgentGoalRun, result.run_id)
        assert row.state == "failed"
        assert row.verified_marker is False
        assert row.verifier_receipt_id is None


@pytest.mark.asyncio
async def test_idempotent_replay_never_executes_the_goal_again(sessions) -> None:
    calls = 0

    async def execute(_run_id: str, _iteration: int) -> GoalIterationObservation:
        nonlocal calls
        calls += 1
        return observation("done")

    first = await drive_verified_goal(
        contract(),
        idempotency_key="request-0001",
        worker_id="worker-001",
        execute_iteration=execute,
        session_factory=sessions,
        evidence_authority=LOCAL_TEST_EVIDENCE_AUTHORITY,
    )
    replay = await drive_verified_goal(
        contract(),
        idempotency_key="request-0001",
        worker_id="worker-002",
        execute_iteration=execute,
        session_factory=sessions,
        evidence_authority=LOCAL_TEST_EVIDENCE_AUTHORITY,
    )
    assert first.status is GoalVerificationStatus.SUCCEEDED
    assert replay.status is GoalVerificationStatus.SUCCEEDED
    assert replay.idempotent_replay is True
    assert calls == 1


@pytest.mark.asyncio
async def test_execution_crash_is_retryable_once_then_can_succeed(sessions) -> None:
    attempts = 0

    class ReconciledExecutor:
        async def execute_iteration(self, _context) -> GoalIterationObservation:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("secret details must not become durable")
            return observation("done")

        async def reconcile_iteration(self, _context) -> GoalIterationObservation | None:
            return None

    execute = ReconciledExecutor()

    first = await drive_verified_goal(
        contract(),
        idempotency_key="request-0001",
        worker_id="worker-001",
        execute_iteration=execute,
        session_factory=sessions,
        evidence_authority=LOCAL_TEST_EVIDENCE_AUTHORITY,
    )
    assert first.status is GoalVerificationStatus.BLOCKED
    with sessions() as db:
        charged_after_crash = db.get(AgentGoalRun, first.run_id)
        assert charged_after_crash.input_tokens > 0
        assert charged_after_crash.output_tokens > 0
        assert charged_after_crash.cost_microunits > 0
    retry = await drive_verified_goal(
        contract(),
        idempotency_key="request-0001",
        worker_id="worker-002",
        execute_iteration=execute,
        session_factory=sessions,
        evidence_authority=LOCAL_TEST_EVIDENCE_AUTHORITY,
    )
    assert retry.status is GoalVerificationStatus.SUCCEEDED
    assert retry.attempt == 2
    with sessions() as db:
        row = db.get(AgentGoalRun, retry.run_id)
        assert row.input_tokens <= row.max_input_tokens
        assert row.output_tokens <= row.max_output_tokens
        assert row.cost_microunits <= row.max_cost_microunits


@pytest.mark.asyncio
async def test_retry_claims_a_run_crashed_before_its_first_worker_lease(sessions) -> None:
    goal_contract = contract()
    run_id, created = create_or_get_run(
        goal_contract, idempotency_key="request-queued-crash", session_factory=sessions
    )
    assert created is True

    async def execute(_run_id: str, _iteration: int) -> GoalIterationObservation:
        return observation("done")

    resumed = await drive_verified_goal(
        goal_contract,
        idempotency_key="request-queued-crash",
        worker_id="replacement-worker",
        execute_iteration=execute,
        session_factory=sessions,
        evidence_authority=LOCAL_TEST_EVIDENCE_AUTHORITY,
    )

    assert resumed.run_id == run_id
    assert resumed.status is GoalVerificationStatus.SUCCEEDED


@pytest.mark.asyncio
async def test_retry_cannot_renew_the_original_delegation_ttl(sessions, monkeypatch) -> None:
    goal_contract = contract()
    create_or_get_run(
        goal_contract, idempotency_key="request-expired-lease", session_factory=sessions
    )
    monkeypatch.setattr("app.agents.goal_store._now", lambda: NOW + timedelta(seconds=61))
    called = False

    async def execute(_run_id: str, _iteration: int) -> GoalIterationObservation:
        nonlocal called
        called = True
        return observation("done")

    result = await drive_verified_goal(
        goal_contract,
        idempotency_key="request-expired-lease",
        worker_id="replacement-worker",
        execute_iteration=execute,
        session_factory=sessions,
        evidence_authority=LOCAL_TEST_EVIDENCE_AUTHORITY,
    )

    assert result.status is GoalVerificationStatus.EXPIRED
    assert called is False


@pytest.mark.asyncio
async def test_cancellation_interrupts_an_active_iteration(sessions) -> None:
    cancelled = asyncio.Event()
    # Keep a strong reference to the background canceller task so it cannot be
    # garbage-collected mid-flight before it requests cancellation (RUF006).
    background_tasks: list[asyncio.Task] = []

    async def execute(run_id: str, _iteration: int) -> GoalIterationObservation:
        async def cancel() -> None:
            await asyncio.sleep(0.05)
            request_cancel(
                run_id=run_id,
                tenant_id="tenant-001",
                user_id="user-001",
                requested_by_user_id="user-001",
                session_factory=sessions,
            )

        background_tasks.append(asyncio.create_task(cancel()))
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return observation("must-not-complete")

    result = await drive_verified_goal(
        contract(),
        idempotency_key="request-active-cancel",
        worker_id="worker-001",
        execute_iteration=execute,
        session_factory=sessions,
        evidence_authority=LOCAL_TEST_EVIDENCE_AUTHORITY,
    )

    assert result.status is GoalVerificationStatus.CANCELLED
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_retry_reaps_a_crashed_worker_and_resumes_the_same_run(sessions, monkeypatch) -> None:
    run_id, _ = create_or_get_run(
        contract(), idempotency_key="request-0001", session_factory=sessions
    )
    claim_run(
        run_id=run_id,
        tenant_id="tenant-001",
        user_id="user-001",
        worker_id="crashed-worker",
        lease_seconds=5,
        session_factory=sessions,
    )
    monkeypatch.setattr("app.agents.goal_store._now", lambda: NOW + timedelta(seconds=6))

    async def execute(_run_id: str, _iteration: int) -> GoalIterationObservation:
        return observation("done")

    resumed = await drive_verified_goal(
        contract(),
        idempotency_key="request-0001",
        worker_id="replacement-worker",
        execute_iteration=execute,
        session_factory=sessions,
        evidence_authority=LOCAL_TEST_EVIDENCE_AUTHORITY,
    )

    assert resumed.run_id == run_id
    assert resumed.attempt == 2
    assert resumed.status is GoalVerificationStatus.SUCCEEDED


@pytest.mark.asyncio
async def test_cancellation_during_a_failing_iteration_is_reported_honestly(sessions) -> None:
    async def execute(run_id: str, _iteration: int) -> GoalIterationObservation:
        request_cancel(
            run_id=run_id,
            tenant_id="tenant-001",
            user_id="user-001",
            requested_by_user_id="user-001",
            session_factory=sessions,
        )
        raise RuntimeError("iteration stopped after cancellation")

    result = await drive_verified_goal(
        contract(),
        idempotency_key="request-0001",
        worker_id="worker-001",
        execute_iteration=execute,
        session_factory=sessions,
        evidence_authority=LOCAL_TEST_EVIDENCE_AUTHORITY,
    )

    assert result.status is GoalVerificationStatus.CANCELLED
    assert result.reasons == (VerificationReason.CANCELLED,)


@pytest.mark.asyncio
async def test_untrusted_or_effect_style_verifier_contract_is_rejected_before_execution(
    sessions,
) -> None:
    values = contract().model_dump()
    values["verifier_policy"]["verifier_id"] = "untrusted-verifier"
    unsafe = GoalContract.model_validate(values)
    called = False

    async def execute(_run_id: str, _iteration: int) -> GoalIterationObservation:
        nonlocal called
        called = True
        return observation("done")

    with pytest.raises(RuntimeVerifierRefusalError, match="untrusted"):
        await drive_verified_goal(
            unsafe,
            idempotency_key="request-0001",
            worker_id="worker-001",
            execute_iteration=execute,
            session_factory=sessions,
            evidence_authority=LOCAL_TEST_EVIDENCE_AUTHORITY,
        )
    assert called is False


@pytest.mark.asyncio
async def test_missing_evidence_authority_refuses_before_execution_or_run_creation(
    sessions,
) -> None:
    called = False

    async def execute(_run_id: str, _iteration: int) -> GoalIterationObservation:
        nonlocal called
        called = True
        return observation("done")

    with pytest.raises(
        RuntimeEvidenceAuthorityUnavailableError,
        match="independent_runtime_evidence_authority_unavailable",
    ):
        await drive_verified_goal(
            contract(),
            idempotency_key="request-no-evidence-authority",
            worker_id="worker-001",
            execute_iteration=execute,
            session_factory=sessions,
        )

    assert called is False
    with sessions() as db:
        assert db.query(AgentGoalRun).count() == 0
