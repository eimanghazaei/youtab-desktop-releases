"""Bounded continue-until-terminal driver with independent verification."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol, cast, runtime_checkable

from app.agents.delegation import DelegationLeaseExpiredError
from app.agents.goal_contracts import GoalContract
from app.agents.goal_store import (
    GoalClaim,
    GoalIterationReservation,
    GoalStoreRefused,
    SessionFactory,
    checkpoint,
    claim_run,
    create_or_get_run,
    enqueue_continuation,
    finish,
    get_run_snapshot,
    heartbeat,
    reap_expired_leases,
    record_iteration_observation,
    reserve_iteration_budget,
)
from app.agents.runtime_verifier import (
    DEFAULT_RUNTIME_EVIDENCE_AUTHORITY,
    MAX_OBSERVATION_TEXT_CHARS,
    RuntimeEvidenceAuthority,
    verify_contract_is_supported,
)
from app.agents.shared_enforcement.counters import (
    Outcome as ConcurrencyOutcome,
)
from app.agents.shared_enforcement.counters import (
    release_slot,
    try_acquire_slot,
)
from app.agents.verification import (
    GoalVerificationStatus,
    VerificationContext,
    VerificationReason,
    VerificationResult,
    verify_goal,
)
from app.db.database import SessionLocal

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class GoalEffectReceiptBinding:
    intent_id: str
    receipt_id: str
    evidence_digest: str


@dataclass(frozen=True)
class GoalIterationObservation:
    response: str
    trace_kinds: tuple[str, ...]
    input_tokens: int
    output_tokens: int
    cost_microunits: int
    effect: GoalEffectReceiptBinding | None = None


@dataclass(frozen=True, slots=True)
class GoalIterationContext:
    run_id: str
    iteration: int
    effect_idempotency_key: str
    replayed_reservation: bool


@runtime_checkable
class DurableIterationExecutor(Protocol):
    """Effect-aware executor whose reconciliation survives process death."""

    async def execute_iteration(
        self, context: GoalIterationContext
    ) -> GoalIterationObservation: ...

    async def reconcile_iteration(
        self, context: GoalIterationContext
    ) -> GoalIterationObservation | None: ...


@dataclass(frozen=True)
class GoalLoopResult:
    run_id: str
    status: GoalVerificationStatus
    response: str
    iterations_completed: int
    attempt: int
    reasons: tuple[VerificationReason, ...]
    idempotent_replay: bool = False
    continuation_reason: str | None = None


@dataclass(frozen=True, slots=True)
class GoalStagePolicy:
    """Per-worker window; reaching it queues the durable goal, never ends it."""

    max_iterations: int
    max_elapsed_seconds: int
    concurrency_scope: str | None = None
    concurrency_resource_key: str | None = None
    concurrency_limit: int | None = None
    monotonic_clock: Callable[[], float] = time.monotonic

    def __post_init__(self) -> None:
        if self.max_iterations < 1 or self.max_elapsed_seconds < 1:
            raise ValueError("goal_stage_window_invalid")
        concurrency = (
            self.concurrency_scope,
            self.concurrency_resource_key,
            self.concurrency_limit,
        )
        if any(value is not None for value in concurrency) and not all(
            value is not None for value in concurrency
        ):
            raise ValueError("goal_stage_concurrency_policy_incomplete")
        if self.concurrency_limit is not None and self.concurrency_limit < 1:
            raise ValueError("goal_stage_concurrency_limit_invalid")


IterationExecutor = Callable[[str, int], Awaitable[GoalIterationObservation]]
IterationDriver = IterationExecutor | DurableIterationExecutor
ReservationObserver = Callable[[GoalIterationReservation], None]


async def _execute_or_reconcile(
    executor: IterationDriver,
    *,
    run_id: str,
    iteration: int,
    reservation: GoalIterationReservation,
) -> GoalIterationObservation:
    context = GoalIterationContext(
        run_id=run_id,
        iteration=iteration,
        effect_idempotency_key=reservation.effect_idempotency_key,
        replayed_reservation=reservation.replayed,
    )
    if isinstance(executor, DurableIterationExecutor):
        if reservation.replayed:
            reconciled = await executor.reconcile_iteration(context)
            if reconciled is not None:
                return reconciled
        return await executor.execute_iteration(context)
    if reservation.replayed:
        raise GoalStoreRefused("iteration_effect_reconciliation_required")
    return await executor(run_id, iteration)


class GoalCancellationRequestedError(RuntimeError):
    """A cooperative cancellation became durable while work was active."""


class GoalDeadlineExpiredError(RuntimeError):
    """The durable run deadline elapsed while work was active."""


async def _renew_lease_until(
    stop: asyncio.Event,
    claim: GoalClaim,
    *,
    contract: GoalContract,
    session_factory: SessionFactory,
) -> None:
    """Renew a live claim while an iteration is executing."""

    seconds_since_heartbeat = 0
    while True:
        try:
            await asyncio.wait_for(stop.wait(), timeout=1)
            return
        except TimeoutError:
            snapshot = await asyncio.to_thread(
                get_run_snapshot,
                run_id=claim.run_id,
                tenant_id=contract.tenant_id,
                user_id=contract.user_id,
                session_factory=session_factory,
            )
            if snapshot.cancellation_requested:
                # Not caused by the wait timeout: `from None` keeps the audit
                # trail pointing at the cancellation, not the poll cadence.
                raise GoalCancellationRequestedError("goal_run_cancel_requested") from None
            if snapshot.elapsed_seconds > contract.execution_policy.max_elapsed_seconds:
                raise GoalDeadlineExpiredError("goal_time_budget_exhausted") from None
            if snapshot.delegation_seconds_remaining <= 0:
                raise GoalDeadlineExpiredError("delegation_lease_expired") from None
            seconds_since_heartbeat += 1
            if seconds_since_heartbeat >= 10:
                await asyncio.to_thread(
                    heartbeat,
                    claim,
                    tenant_id=contract.tenant_id,
                    user_id=contract.user_id,
                    session_factory=session_factory,
                )
                seconds_since_heartbeat = 0


def _decision(
    contract: GoalContract,
    claim: GoalClaim,
    status: GoalVerificationStatus,
    reason: VerificationReason,
) -> VerificationResult:
    return VerificationResult(
        tenant_id=contract.tenant_id,
        user_id=contract.user_id,
        run_id=claim.run_id,
        goal_id=contract.goal_id,
        attempt=claim.attempt_number,
        verifier_id=contract.verifier_policy.verifier_id,
        verifier_version=contract.verifier_policy.verifier_version,
        policy_version=contract.verifier_policy.policy_version,
        status=status,
        reasons=(reason,),
        evidence_ids=(),
        verified_at=datetime.now(UTC),
    )


def _receipt_digest(result: VerificationResult) -> str:
    payload = json.dumps(result.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


async def drive_verified_goal(
    contract: GoalContract,
    *,
    idempotency_key: str,
    worker_id: str,
    execute_iteration: IterationDriver,
    authority_epoch: int = 1,
    on_reservation: ReservationObserver | None = None,
    stage_policy: GoalStagePolicy | None = None,
    continuation_executor_payload: dict[str, object] | None = None,
    session_factory: SessionFactory = SessionLocal,
    evidence_authority: RuntimeEvidenceAuthority = DEFAULT_RUNTIME_EVIDENCE_AUTHORITY,
) -> GoalLoopResult:
    """Continue only while bounded; success exists only behind verifier proof."""

    # Authority availability is an admission gate: no run may be created or
    # claimed when observations would come only from this executor process.
    verify_contract_is_supported(contract)
    evidence_authority.validate_contract(contract)
    # A retry after process death must first make expired ownership recoverable;
    # otherwise the idempotency hit would return a permanently "running" run.
    reap_expired_leases(
        tenant_id=contract.tenant_id,
        user_id=contract.user_id,
        session_factory=session_factory,
    )
    run_id, created = create_or_get_run(
        contract,
        idempotency_key=idempotency_key,
        authority_epoch=authority_epoch,
        session_factory=session_factory,
    )
    if not created:
        snapshot = get_run_snapshot(
            run_id=run_id,
            tenant_id=contract.tenant_id,
            user_id=contract.user_id,
            session_factory=session_factory,
        )
        if snapshot.state not in {"blocked", "queued"}:
            status = (
                GoalVerificationStatus(snapshot.state)
                if snapshot.state in {item.value for item in GoalVerificationStatus}
                else GoalVerificationStatus.BLOCKED
            )
            return GoalLoopResult(
                run_id=run_id,
                status=status,
                response="",
                iterations_completed=snapshot.iterations_completed,
                attempt=snapshot.attempts_started,
                reasons=(VerificationReason.IDEMPOTENT_REPLAY,),
                idempotent_replay=True,
            )

    try:
        claim = claim_run(
            run_id=run_id,
            tenant_id=contract.tenant_id,
            user_id=contract.user_id,
            worker_id=worker_id,
            session_factory=session_factory,
        )
    except GoalStoreRefused:
        snapshot = get_run_snapshot(
            run_id=run_id,
            tenant_id=contract.tenant_id,
            user_id=contract.user_id,
            session_factory=session_factory,
        )
        if snapshot.state in {item.value for item in GoalVerificationStatus} - {"continue"}:
            return GoalLoopResult(
                run_id=run_id,
                status=GoalVerificationStatus(snapshot.state),
                response="",
                iterations_completed=snapshot.iterations_completed,
                attempt=snapshot.attempts_started,
                reasons=(
                    (
                        VerificationReason.TIME_BUDGET_EXHAUSTED
                        if snapshot.state == "expired"
                        else VerificationReason.IDEMPOTENT_REPLAY
                    ),
                ),
                idempotent_replay=True,
            )
        raise
    response = ""
    stage_started_at = stage_policy.monotonic_clock() if stage_policy is not None else 0.0
    policy = contract.execution_policy
    initial = get_run_snapshot(
        run_id=run_id,
        tenant_id=contract.tenant_id,
        user_id=contract.user_id,
        session_factory=session_factory,
    )
    remaining_iterations = policy.max_iterations - initial.iterations_completed

    for local_iteration in range(1, remaining_iterations + 1):
        iteration = initial.iterations_completed + local_iteration
        snapshot = get_run_snapshot(
            run_id=run_id,
            tenant_id=contract.tenant_id,
            user_id=contract.user_id,
            session_factory=session_factory,
        )
        if snapshot.cancellation_requested:
            result = _decision(
                contract,
                claim,
                GoalVerificationStatus.CANCELLED,
                VerificationReason.CANCELLED,
            )
            finish(
                claim,
                result,
                contract=contract,
                evidence_digest=_receipt_digest(result),
                tenant_id=contract.tenant_id,
                user_id=contract.user_id,
                session_factory=session_factory,
            )
            return GoalLoopResult(
                run_id, result.status, response, iteration - 1, claim.attempt_number, result.reasons
            )

        stop_heartbeat = asyncio.Event()
        slot_acquired = False

        if stage_policy is not None and stage_policy.concurrency_limit is not None:
            assert stage_policy.concurrency_scope is not None
            assert stage_policy.concurrency_resource_key is not None
            with session_factory() as db:
                slot = try_acquire_slot(
                    db,
                    scope=stage_policy.concurrency_scope,
                    resource_key=stage_policy.concurrency_resource_key,
                    limit=stage_policy.concurrency_limit,
                )
                db.commit()
            if slot.outcome is ConcurrencyOutcome.AT_CAPACITY:
                receipt = enqueue_continuation(
                    claim,
                    contract=contract,
                    tenant_id=contract.tenant_id,
                    user_id=contract.user_id,
                    reason="continuation_concurrency_capacity",
                    executor_payload=continuation_executor_payload,
                    session_factory=session_factory,
                )
                return GoalLoopResult(
                    run_id,
                    GoalVerificationStatus.CONTINUE,
                    response,
                    receipt.after_iteration,
                    claim.attempt_number,
                    (VerificationReason.CONTINUATION_QUEUED,),
                    continuation_reason=receipt.reason,
                )
            slot_acquired = True

        try:
            reservation = reserve_iteration_budget(
                claim,
                tenant_id=contract.tenant_id,
                user_id=contract.user_id,
                session_factory=session_factory,
            )
        except GoalStoreRefused as exc:
            if slot_acquired:
                with session_factory() as db:
                    release_slot(
                        db,
                        scope=stage_policy.concurrency_scope,  # type: ignore[arg-type,union-attr]
                        resource_key=stage_policy.concurrency_resource_key,  # type: ignore[arg-type,union-attr]
                    )
                    db.commit()
            cancellation_refused = "cancel" in str(exc)
            result = _decision(
                contract,
                claim,
                (
                    GoalVerificationStatus.CANCELLED
                    if cancellation_refused
                    else GoalVerificationStatus.EXPIRED
                ),
                (
                    VerificationReason.CANCELLED
                    if cancellation_refused
                    else VerificationReason.TIME_BUDGET_EXHAUSTED
                ),
            )
            finish(
                claim,
                result,
                contract=contract,
                evidence_digest=_receipt_digest(result),
                tenant_id=contract.tenant_id,
                user_id=contract.user_id,
                session_factory=session_factory,
            )
            return GoalLoopResult(
                run_id,
                result.status,
                response,
                iteration - 1,
                claim.attempt_number,
                result.reasons,
            )
        if on_reservation is not None:
            try:
                on_reservation(reservation)
            except Exception:
                if slot_acquired:
                    with session_factory() as db:
                        release_slot(
                            db,
                            scope=stage_policy.concurrency_scope,  # type: ignore[arg-type,union-attr]
                            resource_key=stage_policy.concurrency_resource_key,  # type: ignore[arg-type,union-attr]
                        )
                        db.commit()
                raise

        execution_task: asyncio.Future[object] = asyncio.ensure_future(
            _execute_or_reconcile(
                execute_iteration,
                run_id=run_id,
                iteration=iteration,
                reservation=reservation,
            )
        )
        heartbeat_task: asyncio.Future[object] = asyncio.ensure_future(
            _renew_lease_until(
                stop_heartbeat,
                claim,
                contract=contract,
                session_factory=session_factory,
            )
        )
        try:
            done, _ = await asyncio.wait(
                {execution_task, heartbeat_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if heartbeat_task in done:
                await heartbeat_task
                raise RuntimeError("goal_lease_heartbeat_stopped")
            observed = cast(GoalIterationObservation, await execution_task)
        except (DelegationLeaseExpiredError, GoalDeadlineExpiredError):
            execution_task.cancel()
            result = _decision(
                contract,
                claim,
                GoalVerificationStatus.EXPIRED,
                VerificationReason.TIME_BUDGET_EXHAUSTED,
            )
            finish(
                claim,
                result,
                contract=contract,
                evidence_digest=_receipt_digest(result),
                tenant_id=contract.tenant_id,
                user_id=contract.user_id,
                session_factory=session_factory,
            )
            return GoalLoopResult(
                run_id,
                result.status,
                response,
                iteration - 1,
                claim.attempt_number,
                result.reasons,
            )
        except GoalCancellationRequestedError:
            execution_task.cancel()
            result = _decision(
                contract,
                claim,
                GoalVerificationStatus.CANCELLED,
                VerificationReason.CANCELLED,
            )
            finish(
                claim,
                result,
                contract=contract,
                evidence_digest=_receipt_digest(result),
                tenant_id=contract.tenant_id,
                user_id=contract.user_id,
                session_factory=session_factory,
            )
            return GoalLoopResult(
                run_id,
                result.status,
                response,
                iteration - 1,
                claim.attempt_number,
                result.reasons,
            )
        except Exception:
            log.exception(
                "goal iteration execution failed for run=%s iteration=%s",
                run_id,
                iteration,
            )
            execution_task.cancel()
            status = (
                GoalVerificationStatus.BLOCKED
                if claim.attempt_number < policy.max_retries + 1
                else GoalVerificationStatus.FAILED
            )
            result = _decision(contract, claim, status, VerificationReason.EXECUTION_EXCEPTION)
            committed_state = finish(
                claim,
                result,
                contract=contract,
                evidence_digest=_receipt_digest(result),
                tenant_id=contract.tenant_id,
                user_id=contract.user_id,
                session_factory=session_factory,
            )
            if committed_state != status.value:
                status = GoalVerificationStatus(committed_state)
                result = _decision(
                    contract,
                    claim,
                    status,
                    (
                        VerificationReason.CANCELLED
                        if status is GoalVerificationStatus.CANCELLED
                        else VerificationReason.TIME_BUDGET_EXHAUSTED
                    ),
                )
            return GoalLoopResult(
                run_id, status, response, iteration - 1, claim.attempt_number, result.reasons
            )
        finally:
            stop_heartbeat.set()
            await asyncio.gather(execution_task, heartbeat_task, return_exceptions=True)
            if slot_acquired:
                with session_factory() as db:
                    release_slot(
                        db,
                        scope=stage_policy.concurrency_scope,  # type: ignore[arg-type,union-attr]
                        resource_key=stage_policy.concurrency_resource_key,  # type: ignore[arg-type,union-attr]
                    )
                    db.commit()

        response = observed.response
        if (
            len(response) > MAX_OBSERVATION_TEXT_CHARS
            or observed.cost_microunits > reservation.cost_microunits
            or observed.input_tokens > reservation.input_tokens
            or observed.output_tokens > reservation.output_tokens
        ):
            exhausted = _decision(
                contract,
                claim,
                GoalVerificationStatus.FAILED,
                VerificationReason.EXECUTION_BUDGET_EXHAUSTED,
            )
            finish(
                claim,
                exhausted,
                contract=contract,
                evidence_digest=_receipt_digest(exhausted),
                tenant_id=contract.tenant_id,
                user_id=contract.user_id,
                session_factory=session_factory,
            )
            return GoalLoopResult(
                run_id,
                exhausted.status,
                response,
                iteration - 1,
                claim.attempt_number,
                exhausted.reasons,
            )
        snapshot = get_run_snapshot(
            run_id=run_id,
            tenant_id=contract.tenant_id,
            user_id=contract.user_id,
            session_factory=session_factory,
        )
        if snapshot.cancellation_requested:
            cancellation_decision = _decision(
                contract,
                claim,
                GoalVerificationStatus.CANCELLED,
                VerificationReason.CANCELLED,
            )
            finish(
                claim,
                cancellation_decision,
                contract=contract,
                evidence_digest=_receipt_digest(cancellation_decision),
                tenant_id=contract.tenant_id,
                user_id=contract.user_id,
                session_factory=session_factory,
            )
            return GoalLoopResult(
                run_id,
                cancellation_decision.status,
                response,
                snapshot.iterations_completed,
                claim.attempt_number,
                cancellation_decision.reasons,
            )
        if snapshot.elapsed_seconds > policy.max_elapsed_seconds:
            expired = _decision(
                contract,
                claim,
                GoalVerificationStatus.EXPIRED,
                VerificationReason.TIME_BUDGET_EXHAUSTED,
            )
            finish(
                claim,
                expired,
                contract=contract,
                evidence_digest=_receipt_digest(expired),
                tenant_id=contract.tenant_id,
                user_id=contract.user_id,
                session_factory=session_factory,
            )
            return GoalLoopResult(
                run_id,
                expired.status,
                response,
                snapshot.iterations_completed,
                claim.attempt_number,
                expired.reasons,
            )
        cumulative_cost = snapshot.cost_microunits
        cumulative_input = snapshot.input_tokens
        cumulative_output = snapshot.output_tokens
        if (
            cumulative_cost > policy.max_cost_microunits
            or cumulative_input > policy.max_input_tokens
            or cumulative_output > policy.max_output_tokens
        ):
            exhausted = _decision(
                contract,
                claim,
                GoalVerificationStatus.FAILED,
                VerificationReason.EXECUTION_BUDGET_EXHAUSTED,
            )
            finish(
                claim,
                exhausted,
                contract=contract,
                evidence_digest=_receipt_digest(exhausted),
                tenant_id=contract.tenant_id,
                user_id=contract.user_id,
                session_factory=session_factory,
            )
            return GoalLoopResult(
                run_id,
                exhausted.status,
                response,
                snapshot.iterations_completed,
                claim.attempt_number,
                exhausted.reasons,
            )
        digest = hashlib.sha256(
            json.dumps(
                {
                    "iteration": iteration,
                    "response_sha256": hashlib.sha256(response.encode()).hexdigest(),
                    "trace_kinds": observed.trace_kinds,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        effect = observed.effect
        record_iteration_observation(
            claim,
            reservation,
            tenant_id=contract.tenant_id,
            user_id=contract.user_id,
            observation_digest=digest,
            effect_intent_id=effect.intent_id if effect is not None else None,
            effect_receipt_id=effect.receipt_id if effect is not None else None,
            effect_evidence_digest=effect.evidence_digest if effect is not None else None,
            session_factory=session_factory,
        )
        completed = checkpoint(
            claim,
            tenant_id=contract.tenant_id,
            user_id=contract.user_id,
            checkpoint_kind="verified_iteration_candidate",
            checkpoint_digest=digest,
            cost_microunits=cumulative_cost,
            input_tokens=cumulative_input,
            output_tokens=cumulative_output,
            session_factory=session_factory,
        )
        now = datetime.now(UTC)
        evidence = evidence_authority.collect_evidence(
            contract,
            run_id=run_id,
            attempt=claim.attempt_number,
            iteration=completed,
            authority_epoch=authority_epoch,
            observed_at=now,
        )
        result = verify_goal(
            contract,
            VerificationContext(
                run_id=run_id,
                attempt=claim.attempt_number,
                evaluated_at=now,
                iterations_used=completed,
                elapsed_seconds=get_run_snapshot(
                    run_id=run_id,
                    tenant_id=contract.tenant_id,
                    user_id=contract.user_id,
                    session_factory=session_factory,
                ).elapsed_seconds,
                cost_microunits=cumulative_cost,
                input_tokens=cumulative_input,
                output_tokens=cumulative_output,
                retries_used=claim.attempt_number - 1,
            ),
            evidence,
        )
        if result.status is not GoalVerificationStatus.CONTINUE:
            committed_state = finish(
                claim,
                result,
                contract=contract,
                evidence=evidence,
                evidence_digest=_receipt_digest(result),
                tenant_id=contract.tenant_id,
                user_id=contract.user_id,
                session_factory=session_factory,
            )
            if committed_state != result.status.value:
                committed_status = GoalVerificationStatus(committed_state)
                committed_reason = (
                    VerificationReason.CANCELLED
                    if committed_status is GoalVerificationStatus.CANCELLED
                    else VerificationReason.TIME_BUDGET_EXHAUSTED
                )
                return GoalLoopResult(
                    run_id,
                    committed_status,
                    response,
                    completed,
                    claim.attempt_number,
                    (committed_reason,),
                )
            return GoalLoopResult(
                run_id, result.status, response, completed, claim.attempt_number, result.reasons
            )
        stage_elapsed = (
            stage_policy.monotonic_clock() - stage_started_at if stage_policy is not None else 0.0
        )
        if (
            stage_policy is not None
            and completed < policy.max_iterations
            and (
                local_iteration >= stage_policy.max_iterations
                or stage_elapsed >= stage_policy.max_elapsed_seconds
            )
        ):
            continuation_reason = (
                "continuation_time_window"
                if stage_elapsed >= stage_policy.max_elapsed_seconds
                else "continuation_iteration_window"
            )
            receipt = enqueue_continuation(
                claim,
                contract=contract,
                tenant_id=contract.tenant_id,
                user_id=contract.user_id,
                reason=continuation_reason,
                executor_payload=continuation_executor_payload,
                session_factory=session_factory,
            )
            return GoalLoopResult(
                run_id,
                GoalVerificationStatus.CONTINUE,
                response,
                receipt.after_iteration,
                claim.attempt_number,
                (VerificationReason.CONTINUATION_QUEUED,),
                continuation_reason=receipt.reason,
            )
        if iteration < policy.max_iterations:
            claim = heartbeat(
                claim,
                tenant_id=contract.tenant_id,
                user_id=contract.user_id,
                session_factory=session_factory,
            )

    exhausted = _decision(
        contract,
        claim,
        GoalVerificationStatus.FAILED,
        VerificationReason.EXECUTION_BUDGET_EXHAUSTED,
    )
    finish(
        claim,
        exhausted,
        contract=contract,
        evidence_digest=_receipt_digest(exhausted),
        tenant_id=contract.tenant_id,
        user_id=contract.user_id,
        session_factory=session_factory,
    )
    return GoalLoopResult(
        run_id,
        exhausted.status,
        response,
        initial.iterations_completed + remaining_iterations,
        claim.attempt_number,
        exhausted.reasons,
    )


# ---------------------------------------------------------------------------
# Backward-compatibility aliases (pre-#551 public names).
#
# The canonical names carry the ``Error`` suffix (ruff N818 / PEP 8). The
# historical names below are retained INDEFINITELY as aliases bound to the
# exact same class object: ``Old is NewError`` is True, so old imports keep
# resolving and ``except Old`` catches an instance raised as ``NewError`` and
# vice versa. Do not remove these aliases.
# ---------------------------------------------------------------------------
GoalCancellationRequested = GoalCancellationRequestedError
GoalDeadlineExpired = GoalDeadlineExpiredError
