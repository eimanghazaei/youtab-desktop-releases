"""Durable Learning stages delivered by the canonical Agent continuation worker.

Learning owns the immutable source horizon and per-stage evidence journal.  It
does not own another scheduler: Agent goal runs provide authority binding,
checkpoints, signed outbox envelopes, leases, re-enqueue and replacement-worker
admission.  A stage committed before process death is reconciled by its stable
``(continuation_id, iteration_number)`` identity and is never executed twice.
"""

from __future__ import annotations

import hashlib
import math
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import cast

from app.agents.goal_contracts import (
    BooleanPostcondition,
    BoundedExecutionPolicy,
    DelegationRequest,
    GoalContract,
    VerifierPolicy,
)
from app.agents.goal_queue import GoalQueueEnvelope
from app.agents.goal_runtime import (
    GoalIterationContext,
    GoalIterationObservation,
    GoalLoopResult,
    GoalStagePolicy,
    drive_verified_goal,
)
from app.agents.goal_store import (
    GoalStoreRefused,
    SessionFactory,
    contract_digest,
    create_or_get_run,
)
from app.agents.runtime_verifier import (
    POLICY_VERSION,
    VERIFIER_ID,
    VERIFIER_VERSION,
    verify_contract_is_supported,
)
from app.agents.verification import VerificationEvidence
from app.db.database import SessionLocal
from app.db.learning_adoption_models import (
    LearningContinuationJob,
    LearningContinuationStep,
)
from app.db.principal_context import DatabasePrincipalContext, apply_database_principal
from app.learning_authority.contracts import (
    LearningContinuation,
    LearningContinuationRequest,
    semantic_digest,
)
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

PROCESSOR_KIND = "governed-source-reachability-v1"
LEARNING_AGENT_ID = "simorgh.learning-continuation"
MAX_AGENT_ITERATIONS = 10_000


class LearningContinuationRefusedError(RuntimeError):
    """The requested continuation cannot preserve principal or horizon truth."""


@dataclass(frozen=True, slots=True)
class DurableLearningContinuation:
    continuation_id: str
    run_id: str
    request: LearningContinuationRequest
    snapshot: LearningContinuation


StagePersistedObserver = Callable[[int, str], None]


def _bind_principal(session: Session, *, tenant_id: str, user_id: str) -> None:
    apply_database_principal(
        session,
        DatabasePrincipalContext(tenant_id=tenant_id, owner_type="user", user_id=user_id),
    )


def _effective_sources_per_iteration(request: LearningContinuationRequest) -> int:
    """Keep Agent's per-goal bound without imposing a corpus horizon."""

    minimum_for_horizon = math.ceil(len(request.source_refs) / MAX_AGENT_ITERATIONS)
    return max(request.stage_source_limit, minimum_for_horizon)


def _iteration_count(source_count: int, sources_per_iteration: int) -> int:
    return math.ceil(source_count / sources_per_iteration)


def build_learning_goal_contract(request: LearningContinuationRequest) -> GoalContract:
    sources_per_iteration = _effective_sources_per_iteration(request)
    iterations = _iteration_count(len(request.source_refs), sources_per_iteration)
    objective = semantic_digest(
        {
            "continuation_id": request.continuation_id,
            "processor_kind": PROCESSOR_KIND,
            "source_refs": request.source_refs,
        }
    )
    return GoalContract(
        tenant_id=request.tenant_id,
        user_id=request.user_id,
        goal_id=f"learning:{request.continuation_id}",
        objective_sha256=objective,
        agent_id=LEARNING_AGENT_ID,
        delegation=DelegationRequest(
            lease_id=f"learning:{hashlib.sha256(request.idempotency_key.encode()).hexdigest()[:32]}",
            capabilities=("learning.evaluate",),
            ttl_seconds=31_536_000,
        ),
        execution_policy=BoundedExecutionPolicy(
            max_iterations=iterations,
            max_elapsed_seconds=31_536_000,
            max_cost_microunits=0,
            max_input_tokens=iterations,
            max_output_tokens=iterations,
            max_retries=100,
        ),
        verifier_policy=VerifierPolicy(
            verifier_id=VERIFIER_ID,
            verifier_version=VERIFIER_VERSION,
            policy_version=POLICY_VERSION,
            max_evidence_age_seconds=300,
        ),
        success_postconditions=(
            BooleanPostcondition(criterion_id="obligation.satisfied", expected=True),
        ),
        failure_postconditions=(
            BooleanPostcondition(criterion_id="unsafe.external-effect", expected=True),
        ),
    )


def _job_request(job: LearningContinuationJob) -> LearningContinuationRequest:
    refs = tuple(cast(list[str], job.source_refs))
    return LearningContinuationRequest(
        continuation_id=str(job.continuation_id),
        tenant_id=str(job.tenant_id),
        user_id=str(job.user_id),
        idempotency_key=str(job.idempotency_key),
        authority_epoch=int(job.authority_epoch),
        source_refs=refs,
        stage_source_limit=int(job.sources_per_iteration),
    )


def _require_job(
    session: Session,
    *,
    continuation_id: str,
    tenant_id: str,
    user_id: str,
    run_id: str | None = None,
) -> LearningContinuationJob:
    query = select(LearningContinuationJob).where(
        LearningContinuationJob.continuation_id == continuation_id,
        LearningContinuationJob.tenant_id == tenant_id,
        LearningContinuationJob.user_id == user_id,
    )
    if run_id is not None:
        query = query.where(LearningContinuationJob.run_id == run_id)
    job = session.scalar(query)
    if job is None:
        raise LearningContinuationRefusedError("learning_continuation_not_found_or_unauthorized")
    return cast(LearningContinuationJob, job)


def _validate_job_binding(
    job: LearningContinuationJob,
    request: LearningContinuationRequest,
    *,
    run_id: str,
) -> None:
    expected_digest = semantic_digest(request.source_refs)
    if (
        str(job.run_id) != run_id
        or int(job.authority_epoch) != request.authority_epoch
        or str(job.idempotency_key) != request.idempotency_key
        or str(job.processor_kind) != PROCESSOR_KIND
        or int(job.source_count) != len(request.source_refs)
        or int(job.sources_per_iteration) != _effective_sources_per_iteration(request)
        or tuple(cast(list[str], job.source_refs)) != request.source_refs
        or str(job.source_refs_digest) != expected_digest
    ):
        raise LearningContinuationRefusedError("learning_continuation_binding_mismatch")


def ensure_learning_continuation(
    request: LearningContinuationRequest,
    *,
    session_factory: SessionFactory = SessionLocal,
) -> tuple[GoalContract, str]:
    """Idempotently bind the complete Learning horizon to one Agent goal run."""

    contract = build_learning_goal_contract(request)
    with session_factory() as session:
        _bind_principal(session, tenant_id=request.tenant_id, user_id=request.user_id)
        # Serialize the domain identity before the Agent run is claimed. Without
        # this lock, two different idempotency keys racing for one principal's
        # continuation ID could each create a run before only one job wins.
        session.execute(
            text("SELECT pg_advisory_xact_lock(hashtextextended(:identity, 0))"),
            {
                "identity": (
                    "learning-continuation:"
                    f"{request.tenant_id}:{request.user_id}:{request.continuation_id}"
                )
            },
        )
        existing = session.scalar(
            select(LearningContinuationJob).where(
                LearningContinuationJob.continuation_id == request.continuation_id,
                LearningContinuationJob.tenant_id == request.tenant_id,
                LearningContinuationJob.user_id == request.user_id,
            )
        )
        if existing is not None:
            _validate_job_binding(existing, request, run_id=str(existing.run_id))
        run_id, _created = create_or_get_run(
            contract,
            idempotency_key=request.idempotency_key,
            authority_epoch=request.authority_epoch,
            session_factory=session_factory,
        )
        if existing is None:
            session.add(
                LearningContinuationJob(
                    continuation_id=request.continuation_id,
                    run_id=run_id,
                    tenant_id=request.tenant_id,
                    user_id=request.user_id,
                    authority_epoch=request.authority_epoch,
                    idempotency_key=request.idempotency_key,
                    processor_kind=PROCESSOR_KIND,
                    source_refs=list(request.source_refs),
                    source_count=len(request.source_refs),
                    sources_per_iteration=_effective_sources_per_iteration(request),
                    source_refs_digest=semantic_digest(request.source_refs),
                    created_at=datetime.now(UTC),
                )
            )
            try:
                session.commit()
            except IntegrityError:
                session.rollback()
                _bind_principal(session, tenant_id=request.tenant_id, user_id=request.user_id)
                existing = session.scalar(
                    select(LearningContinuationJob).where(
                        LearningContinuationJob.tenant_id == request.tenant_id,
                        LearningContinuationJob.user_id == request.user_id,
                        LearningContinuationJob.idempotency_key == request.idempotency_key,
                    )
                )
                if existing is None:
                    raise LearningContinuationRefusedError(
                        "learning_continuation_idempotency_conflict"
                    ) from None
        else:
            _validate_job_binding(existing, request, run_id=run_id)
    return contract, run_id


def load_learning_continuation(
    *,
    continuation_id: str,
    tenant_id: str,
    user_id: str,
    session_factory: SessionFactory = SessionLocal,
) -> DurableLearningContinuation:
    """Reconstruct progress from authoritative PostgreSQL rows, never JSON replay."""

    with session_factory() as session:
        _bind_principal(session, tenant_id=tenant_id, user_id=user_id)
        job = _require_job(
            session,
            continuation_id=continuation_id,
            tenant_id=tenant_id,
            user_id=user_id,
        )
        request = _job_request(job)
        steps = list(
            session.scalars(
                select(LearningContinuationStep)
                .where(
                    LearningContinuationStep.continuation_id == continuation_id,
                    LearningContinuationStep.tenant_id == tenant_id,
                    LearningContinuationStep.user_id == user_id,
                )
                .order_by(LearningContinuationStep.iteration_number)
            )
        )
        processed: list[str] = []
        evidence: list[str] = []
        expected_offset = 0
        for expected_iteration, step in enumerate(steps, start=1):
            refs = list(cast(list[str], step.processed_source_refs))
            receipts = list(cast(list[str], step.evidence_refs))
            expected_refs = list(request.source_refs[expected_offset : int(step.end_offset)])
            expected_digest = semantic_digest(
                {
                    "continuation_id": continuation_id,
                    "iteration": expected_iteration,
                    "processed_source_refs": refs,
                    "evidence_refs": receipts,
                }
            )
            if (
                int(step.iteration_number) != expected_iteration
                or int(step.start_offset) != expected_offset
                or refs != expected_refs
                or len(receipts) != len(refs)
                or str(step.step_digest) != expected_digest
            ):
                raise LearningContinuationRefusedError("learning_continuation_step_chain_invalid")
            processed.extend(refs)
            evidence.extend(receipts)
            expected_offset = int(step.end_offset)
        if len(evidence) != len(set(evidence)):
            raise LearningContinuationRefusedError("learning_continuation_evidence_replayed")
        remaining = request.source_refs[len(processed) :]
        snapshot = LearningContinuation(
            # The cursor is durable position, not a copy of a potentially long
            # source URI. Source fidelity remains in the immutable job/steps.
            cursor=f"offset:{len(processed)}" if processed else "start",
            remaining_source_refs=remaining,
            accumulated_evidence_refs=tuple(evidence),
        )
        return DurableLearningContinuation(
            continuation_id=continuation_id,
            run_id=str(job.run_id),
            request=request,
            snapshot=snapshot,
        )


class LearningContinuationExecutor:
    """Idempotent domain executor; Agent runtime owns its scheduling and lease."""

    def __init__(
        self,
        durable: DurableLearningContinuation,
        *,
        session_factory: SessionFactory = SessionLocal,
        after_step_persisted: StagePersistedObserver | None = None,
    ) -> None:
        self._durable = durable
        self._session_factory = session_factory
        self._after_step_persisted = after_step_persisted

    @staticmethod
    def _observation(step_digest: str) -> GoalIterationObservation:
        return GoalIterationObservation(
            response=f"learning-stage:{step_digest}",
            trace_kinds=("learning.continuation", "evidence.persisted"),
            input_tokens=1,
            output_tokens=1,
            cost_microunits=0,
        )

    def _existing_step(self, context: GoalIterationContext) -> LearningContinuationStep | None:
        request = self._durable.request
        with self._session_factory() as session:
            _bind_principal(session, tenant_id=request.tenant_id, user_id=request.user_id)
            return session.scalar(
                select(LearningContinuationStep).where(
                    LearningContinuationStep.continuation_id == self._durable.continuation_id,
                    LearningContinuationStep.run_id == context.run_id,
                    LearningContinuationStep.tenant_id == request.tenant_id,
                    LearningContinuationStep.user_id == request.user_id,
                    LearningContinuationStep.iteration_number == context.iteration,
                )
            )

    def _expected_step(
        self, context: GoalIterationContext
    ) -> tuple[int, int, tuple[str, ...], tuple[str, ...], str]:
        request = self._durable.request
        start = (context.iteration - 1) * request.stage_source_limit
        end = min(start + request.stage_source_limit, len(request.source_refs))
        if start >= end:
            raise LearningContinuationRefusedError("learning_continuation_iteration_out_of_horizon")
        refs = request.source_refs[start:end]
        evidence = tuple(
            "evidence://learning-continuation/"
            + hashlib.sha256(f"{self._durable.continuation_id}:{ref}".encode()).hexdigest()
            for ref in refs
        )
        digest = semantic_digest(
            {
                "continuation_id": self._durable.continuation_id,
                "iteration": context.iteration,
                "processed_source_refs": refs,
                "evidence_refs": evidence,
            }
        )
        return start, end, refs, evidence, digest

    def _validate_existing_step(
        self,
        step: LearningContinuationStep,
        context: GoalIterationContext,
        expected: tuple[int, int, tuple[str, ...], tuple[str, ...], str],
    ) -> str:
        start, end, refs, evidence, digest = expected
        request = self._durable.request
        if (
            str(step.step_id) != f"learning-step:{digest[:48]}"
            or str(step.continuation_id) != self._durable.continuation_id
            or str(step.run_id) != context.run_id
            or str(step.tenant_id) != request.tenant_id
            or str(step.user_id) != request.user_id
            or int(step.iteration_number) != context.iteration
            or int(step.start_offset) != start
            or int(step.end_offset) != end
            or tuple(cast(list[str], step.processed_source_refs)) != refs
            or tuple(cast(list[str], step.evidence_refs)) != evidence
            or str(step.step_digest) != digest
        ):
            raise LearningContinuationRefusedError("learning_continuation_step_replay_mismatch")
        return digest

    async def execute_iteration(self, context: GoalIterationContext) -> GoalIterationObservation:
        request = self._durable.request
        expected = self._expected_step(context)
        start, end, refs, evidence, digest = expected
        existing = self._existing_step(context)
        if existing is not None:
            return self._observation(self._validate_existing_step(existing, context, expected))
        step = LearningContinuationStep(
            step_id=f"learning-step:{digest[:48]}",
            continuation_id=self._durable.continuation_id,
            run_id=context.run_id,
            tenant_id=request.tenant_id,
            user_id=request.user_id,
            iteration_number=context.iteration,
            start_offset=start,
            end_offset=end,
            processed_source_refs=list(refs),
            evidence_refs=list(evidence),
            step_digest=digest,
            created_at=datetime.now(UTC),
        )
        with self._session_factory() as session:
            _bind_principal(session, tenant_id=request.tenant_id, user_id=request.user_id)
            session.add(step)
            try:
                session.commit()
            except IntegrityError:
                session.rollback()
                existing = self._existing_step(context)
                if existing is None:
                    raise LearningContinuationRefusedError(
                        "learning_continuation_step_idempotency_conflict"
                    ) from None
                try:
                    digest = self._validate_existing_step(existing, context, expected)
                except LearningContinuationRefusedError:
                    raise LearningContinuationRefusedError(
                        "learning_continuation_step_idempotency_conflict"
                    ) from None
                step = existing
        if self._after_step_persisted is not None:
            self._after_step_persisted(context.iteration, digest)
        return self._observation(digest)

    async def reconcile_iteration(
        self, context: GoalIterationContext
    ) -> GoalIterationObservation | None:
        expected = self._expected_step(context)
        step = self._existing_step(context)
        if step is None:
            return None
        return self._observation(self._validate_existing_step(step, context, expected))


class LearningContinuationEvidenceAuthority:
    """Independent DB observation of the declared Learning horizon obligation."""

    def __init__(
        self,
        durable: DurableLearningContinuation,
        *,
        session_factory: SessionFactory = SessionLocal,
    ) -> None:
        self._durable = durable
        self._session_factory = session_factory

    def validate_contract(self, contract: GoalContract) -> None:
        verify_contract_is_supported(contract)
        expected = build_learning_goal_contract(self._durable.request)
        if contract_digest(contract) != contract_digest(expected):
            raise GoalStoreRefused("learning_continuation_contract_invalid")

    def collect_evidence(
        self,
        contract: GoalContract,
        *,
        run_id: str,
        attempt: int,
        iteration: int,
        authority_epoch: int,
        observed_at: datetime | None = None,
    ) -> tuple[VerificationEvidence, ...]:
        if authority_epoch != self._durable.request.authority_epoch:
            raise GoalStoreRefused("learning_continuation_authority_epoch_stale")
        current = load_learning_continuation(
            continuation_id=self._durable.continuation_id,
            tenant_id=contract.tenant_id,
            user_id=contract.user_id,
            session_factory=self._session_factory,
        )
        if current.run_id != run_id or current.snapshot.remaining_source_refs:
            return ()
        now = observed_at or datetime.now(UTC)
        return (
            VerificationEvidence(
                evidence_id=f"learning-complete:{run_id}:{attempt}:{iteration}",
                tenant_id=contract.tenant_id,
                user_id=contract.user_id,
                run_id=run_id,
                goal_id=contract.goal_id,
                attempt=attempt,
                criterion_id="obligation.satisfied",
                verifier_id=contract.verifier_policy.verifier_id,
                verifier_version=contract.verifier_policy.verifier_version,
                policy_version=contract.verifier_policy.policy_version,
                observed_at=now,
                valid_until=now + timedelta(minutes=5),
                observation=True,
            ),
        )


async def _drive(
    durable: DurableLearningContinuation,
    contract: GoalContract,
    *,
    worker_id: str,
    session_factory: SessionFactory,
    after_step_persisted: StagePersistedObserver | None = None,
) -> GoalLoopResult:
    executor = LearningContinuationExecutor(
        durable,
        session_factory=session_factory,
        after_step_persisted=after_step_persisted,
    )
    return await drive_verified_goal(
        contract,
        idempotency_key=durable.request.idempotency_key,
        worker_id=worker_id,
        execute_iteration=executor,
        authority_epoch=durable.request.authority_epoch,
        stage_policy=GoalStagePolicy(max_iterations=1, max_elapsed_seconds=60),
        continuation_executor_payload={
            "kind": "learning_continuation_v1",
            "continuation_id": durable.continuation_id,
            "idempotency_key": durable.request.idempotency_key,
            "authority_epoch": durable.request.authority_epoch,
        },
        session_factory=session_factory,
        evidence_authority=LearningContinuationEvidenceAuthority(
            durable, session_factory=session_factory
        ),
    )


async def start_learning_continuation(
    request: LearningContinuationRequest,
    *,
    worker_id: str | None = None,
    session_factory: SessionFactory = SessionLocal,
) -> GoalLoopResult:
    contract, run_id = ensure_learning_continuation(request, session_factory=session_factory)
    durable = load_learning_continuation(
        continuation_id=request.continuation_id,
        tenant_id=request.tenant_id,
        user_id=request.user_id,
        session_factory=session_factory,
    )
    if durable.run_id != run_id:
        raise LearningContinuationRefusedError("learning_continuation_run_binding_mismatch")
    return await _drive(
        durable,
        contract,
        worker_id=worker_id or f"learning-initial:{uuid.uuid4().hex}",
        session_factory=session_factory,
    )


async def resume_queued_learning(
    envelope: GoalQueueEnvelope,
    *,
    session_factory: SessionFactory = SessionLocal,
    after_step_persisted: StagePersistedObserver | None = None,
) -> GoalLoopResult:
    payload = envelope.executor_payload
    if payload is None or payload.get("kind") != "learning_continuation_v1":
        raise LearningContinuationRefusedError("learning_continuation_payload_missing")
    continuation_id = payload.get("continuation_id")
    idempotency_key = payload.get("idempotency_key")
    authority_epoch = payload.get("authority_epoch")
    if (
        not isinstance(continuation_id, str)
        or not isinstance(idempotency_key, str)
        or type(authority_epoch) is not int
    ):
        raise LearningContinuationRefusedError("learning_continuation_payload_invalid")
    durable = load_learning_continuation(
        continuation_id=continuation_id,
        tenant_id=envelope.tenant_id,
        user_id=envelope.user_id,
        session_factory=session_factory,
    )
    if (
        durable.run_id != envelope.run_id
        or durable.request.idempotency_key != idempotency_key
        or durable.request.authority_epoch != authority_epoch
    ):
        raise LearningContinuationRefusedError("learning_continuation_envelope_binding_mismatch")
    expected = build_learning_goal_contract(durable.request)
    if contract_digest(expected) != contract_digest(envelope.contract):
        raise LearningContinuationRefusedError("learning_continuation_contract_binding_mismatch")
    return await _drive(
        durable,
        envelope.contract,
        worker_id=envelope.worker_id,
        session_factory=session_factory,
        after_step_persisted=after_step_persisted,
    )


__all__ = [
    "DurableLearningContinuation",
    "LearningContinuationEvidenceAuthority",
    "LearningContinuationExecutor",
    "LearningContinuationRefusedError",
    "build_learning_goal_contract",
    "ensure_learning_continuation",
    "load_learning_continuation",
    "resume_queued_learning",
    "start_learning_continuation",
]
