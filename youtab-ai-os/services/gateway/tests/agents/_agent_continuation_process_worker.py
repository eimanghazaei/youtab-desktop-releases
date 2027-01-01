"""Replacement-process harness for Agent continuation crash reconciliation."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

from app.agents.goal_queue import GoalContinuationWorker, GoalQueueEnvelope
from app.agents.goal_runtime import (
    GoalEffectReceiptBinding,
    GoalIterationContext,
    GoalIterationObservation,
    GoalStagePolicy,
    drive_verified_goal,
)
from app.agents.verification import GoalVerificationStatus
from app.db.model_registry import register_all_models
from app.effects.db_models import (
    EffectApprovalConsumptionRow,
    EffectApprovalRequestRow,
    EffectAttemptRow,
    EffectIntentRow,
    EffectReceiptRow,
)
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from tests.agents.runtime_evidence import LocalTestRuntimeObservationEvidenceAuthority


def _digest(character: str) -> str:
    return character * 64


class ProcessEffectExecutor:
    def __init__(self, factory, *, mode: str, handshake: Path, authority) -> None:
        self._factory = factory
        self._mode = mode
        self._handshake = handshake
        self._authority = authority

    def _observation(self, binding: GoalEffectReceiptBinding) -> GoalIterationObservation:
        self._authority.record_executor_observation(response="done", trace_kinds=("answer",))
        return GoalIterationObservation(
            response="done",
            trace_kinds=("answer",),
            input_tokens=10,
            output_tokens=10,
            cost_microunits=10,
            effect=binding,
        )

    async def execute_iteration(self, context: GoalIterationContext) -> GoalIterationObservation:
        if self._mode != "crash":
            raise AssertionError("replacement worker attempted the external effect again")
        now = datetime.now(UTC)
        intent_id = f"intent-{uuid.uuid4().hex}"
        request_id = f"request-{uuid.uuid4().hex}"
        consumption_id = f"consumption-{uuid.uuid4().hex}"
        attempt_id = f"attempt-{uuid.uuid4().hex}"
        receipt_id = f"receipt-{uuid.uuid4().hex}"
        intent_digest = _digest("4")
        expires = now + timedelta(minutes=10)
        with self._factory() as db:
            from app.agents.goal_db_models import AgentGoalRun

            run = db.get(AgentGoalRun, context.run_id)
            assert run is not None
            db.add(
                EffectApprovalRequestRow(
                    id=request_id,
                    tenant_id=run.tenant_id,
                    principal_user_id=run.user_id,
                    proposal_id=f"proposal-{uuid.uuid4().hex}",
                    intent_id=intent_id,
                    authorization_kind="machine_policy",
                    intent_digest=intent_digest,
                    policy_epoch="policy-v1",
                    delegation_authority_epoch=str(run.authority_epoch),
                    reviewer_authority_epoch="not-applicable",
                    machine_authority_id="continuation-test-machine",
                    machine_authority_version="1",
                    expires_at=expires,
                    reviewer_role_ids=[],
                    reviewer_user_ids=[],
                    draft_payload={},
                    created_at=now,
                )
            )
            # The production schema binds the complete authorization tuple with
            # a composite FK; make the durable approval visible before its
            # consumption rather than relying on ORM relationship ordering.
            db.flush()
            db.add(
                EffectApprovalConsumptionRow(
                    id=consumption_id,
                    tenant_id=run.tenant_id,
                    approval_request_id=request_id,
                    intent_id=intent_id,
                    authorization_kind="machine_policy",
                    authorization_actor_id="continuation-test-machine",
                    reviewer_user_id=None,
                    reviewer_role_id=None,
                    decision="machine_authorized",
                    intent_digest=intent_digest,
                    policy_epoch="policy-v1",
                    delegation_authority_epoch=str(run.authority_epoch),
                    reviewer_authority_epoch="not-applicable",
                    machine_authority_id="continuation-test-machine",
                    machine_authority_version="1",
                    approval_expires_at=expires,
                    consumed_at=now,
                )
            )
            db.flush()
            db.add(
                EffectIntentRow(
                    id=intent_id,
                    tenant_id=run.tenant_id,
                    principal_user_id=run.user_id,
                    actor_kind="agent",
                    actor_id=run.agent_id,
                    agent_id=run.agent_id,
                    agent_goal_run_id=run.id,
                    delegation_lease_id=run.delegation_lease_id,
                    delegation_epoch="delegation-v1",
                    operation_key="continuation.effect",
                    operation_version="1",
                    effect_kind="continuation-test-effect",
                    schema_id="continuation-test-v1",
                    schema_version="1",
                    resource_ref="test-resource",
                    resource_version="1",
                    arguments_ref="test-arguments",
                    arguments_digest=_digest("1"),
                    capability="test-effect",
                    delegation_authority_epoch=str(run.authority_epoch),
                    policy_epoch="policy-v1",
                    adapter_id="continuation-test-adapter",
                    adapter_version="1",
                    credential_scope_ref="test-credential",
                    credential_version="1",
                    risk="low",
                    budget_microunits=10,
                    preconditions_ref="test-preconditions",
                    preconditions_digest=_digest("2"),
                    postconditions_ref="test-postconditions",
                    postconditions_digest=_digest("3"),
                    reversibility="reversible",
                    approval_required=True,
                    approval_request_id=request_id,
                    approval_consumption_id=consumption_id,
                    approval_effect_digest=intent_digest,
                    approval_policy_epoch="policy-v1",
                    approval_delegation_authority_epoch=str(run.authority_epoch),
                    approval_reviewer_authority_epoch="not-applicable",
                    authorization_kind="machine_policy",
                    authorization_actor_id="continuation-test-machine",
                    machine_authority_id="continuation-test-machine",
                    machine_authority_version="1",
                    approval_expires_at=expires,
                    idempotency_key=context.effect_idempotency_key,
                    intent_digest=intent_digest,
                    max_attempts=1,
                    created_at=now,
                )
            )
            db.flush()
            attempt = EffectAttemptRow(
                id=attempt_id,
                intent_id=intent_id,
                tenant_id=run.tenant_id,
                operation_kind="forward",
                attempt_number=1,
                claim_version=1,
                state="dispatching",
                lease_owner="continuation-crash-worker",
                lease_token=uuid.uuid4().hex,
                lease_expires_at=now + timedelta(minutes=1),
                heartbeat_at=now,
                kill_switch_version=1,
                authority_checked_at=now,
                dispatch_started_at=now,
                started_at=now,
                updated_at=now,
            )
            db.add(attempt)
            db.flush()
            receipt = EffectReceiptRow(
                id=receipt_id,
                attempt_id=attempt_id,
                intent_id=intent_id,
                tenant_id=run.tenant_id,
                receipt_kind="dispatch_result",
                outcome="applied",
                adapter_name="continuation-test-adapter",
                adapter_version="1",
                receipt_number=1,
                provider_operation_ref=f"provider-{uuid.uuid4().hex}",
                provider_operation_ref_digest=_digest("7"),
                provider_receipt_digest=_digest("6"),
                observation_digest=_digest("5"),
                evidence_digest=_digest("8"),
                observed_at=now,
                created_at=now,
            )
            db.add(receipt)
            db.flush()
            attempt.state = "closed"
            attempt.terminal_receipt_id = receipt_id
            attempt.terminal_receipt_kind = "dispatch_result"
            attempt.terminal_outcome = "applied"
            attempt.closed_at = now
            attempt.updated_at = now
            db.commit()
        self._handshake.write_text(f"{intent_id}\n{receipt_id}\n", encoding="utf-8")
        os.kill(os.getpid(), signal.SIGKILL)
        raise AssertionError("SIGKILL returned")

    async def reconcile_iteration(
        self, context: GoalIterationContext
    ) -> GoalIterationObservation | None:
        with self._factory() as db:
            intent = db.scalar(
                select(EffectIntentRow).where(
                    EffectIntentRow.agent_goal_run_id == context.run_id,
                    EffectIntentRow.idempotency_key == context.effect_idempotency_key,
                )
            )
            if intent is None:
                return None
            receipt = db.scalar(
                select(EffectReceiptRow).where(
                    EffectReceiptRow.intent_id == intent.id,
                    EffectReceiptRow.outcome == "applied",
                )
            )
            if receipt is None:
                raise RuntimeError("effect outcome is unresolved")
            return self._observation(
                GoalEffectReceiptBinding(
                    intent_id=str(intent.id),
                    receipt_id=str(receipt.id),
                    evidence_digest=str(receipt.evidence_digest),
                )
            )


async def main() -> None:
    mode, handshake_text = sys.argv[1], sys.argv[2]
    engine = create_engine(os.environ["DATABASE_URL"], future=True)
    factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    authority = LocalTestRuntimeObservationEvidenceAuthority()
    executor = ProcessEffectExecutor(
        factory,
        mode=mode,
        handshake=Path(handshake_text),
        authority=authority,
    )

    async def handle(envelope: GoalQueueEnvelope) -> None:
        payload = envelope.executor_payload or {}
        result = await drive_verified_goal(
            envelope.contract,
            idempotency_key=str(payload["idempotency_key"]),
            worker_id=envelope.worker_id,
            execute_iteration=executor,
            stage_policy=GoalStagePolicy(max_iterations=10, max_elapsed_seconds=60),
            session_factory=factory,
            evidence_authority=authority,
            continuation_executor_payload=payload,
        )
        if result.status is GoalVerificationStatus.BLOCKED:
            raise RuntimeError(f"continuation blocked: {result.reasons}")

    worker = GoalContinuationWorker(
        handle,
        worker_id=f"replacement-process:{mode}:{uuid.uuid4().hex}",
        session_factory=factory,
    )
    handled = await worker.run_once()
    if not handled:
        raise RuntimeError("no continuation was available")
    if mode == "resume":
        Path(handshake_text).write_text("resumed\n", encoding="utf-8")
    engine.dispose()


if __name__ == "__main__":
    register_all_models()
    asyncio.run(main())
