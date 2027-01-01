"""Fail-closed binding between one retail hold and a durable verified Brain turn."""

import hashlib
import hmac

from app.brain.contracts import BrainRequest, BrainResult, BrainTrace, BrainTraceEvent
from app.brain.ledger_hashchain import verify_hash_chain_rows
from app.db.brain_models import BrainRun, BrainTraceEventRow
from app.db.usage_ledger_models import UsageReservation
from app.youtab_chat.orm import YoutabChatMessage
from app.youtab_chat.result_writer import ResultWritingOptions, write_result
from sqlalchemy import select
from sqlalchemy.orm import Session

from .contracts import ReservationState, UsageRefusalCode, UsageRefused


def require_verified_code_turn(
    db: Session, *, reservation: UsageReservation, billing_account_id: str,
    request: BrainRequest, result: BrainResult
) -> None:
    """Check committed Brain evidence, never a caller's verification flag."""
    run = db.get(BrainRun, result.brain_run_id)
    if (
        reservation.retail_commercial_version_id is None
        or reservation.billing_account_id != billing_account_id
        or reservation.state not in (
            ReservationState.RESERVED.value, ReservationState.SETTLED.value
        )
        or not reservation.correlation_id
        or reservation.correlation_id != result.brain_run_id
        or reservation.principal_user_id is None
        or reservation.tenant_id != request.principal.tenant_id
        or reservation.principal_user_id != request.principal.user_id
        or request.principal.surface != "inference"
        or run is None
        or run.request_id != request.request_id
        or run.tenant_id != reservation.tenant_id
        or run.user_id != reservation.principal_user_id
        or run.session_id != request.principal.session_id
        or run.surface != request.principal.surface
        or run.outcome != "completed"
        or run.finished_at is None
        or run.engine_ref is not None
        or result.task_proof is None
        or result.task_proof.capability not in ("arithmetic.exact", "finance.irr", "business.read")
    ):
        raise UsageRefused(UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "retail code proof unavailable")

    rows = list(db.scalars(select(BrainTraceEventRow).where(
        BrainTraceEventRow.brain_run_id == run.brain_run_id
    ).order_by(BrainTraceEventRow.step_index)))
    if result.task_proof.capability == "business.read":
        proof = result.task_proof
        steps = [row.step for row in rows]
        messages = list(db.scalars(select(YoutabChatMessage).where(
            YoutabChatMessage.tenant_id == reservation.tenant_id,
            YoutabChatMessage.thread_id == proof.thread_id,
        ).order_by(YoutabChatMessage.sequence)))
        digest = lambda value: hashlib.sha256(value.encode()).hexdigest()
        verified = next((row.detail or {} for row in rows if row.step == "business_read_verified"), {})
        if (
            not rows or not verify_hash_chain_rows(run.brain_run_id, rows).intact
            or not request.principal.customer_key_id or request.principal.session_id
            or proof.customer_key_id != request.principal.customer_key_id
            or proof.account_session_id is not None
            or proof.brain_run_id != run.brain_run_id
            or proof.tenant_id != reservation.tenant_id
            or proof.user_id != reservation.principal_user_id
            or not proof.thread_id or proof.thread_id != request.thread_id
            or run.thread_id != proof.thread_id
            or request.native_history or request.has_attachments
            or result.decision is not None or result.memory_written
            or not result.content
            or not hmac.compare_digest(proof.request_sha256, digest(request.utterance))
            or not hmac.compare_digest(proof.response_sha256, digest(result.content))
            or len(messages) != 2
            or [message.sequence for message in messages] != [0, 1]
            or [message.role for message in messages] != ["user", "assistant"]
            or messages[0].content != request.utterance
            or messages[1].content != result.content
            or messages[1].model_name != "business.read"
            or steps.count("run_opened") != 1
            or steps.count("business_read_verified") != 1
            or steps.count("run_closed") != 1
            or steps[0] != "run_opened" or steps[-1] != "run_closed"
            or any(step in steps for step in (
                "engine_selected", "engine_invoked", "engine_failed", "model_usage_reported",
            ))
            or (rows[0].detail or {}).get("request_sha256") != proof.request_sha256
            or (rows[0].detail or {}).get("single_text_context") is not True
            or verified.get("source_id") != proof.source_id
            or verified.get("source_version") != proof.source_version
            or verified.get("primary_receipt_sha256") != proof.primary_receipt_sha256
            or verified.get("readback_receipt_sha256") != proof.readback_receipt_sha256
            or verified.get("response_sha256") != proof.response_sha256
            or (rows[-1].detail or {}).get("outcome") != "completed"
            or (rows[-1].detail or {}).get("task_proof") != proof.model_dump()
            or (rows[-1].detail or {}).get("response_sha256", proof.response_sha256) != proof.response_sha256
        ):
            raise UsageRefused(UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "retail code proof unavailable")
        return
    trace = BrainTrace(brain_run_id=run.brain_run_id, events=tuple(
        BrainTraceEvent(step_index=row.step_index, step=row.step, detail=row.detail or {},
                        occurred_at=row.occurred_at) for row in rows
    ))
    try:
        explanation = write_result(
            request=request, result=result, trace=trace, options=ResultWritingOptions()
        )
        if explanation.verification != "verified":
            raise ValueError("unverified_result")
    except (ValueError, KeyError, TypeError) as error:
        raise UsageRefused(
            UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "retail code proof unavailable"
        ) from error
