"""Read one committed provider measurement bound to a frozen retail hold."""

import hashlib
import hmac

from app.brain.contracts import BrainRequest
from app.brain.ledger_hashchain import verify_hash_chain_rows
from app.db.brain_models import BrainRun, BrainTraceEventRow
from app.db.usage_ledger_models import UsageReservation
from app.youtab_chat.code_first import calculate, isolated_user_history
from sqlalchemy import select
from sqlalchemy.orm import Session

from .contracts import ProviderUsage, ReservationState, UsageRefusalCode, UsageRefused

_MAX_RESPONSE_CHARS = 8_388_608


def require_reported_model_turn(
    db: Session, *, reservation: UsageReservation, billing_account_id: str,
    request: BrainRequest, estimated_usage: ProviderUsage, candidate_response: str,
) -> tuple[int, int, int, int]:
    """Match candidate bytes to closure, then return measured counts; never task approval.

    The caller holds the account lock. Completion already includes reasoning.
    """
    from .reservation import _fingerprint

    def refuse() -> None:
        raise UsageRefused(UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "retail model receipt unavailable")

    if not isinstance(candidate_response, str) or not candidate_response or len(candidate_response) > _MAX_RESPONSE_CHARS:
        refuse()
    try:
        candidate_digest = hashlib.sha256(candidate_response.encode("utf-8")).hexdigest()
    except UnicodeEncodeError:
        refuse()

    run_id = reservation.correlation_id
    run = db.get(BrainRun, run_id) if run_id else None
    expected_fingerprint = _fingerprint({
        "profile_id": reservation.profile_id,
        "operation": reservation.operation,
        "engine_id": reservation.engine_id,
        "correlation_id": run_id,
        "retail_code_only": False,
        "estimated_usage": {
            "input": estimated_usage.total_input_tokens,
            "output": estimated_usage.output_tokens,
            "reasoning": estimated_usage.reasoning_tokens,
            "image": estimated_usage.image_units,
            "audio": estimated_usage.audio_units,
            "file": estimated_usage.file_processing_units,
            "tools": estimated_usage.tool_calls,
            "steps": estimated_usage.agent_steps,
        },
    })
    if (
        reservation.retail_commercial_version_id is None
        or reservation.billing_account_id != billing_account_id
        or reservation.state not in (ReservationState.RESERVED.value, ReservationState.SETTLED.value)
        or reservation.request_fingerprint != expected_fingerprint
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
        or run.outcome != "completed" or run.finished_at is None
        or not run.engine_ref
    ):
        refuse()

    rows = list(db.scalars(select(BrainTraceEventRow).where(
        BrainTraceEventRow.brain_run_id == run_id,
    ).order_by(BrainTraceEventRow.step_index)))
    if not rows or not verify_hash_chain_rows(run_id, rows).intact:
        refuse()
    steps = [row.step for row in rows]
    output_digest = (rows[-1].detail or {}).get("response_sha256")
    if any(steps.count(step) != 1 for step in (
        "run_opened", "engine_selected", "engine_invoked", "model_usage_reported", "run_closed",
    )) or not (
        steps.index("run_opened") == 0
        and (rows[0].detail or {}).get("request_sha256")
        == hashlib.sha256(request.utterance.encode("utf-8", "surrogatepass")).hexdigest()
        and (rows[0].detail or {}).get("single_text_context") is True
        and steps.index("engine_selected") < steps.index("engine_invoked")
        < steps.index("model_usage_reported") < steps.index("run_closed") == len(rows) - 1
    ) or (rows[-1].detail or {}).get("outcome") != "completed" or (
        type(output_digest) is not str or len(output_digest) != 64
        or any(char not in "0123456789abcdef" for char in output_digest)
        or not hmac.compare_digest(candidate_digest, output_digest)
    ):
        refuse()
    selected = rows[steps.index("engine_selected")].detail or {}
    receipt = rows[steps.index("model_usage_reported")].detail or {}
    if (
        selected.get("engine_ref") != run.engine_ref
        or receipt.get("engine_ref") != run.engine_ref
        or receipt.get("engine_id") != reservation.engine_id
        or receipt.get("source") != "provider_reported"
    ):
        refuse()
    keys = ("prompt_tokens", "completion_tokens", "cached_prompt_tokens", "reasoning_tokens")
    counts = tuple(receipt.get(key) for key in keys)
    if (
        any(type(value) is not int or value < 0 or value > 9_223_372_036_854_775_807
            for value in counts)
        or counts[0] + counts[1] == 0
        or counts[2] > counts[0] or counts[3] > counts[1]
    ):
        refuse()
    return counts


def require_verified_model_calculation(
    db: Session, *, reservation: UsageReservation, billing_account_id: str,
    request: BrainRequest, estimated_usage: ProviderUsage, candidate_response: str,
) -> tuple[int, int, int, int]:
    """Verify one exact whole-request calculation after binding measured model output."""
    counts = require_reported_model_turn(
        db, reservation=reservation, billing_account_id=billing_account_id,
        request=request, estimated_usage=estimated_usage,
        candidate_response=candidate_response,
    )
    try:
        expected = calculate(request.utterance)
    except (ArithmeticError, TypeError, ValueError, RecursionError):
        expected = None
    if (
        request.has_attachments
        or (request.native_history and not isolated_user_history(
            request.native_history, request.utterance,
        ))
        or expected is None or candidate_response != expected
    ):
        raise UsageRefused(
            UsageRefusalCode.GOVERNANCE_UNAVAILABLE,
            "retail model calculation unverified",
        )
    return counts
