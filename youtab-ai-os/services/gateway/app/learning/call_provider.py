"""Phase 4.8 fix — delegate to ``service.place_call`` so a
``voice_calls`` row is created BEFORE the Twilio TwiML webhook fires.

Previously this module called ``TwilioProvider().call(...)`` directly,
which talked to Twilio's API but never created the durable row that
the TwiML webhook looks up by ``call_id``. Result: webhook returned
``hangup_twiml('Call not recognised.')`` and the caller heard 3-10
seconds of silence before the line dropped.

Now we route through ``app.voice.service.place_call`` so the row +
provider dispatch happen in one transaction and the TwiML callback
finds the call.
"""

from __future__ import annotations

from typing import Any

from app.voice.service import DEFAULT_LANGUAGE_CODE, DEFAULT_VOICE_ID, place_call


def execute_call(
    *,
    tenant_id: str,
    user_id: str,
    contact_name: str,
    phone_number: str,
    message: str,
    voice_id: str = DEFAULT_VOICE_ID,
    from_number: str | None = None,  # back-compat; ignored
    display_name: str | None = None,
    language: str = DEFAULT_LANGUAGE_CODE,
    caller_id_mode: str = "user",
    agent_call_task_id: str | None = None,
    idempotency_key: str | None = None,
    agent_name: str = "planner",
) -> dict[str, Any]:
    """Place an outbound call through the proper voice service.

    Returns the ``place_call`` result dict (call_id, status,
    external_call_sid, recording_consent, etc.). The Twilio TwiML
    webhook can now find the call by id and route to the configured
    branch (stream / consent_prompt / record).

    ``from_number`` is accepted for backward compatibility but
    ignored — caller-ID is resolved per-tenant inside ``place_call``.
    ``contact_name`` is not used by ``place_call`` either; kept for
    API stability.
    """
    del contact_name, from_number  # not consumed by place_call
    return place_call(
        tenant_id=tenant_id,
        user_id=user_id,
        to_number=phone_number,
        message=message,
        voice_id=voice_id,
        language=language,
        caller_id_mode=caller_id_mode,
        display_name_override=display_name,
        agent_call_task_id=agent_call_task_id,
        idempotency_key=idempotency_key,
        agent_name=agent_name,
    )


def place_agent_call_task(task: Any) -> dict[str, Any]:
    """Place the real call for ``/v1/learning/agent-call-tasks/{id}/execute``.

    The side-effecting name is deliberate: callers must not mistake this for a
    simulator. Tenant and user identity come from the already scoped task row.
    The response is normalised to the shape ``execute_agent_call_task`` expects.
    """
    tenant_id = getattr(task, "org_id", "") or ""
    user_id = getattr(task, "user_id", "") or ""
    result = execute_call(
        tenant_id=tenant_id,
        user_id=user_id,
        contact_name=task.contact_name,
        phone_number=task.phone_number,
        message=task.message,
        voice_id=task.voice_id or DEFAULT_VOICE_ID,
        language=getattr(task, "language", None) or DEFAULT_LANGUAGE_CODE,
        caller_id_mode=getattr(task, "caller_id_mode", "user") or "user",
        display_name=getattr(task, "caller_display_name", None),
        agent_call_task_id=task.id,
        idempotency_key=f"agent-call-task:{task.id}",
    )
    # Normalise to the shape execute_agent_call_task expects. Missing reports
    # remain None so durable reconciliation can retry their generation.
    return {
        "status": result.get("status", "initiated"),
        "recording_url": result.get("recording_url"),
        "transcript": result.get("transcript") or result.get("transcription"),
        "report": result.get("report"),
    }
