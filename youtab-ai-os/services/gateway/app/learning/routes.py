import json
import uuid

from app.auth.dependencies import get_current_user, require_permission
from app.auth.permissions_catalog import PERM_AGENT_CALLS_EXECUTE
from app.core.problems import raise_problem
from app.db.database import SessionLocal
from app.db.learning_models import AgentCallTask, FeedbackSample
from app.i18n.languages import LanguageNotSupported, tts_voice_for
from app.i18n.preferences import validate_preference
from app.i18n.resolver import resolve_language
from app.learning.call_provider import place_agent_call_task
from app.learning.call_safety import (
    claim_agent_call_task,
    parse_scheduled_at,
    transition_agent_call_task_status,
)
from app.voice.caller_id import resolve_caller_id

# Deliberately the module-private verifier: it is the single implementation of
# Twilio's signature check, and the two webhooks below must not carry a second.
from app.voice.webhooks import _verify_request as verify_twilio_request
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel
from sqlalchemy.orm import Session

router = APIRouter(prefix="/v1/learning", tags=["learning"])

def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()

class FeedbackRequest(BaseModel):
    workspace_mode: str = "ask"
    prompt: str
    response: str | None = None
    feedback: str = "neutral"
    correction: str | None = None

class AgentCallRequest(BaseModel):
    contact_name: str
    phone_number: str
    message: str
    # Both default to None rather than to English. A hardcoded "en-US" here was
    # indistinguishable from a caller who deliberately chose English, so a
    # Persian user's Persian script was dialled out in an English voice and
    # nothing recorded that anyone had decided that. None means "not stated",
    # which lets the resolver fall through to the profile and then to the
    # script's own language.
    voice_id: str | None = None
    language: str | None = None
    caller_id_mode: str = "user"
    caller_display_name: str | None = None
    schedule_type: str = "now"
    scheduled_at: str | None = None
    consent_required: bool = True

@router.get("/voices")
async def list_voices():
    return {
        "voices": [
            {"id": "youtab_warm_female_en", "name": "Warm Natural Female English", "language": "en-US", "default": True},
            {"id": "youtab_warm_female_fa", "name": "Warm Natural Female Persian", "language": "fa-IR"},
            {"id": "youtab_warm_female_nl", "name": "Warm Natural Female Dutch", "language": "nl-NL"},
            {"id": "youtab_male_en", "name": "Natural Male English", "language": "en-US"},
            {"id": "youtab_male_fa", "name": "Natural Male Persian", "language": "fa-IR"},
            {"id": "youtab_male_nl", "name": "Natural Male Dutch", "language": "nl-NL"}
        ]
    }

@router.post("/feedback")
async def submit_feedback(req: FeedbackRequest, user=Depends(get_current_user), database: Session = Depends(db)):
    item = FeedbackSample(
        id=str(uuid.uuid4()),
        org_id=user["tenant_id"],
        user_id=user["user_id"],
        workspace_mode=req.workspace_mode,
        prompt=req.prompt,
        response=req.response,
        feedback=req.feedback,
        correction=req.correction,
        approved_for_training=False
    )
    database.add(item)
    database.commit()
    return {"success": True, "feedback_id": item.id}

@router.get("/feedback")
async def list_feedback(user=Depends(get_current_user), database: Session = Depends(db)):
    rows = database.query(FeedbackSample).filter(
        FeedbackSample.org_id == user["tenant_id"],
        FeedbackSample.user_id == user["user_id"],
    ).all()
    return {"samples": [
        {
            "id": r.id,
            "workspace_mode": r.workspace_mode,
            "prompt": r.prompt,
            "feedback": r.feedback,
            "approved_for_training": r.approved_for_training
        } for r in rows
    ]}

@router.post("/agent-call-tasks")
async def create_agent_call_task(
    req: AgentCallRequest,
    user=Depends(get_current_user),
    _authorized=Depends(require_permission(PERM_AGENT_CALLS_EXECUTE)),
    database: Session = Depends(db),
):
    org_id = user["tenant_id"]
    user_id = user["user_id"]

    if req.schedule_type not in {"now", "scheduled"}:
        raise_problem(
            status=422,
            type_slug="invalid-agent-call-schedule",
            detail="schedule_type must be 'now' or 'scheduled'.",
        )
    scheduled_at = None
    if req.schedule_type == "scheduled":
        scheduled = parse_scheduled_at(req.scheduled_at)
        if scheduled is None:
            raise_problem(
                status=422,
                type_slug="invalid-agent-call-schedule",
                detail="scheduled_at must be an ISO timestamp with an explicit timezone.",
            )
        scheduled_at = scheduled.isoformat()

    caller = resolve_caller_id(
        db=database,
        org_id=org_id,
        user_id=user_id,
        preferred_display_name=req.caller_display_name,
        caller_id_mode=req.caller_id_mode
    )

    if not caller["verified"]:
        return {
            "success": False,
            "detail": "caller_id_not_verified_or_active",
            "caller_id_required": True
        }

    # An explicit request language outranks the stored profile — the operator is
    # saying "this particular call is in Dutch" — and the script itself is the
    # detection input, so a Persian message dials out in Persian even when
    # nobody has ever set a preference.
    try:
        stated = validate_preference(req.language)
    except LanguageNotSupported:
        raise_problem(
            status=422,
            type_slug="language-not-supported",
            detail=(
                f"{req.language!r} is not a supported language. "
                "GET /v1/languages lists every accepted code."
            ),
        )
    decision = resolve_language(
        user_preference=stated or user.get("language"),
        message_text=req.message,
    )
    # Pair the voice with the language unless the caller picked one. An English
    # voice reading Persian text is not a degraded result, it is unintelligible.
    voice_id = req.voice_id or tts_voice_for(decision.code)

    task = AgentCallTask(
        id=str(uuid.uuid4()),
        org_id=org_id,
        user_id=user_id,
        contact_name=req.contact_name,
        phone_number=req.phone_number,
        message=req.message,
        voice_id=voice_id,
        language=decision.code,
        caller_id=caller["from_number"],
        caller_display_name=caller["display_name"],
        caller_id_mode=caller["caller_id_mode"],
        schedule_type=req.schedule_type,
        scheduled_at=scheduled_at,
        consent_required=req.consent_required,
        status="queued" if req.schedule_type == "scheduled" else "ready"
    )
    database.add(task)
    database.commit()
    return {
        "success": True,
        "task_id": task.id,
        "status": task.status,
        "voice_id": voice_id,
        "language": decision.code,
        "language_source": decision.source.value,
    }

@router.post("/agent-call-tasks/{task_id}/execute")
async def execute_agent_call_task(
    task_id: str,
    user=Depends(get_current_user),
    _authorized=Depends(require_permission(PERM_AGENT_CALLS_EXECUTE)),
    database: Session = Depends(db),
):
    task = claim_agent_call_task(
        database,
        AgentCallTask,
        task_id=task_id,
        tenant_id=user["tenant_id"],
        user_id=user["user_id"],
        allowed_statuses=("ready",),
    )
    if task is None:
        return {"success": False, "detail": "task_not_ready_or_not_found"}

    try:
        result = place_agent_call_task(task)
    except Exception:
        transition_agent_call_task_status(
            database,
            AgentCallTask,
            task_id=task.id,
            tenant_id=task.org_id,
            user_id=task.user_id,
            allowed_statuses=("calling",),
            new_status="dispatch_unknown",
        )
        raise

    report = json.dumps(result["report"]) if result["report"] is not None else None
    transition_agent_call_task_status(
        database,
        AgentCallTask,
        task_id=task.id,
        tenant_id=task.org_id,
        user_id=task.user_id,
        allowed_statuses=("calling",),
        new_status=result["status"],
        updates={
            AgentCallTask.recording_url: result["recording_url"],
            AgentCallTask.transcript: result["transcript"],
            AgentCallTask.report: report,
        },
    )

    return {
        "success": True,
        "task_id": task.id,
        "status": result["status"],
        "voice_id": task.voice_id,
        "recording_url": result["recording_url"],
        "transcript": result["transcript"],
        "report": result["report"]
    }

@router.get("/agent-call-tasks")
async def list_agent_call_tasks(
    user=Depends(get_current_user), database: Session = Depends(db)
):
    rows = database.query(AgentCallTask).filter(
        AgentCallTask.org_id == user["tenant_id"],
        AgentCallTask.user_id == user["user_id"],
    ).all()
    return {"tasks": [
        {
            "id": r.id,
            "contact_name": r.contact_name,
            "phone_number": r.phone_number,
            "status": r.status,
            "recording_url": r.recording_url,
            "transcript": r.transcript,
            "report": r.report,
            "consent_required": r.consent_required
        } for r in rows
    ]}

# ---------------------------------------------------------------------------
# Telephony webhooks
#
# These are kept, not removed, and they now carry the same trust anchor as the
# real ones in `app/voice/webhooks.py`: Twilio's HMAC-SHA1 signature over the
# public URL plus the sorted form parameters.
#
# Before, they accepted an arbitrary JSON body from anyone, verified nothing,
# and echoed it back. Nothing was written, so the exposure was reflection and
# log poisoning rather than state change — but a webhook that trusts its caller
# is one commit away from being a webhook that writes what its caller says.
#
# The verifier is imported rather than reimplemented. Two copies of a signature
# check drift, and the copy that drifts is the one nobody is looking at.
# ---------------------------------------------------------------------------


def _signed_form_or_403(ok: bool, params: dict[str, str]) -> dict[str, str]:
    if not ok:
        raise_problem(
            status=403,
            type_slug="webhook-signature-invalid",
            detail="request is not signed by Twilio",
        )
    return params


@router.post("/telephony/webhook/status")
async def telephony_status_webhook(request: Request):
    ok, params, _url = await verify_twilio_request(request)
    return {
        "success": True,
        "received": True,
        "type": "status",
        "payload": _signed_form_or_403(ok, params)
    }

@router.post("/telephony/webhook/recording")
async def telephony_recording_webhook(request: Request):
    ok, params, _url = await verify_twilio_request(request)
    return {
        "success": True,
        "received": True,
        "type": "recording",
        "payload": _signed_form_or_403(ok, params)
    }
