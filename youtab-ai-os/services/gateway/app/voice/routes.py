import re
from datetime import datetime
from typing import Any

from app.auth.dependencies import get_current_user, require_permission
from app.auth.permissions_catalog import PERM_AGENT_CALLS_EXECUTE
from app.db.database import SessionLocal
from app.db.learning_models import AgentCallTask
from app.db.managed_number_models import (
    ManagedNumberAssignment,
    ManagedPhoneNumber,
)
from app.db.voice_models import CompanyPhoneNumber, VerifiedPhoneNumber
from app.i18n import LanguageNotSupported, normalise_language
from app.i18n.languages import tts_voice_for
from app.i18n.resolver import resolve_language
from app.voice.call_agents import CALL_CAPABLE_AGENTS, DEFAULT_CALL_AGENT, is_call_capable
from app.voice.managed_numbers import (
    MANAGED_PLAN_CODES,
    ManagedNumberPoolEmpty,
    SubscriptionRequired,
    allocate_managed_number,
    has_managed_caller_id_entitlement,
)
from app.voice.preferences import get_preference, set_preference
from app.voice.service import (
    CALL_PAGE_LIMIT_DEFAULT,
    CALL_PAGE_LIMIT_MAX,
    CallIdempotencyConflictError,
    call_is_visible_to,
    get_call,
    is_call_staff,
    list_calls,
    place_call,
    read_scope_user_id,
    sync_agent_call_task_from_call,
)
from app.voice.streaming.bridge import handle_twilio_stream
from fastapi import APIRouter, Depends, HTTPException, Query, Request, WebSocket
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy.orm import Session

router = APIRouter(prefix="/v1/voice", tags=["voice"])


def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


class RegisterUserPhoneRequest(BaseModel):
    phone_number: str
    display_name: str | None = None
    default_for_user: bool = True


class RegisterCompanyPhoneRequest(BaseModel):
    phone_number: str
    display_name: str | None = None
    provider: str = "twilio"
    external_number_id: str | None = None
    default_for_org: bool = True


@router.post("/user-phone")
async def register_user_phone(
    req: RegisterUserPhoneRequest,
    user=Depends(get_current_user),
    database: Session = Depends(db),
):
    del req, user, database
    raise HTTPException(
        status_code=410,
        detail="use /v1/voice/verified-numbers/start and /check",
    )


@router.post("/company-phone")
async def register_company_phone(
    req: RegisterCompanyPhoneRequest,
    user=Depends(get_current_user),
    database: Session = Depends(db),
):
    del req, user, database
    raise HTTPException(
        status_code=410,
        detail="company caller IDs require an administrator-managed verification flow",
    )


class PlaceCallRequest(BaseModel):
    """Authenticated, tightly bounded outbound Agent Call request."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    to_number: str = Field(..., pattern=r"^\+[1-9]\d{7,14}$")
    message: str = Field(..., min_length=1, max_length=4096)
    # The brief for THIS call: what it is for, what to ask, how to answer
    # what the other side asks back. `message` is only the opening line.
    # Appended to the agent persona, never replacing it — so a tenant's
    # configured personality cannot be overwritten from a request body.
    call_instructions: str | None = Field(None, max_length=4096)
    # Both default to None rather than to English, so an omitted field means
    # "not stated" and can fall through to the caller's profile and then to the
    # language of the message itself. Defaulting to en-US here was
    # indistinguishable from a caller who chose English, which is how a Persian
    # user's Persian script came to be dialled out in an English voice.
    voice_id: str | None = Field(
        None,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    language: str | None = None
    # 'user'    — own verified personal number
    # 'company' — own verified company number
    # 'managed' — Youtab-provisioned number (subscription-gated)
    caller_id_mode: str = Field("user", pattern="^(user|company|managed)$")
    display_name: str | None = Field(None, max_length=128)
    agent_call_task_id: str | None = Field(None, max_length=128)
    # Phase 4.4: which registered agent drives the conversation. Defaults to
    # the seeded 'planner'. The DB-backed agent registry (Phase 2) defines
    # what's available; unknown names fail open to the default at runtime.
    agent_name: str = Field(
        DEFAULT_CALL_AGENT,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$",
    )
    # Body transport keeps browser preflight limited to the production
    # Cloudflare allow-list (Authorization + Content-Type). Native clients may
    # still use the standard Idempotency-Key header.
    idempotency_key: str | None = Field(
        None,
        min_length=16,
        max_length=128,
        pattern=r"^[A-Za-z0-9._:-]+$",
    )

    @field_validator("agent_name")
    @classmethod
    def _validate_agent(cls, value: str) -> str:
        """Only agents written for a spoken call may take one.

        Refused rather than silently defaulted to `planner`: a caller who asked
        for a specific agent and got a different one is the same class of
        substitution as a caller who asked for a company number and got a
        personal one. Both are answered the same way — say no.

        Enforced here rather than in the panel because this request arrived
        carrying `coding` whatever the dropdown offered. The API is the
        boundary; a client is not.
        """
        if not is_call_capable(value):
            raise ValueError(
                f"{value!r} is not available for calls. Its prompt is written for "
                f"text, not for a spoken phone call. Available: {sorted(CALL_CAPABLE_AGENTS)}."
            )
        return value

    @field_validator("language")
    @classmethod
    def _validate_language(cls, value: str | None) -> str | None:
        # None stays None — it means the caller did not state a language, which
        # is a different fact from choosing the default and must survive to the
        # resolver intact.
        if value is None:
            return None
        try:
            return normalise_language(value).code
        except LanguageNotSupported as exc:
            raise ValueError(str(exc)) from exc


#: HTTP status for each way `place_call` can refuse. Every one of these
#: previously came back **200**, because the endpoint returned the refusal dict
#: and FastAPI serialised it as a success — so a customer whose call was blocked
#: at the caller-ID gate received "200 OK" for a call that never reached Twilio.
#: Eight of those were placed on production on 2026-08-09 before anyone realised
#: the calls were being refused rather than failing.
#:
#: Split by who has to act, because that is the difference the status code
#: exists to carry:
#:
#:   402  the account must buy something — credit, or a subscription
#:   409  the account is configured wrong and the customer can fix it
#:   503  our managed-number subsystem failed; retrying may work
#:
#: 402 for `subscription_required` matches what `/managed-numbers/allocate`
#: already returns for the identical condition, so the two endpoints stop
#: disagreeing about what that refusal is.
BLOCKED_CALL_STATUS: dict[str, int] = {
    "no_credit": 402,
    "subscription_required": 402,
    "managed_number_not_assigned": 409,
    "caller_id_unverified": 409,
    "managed_number_error": 503,
}

#: An unrecognised refusal is still a refusal. The default exists so that adding
#: a sixth `ok: False` branch to the service without touching this table cannot
#: silently reintroduce a 200 — which is the whole defect, one release later.
BLOCKED_CALL_FALLBACK_STATUS = 409


#: `response_model=None` because the return type is now a union with a Response
#: subclass. FastAPI otherwise tries to build a response model from
#: `JSONResponse` and fails at import — and the honest annotation is the union:
#: this endpoint really does return either the service payload or that payload
#: wrapped in a non-200. Narrowing the annotation back to `dict` to satisfy the
#: type checker would be describing the old behaviour.
@router.post("/calls", response_model=None)
async def place_call_endpoint(
    req: PlaceCallRequest,
    request: Request,
    user=Depends(get_current_user),
    _authorized=Depends(require_permission(PERM_AGENT_CALLS_EXECUTE)),
    database: Session = Depends(db),
) -> dict[str, Any] | JSONResponse:
    """Place an outbound call.

    With ``CALL_PROVIDER=twilio``, places a real Twilio call; in
    ``simulated`` mode (the default) returns a ``status=completed`` call
    immediately. Either way, persists a ``voice_calls`` row that
    ``GET /v1/voice/calls/{call_id}`` can query.
    """
    tenant_id = user["tenant_id"]
    user_id = user["user_id"]
    owned_claim: AgentCallTask | None = None
    if req.agent_call_task_id:
        owned_claim = (
            database.query(AgentCallTask)
            .filter(
                AgentCallTask.id == req.agent_call_task_id,
                AgentCallTask.org_id == tenant_id,
                AgentCallTask.user_id == user_id,
                AgentCallTask.status == "calling",
            )
            .first()
        )
        if owned_claim is None:
            raise HTTPException(status_code=404, detail="agent_call_task_not_found")
        if req.to_number != owned_claim.phone_number or req.message != owned_claim.message:
            raise HTTPException(status_code=409, detail="agent_call_task_payload_mismatch")
        if req.call_instructions is not None:
            raise HTTPException(status_code=409, detail="agent_call_task_payload_mismatch")
        if req.voice_id is not None and req.voice_id != owned_claim.voice_id:
            raise HTTPException(status_code=409, detail="agent_call_task_payload_mismatch")
        if req.language is not None and req.language != owned_claim.language:
            raise HTTPException(status_code=409, detail="agent_call_task_payload_mismatch")
        if req.caller_id_mode != owned_claim.caller_id_mode:
            raise HTTPException(status_code=409, detail="agent_call_task_payload_mismatch")
        if req.display_name is not None and req.display_name != owned_claim.caller_display_name:
            raise HTTPException(status_code=409, detail="agent_call_task_payload_mismatch")
        if req.agent_name != "planner":
            raise HTTPException(status_code=409, detail="agent_call_task_payload_mismatch")
    header_key = (request.headers.get("Idempotency-Key") or "").strip() or None
    if header_key and not re.fullmatch(r"[A-Za-z0-9._:-]{16,128}", header_key):
        raise HTTPException(status_code=400, detail="invalid_idempotency_key")
    if header_key and req.idempotency_key and header_key != req.idempotency_key:
        raise HTTPException(status_code=400, detail="conflicting_idempotency_key")
    idempotency_key: str | None
    if owned_claim is not None:
        idempotency_key = f"agent-call-task:{owned_claim.id}"
        if header_key not in {None, idempotency_key} or req.idempotency_key not in {
            None,
            idempotency_key,
        }:
            raise HTTPException(status_code=400, detail="conflicting_idempotency_key")
    else:
        idempotency_key = header_key or req.idempotency_key
    # A stated request language outranks the stored profile, and the message is
    # the detection input — so a Persian script is spoken in Persian even when
    # nobody has ever set a preference. The voice follows the language unless
    # the caller picked one: an English voice reading Persian is unintelligible.
    decision = resolve_language(
        user_preference=(owned_claim.language if owned_claim is not None else req.language)
        or user.get("language"),
        message_text=req.message,
    )
    try:
        result = place_call(
            tenant_id=tenant_id,
            user_id=user_id,
            to_number=req.to_number,
            message=req.message,
            call_instructions=req.call_instructions,
            voice_id=(owned_claim.voice_id if owned_claim is not None else req.voice_id)
            or tts_voice_for(decision.code),
            language=decision.code,
            caller_id_mode=(
                owned_claim.caller_id_mode if owned_claim is not None else req.caller_id_mode
            ),
            display_name_override=(
                owned_claim.caller_display_name if owned_claim is not None else req.display_name
            ),
            agent_call_task_id=req.agent_call_task_id,
            agent_name=req.agent_name,
            idempotency_key=idempotency_key,
        )
    except CallIdempotencyConflictError as exc:
        raise HTTPException(status_code=409, detail="idempotency_key_reused") from exc

    if result.get("ok") is False:
        code = str((result.get("error") or {}).get("code") or "")
        # `JSONResponse` rather than `HTTPException`, deliberately. Raising would
        # wrap the payload as `{"detail": {...}}` and move `error.code` to a
        # place the Web-OS panel does not read — it looks up `problem.error.code`
        # before it falls back to the status, so a reshaped body would replace
        # every specific message ("Add time to place this call") with the
        # generic one. The body stays byte-identical; only the status changes.
        return JSONResponse(
            status_code=BLOCKED_CALL_STATUS.get(code, BLOCKED_CALL_FALLBACK_STATUS),
            content=result,
        )
    return result


@router.get("/calls")
async def list_calls_endpoint(
    limit: int = Query(CALL_PAGE_LIMIT_DEFAULT, ge=1, le=CALL_PAGE_LIMIT_MAX),
    before: datetime | None = Query(
        None, description="Return calls started strictly before this instant."
    ),
    user=Depends(get_current_user),
    database: Session = Depends(db),
) -> dict[str, Any]:
    """The caller's own call history, newest first.

    Until this existed there was no way back to a conversation that had already
    happened: the panel held the id in `sessionStorage` and dropped it when the
    call ended, and both read endpoints need an id you already have. The data
    was never lost — reading it required psql on the box.

    Scoped to the caller, not the tenant. Self-signup accounts once shared one
    tenant, so a tenant filter returned every customer's history in a single
    response. They have their own tenants now; this stays keyed on the person,
    because a call belongs to whoever placed it.

    `before` is typed as a datetime so a malformed cursor is a 422 from the
    request layer rather than an exception inside the query.
    """
    return list_calls(
        database,
        tenant_id=user["tenant_id"],
        user_id=read_scope_user_id(user),
        staff=is_call_staff(user),
        limit=limit,
        before=before,
    )


@router.get("/calls/{call_id}")
async def get_call_endpoint(
    call_id: str,
    user=Depends(get_current_user),
) -> dict[str, Any]:
    tenant_id = user["tenant_id"]
    # Scoped to the caller, not just the tenant: self-signup accounts once
    # shared one, so a tenant comparison passed for any two strangers.
    row = get_call(
        tenant_id=tenant_id,
        call_id=call_id,
        user_id=read_scope_user_id(user),
        staff=is_call_staff(user),
    )
    if row is None:
        raise HTTPException(status_code=404, detail="call_not_found")
    return row


@router.get("/calls/{call_id}/recording")
async def stream_call_recording(
    call_id: str,
    user=Depends(get_current_user),
    database: Session = Depends(db),
):
    """Play a call recording. Listen-only, and never a link to the bucket.

    Before this, there was no playback at all. ``store_recording`` returns an
    ``s3://bucket/key`` reference and the panel was handed that string — which
    a browser cannot open — so the recording the customer consented to, paid
    for, and owns has never been audible to them.

    Handing out a presigned bucket URL would have been the short way, and it
    is the wrong one: such a URL is a bearer token for the audio that works
    without a session, outlives the page it was minted for, and can be pasted
    to anyone. The bytes go through here instead, so every listen is a request
    this endpoint authorised.

    ``inline``, not ``attachment``. This is not DRM and does not pretend to be
    — anything a browser plays can be captured — but the recording is a phone
    call with a third party on it, and the product should not be handing out
    a save-file dialogue for someone else's voice.

    Consent gates it. ``recording_consent`` is the answer the person on the
    other end gave, and anything short of ``granted`` means the audio must not
    be served even if bytes exist: `denied` and `ambiguous` both mean no, and
    `not_asked` means nobody has the right to say yes.
    """
    from app.db.voice_models import VoiceCall
    from app.voice import storage
    from fastapi.responses import StreamingResponse

    row = database.get(VoiceCall, call_id)
    # The same 404 for a call that does not exist, one belonging to somebody
    # else, and one whose audio is missing — so the response cannot be used to
    # learn which calls are real.
    if row is None or not call_is_visible_to(
        row,
        tenant_id=user["tenant_id"],
        user_id=read_scope_user_id(user),
        staff=is_call_staff(user),
    ):
        raise HTTPException(status_code=404, detail="call_not_found")

    if row.recording_consent != "granted":
        raise HTTPException(status_code=404, detail="recording_not_available")

    stream = storage.open_recording(row.recording_url or "")
    if stream is None:
        raise HTTPException(status_code=404, detail="recording_not_available")

    def _body():
        # The stream holds a pooled connection; release it or the pool runs
        # out and every later playback hangs.
        try:
            yield from stream.stream(32 * 1024)
        finally:
            stream.close()
            stream.release_conn()

    return StreamingResponse(
        _body(),
        media_type="audio/wav",
        headers={
            "Content-Disposition": 'inline; filename="recording.wav"',
            # Someone else's voice is not cacheable by anything in the middle.
            "Cache-Control": "private, no-store",
        },
    )


@router.delete("/calls/{call_id}/recording")
async def delete_call_recording(
    call_id: str,
    user=Depends(get_current_user),
    database: Session = Depends(db),
) -> dict[str, Any]:
    """Delete a recording now, without waiting for the thirty-day sweep.

    The person on the other end of the call consented to being recorded; they
    did not consent to a fixed sentence. Retention is the outside limit, and
    this is how the customer honours a request to delete it sooner — the
    common case being the callee themselves asking.

    Scoped exactly like playback: a stranger and a call that does not exist
    both get the same 404.

    A failure to remove the bytes is reported as a failure. Answering ``200``
    while the object is still in the bucket would be the worst outcome here —
    the customer would tell someone their recording is gone when it is not.
    """
    from app.db.voice_models import VoiceCall
    from app.voice import retention

    row = database.get(VoiceCall, call_id)
    if row is None or not call_is_visible_to(
        row,
        tenant_id=user["tenant_id"],
        user_id=read_scope_user_id(user),
        staff=is_call_staff(user),
    ):
        raise HTTPException(status_code=404, detail="call_not_found")

    if not retention.has_audio(row):
        # Already gone — by an earlier request or by the sweep. Not an error:
        # the caller asked for a state that already holds.
        return {"call_id": call_id, "erased": False, "reason": "no_recording"}

    if not retention.erase_audio(database, row, reason=retention.REASON_USER_REQUEST):
        database.rollback()
        raise HTTPException(status_code=503, detail="recording_not_erased")

    database.commit()
    return {"call_id": call_id, "erased": True}


@router.get("/calls/{call_id}/report")
async def get_call_report_endpoint(
    call_id: str,
    user=Depends(get_current_user),
    database: Session = Depends(db),
) -> dict[str, Any]:
    """Return the structured conversation report for a call.

    With consent: includes recording_url + transcription.
    Without consent: only metadata + the outbound message + summary.

    Scoped to the caller who placed the call. Anything else — another
    customer's call, another tenant's, or one that does not exist — returns the
    same 404, so the response cannot be used to test whether an id is real.

    This endpoint returns the full conversation. It used to be scoped by tenant
    alone, and every self-signup account lives in one shared tenant, so any
    customer could read any other customer's transcript.
    """
    from app.db.voice_models import VoiceCall  # local — avoids a circular import
    from app.voice.reports import (
        build_report,
        generate_and_persist_report,
        report_with_disposition,
    )

    tenant_id = user["tenant_id"]
    row = database.get(VoiceCall, call_id)
    # The `is None` is for the type checker, which cannot narrow what
    # `Session.get` gives it. It is not a second authorization check — that
    # stays entirely inside `call_is_visible_to`, which handles None itself.
    if row is None or not call_is_visible_to(
        row, tenant_id=tenant_id, user_id=read_scope_user_id(user), staff=is_call_staff(user)
    ):
        raise HTTPException(status_code=404, detail="call_not_found")
    # If the call has terminated and the report wasn't generated (e.g. the
    # status webhook was missed), compute on-the-fly. Otherwise return the
    # persisted version untouched.
    if row.report_payload:
        sync_agent_call_task_from_call(database, row)
        database.commit()
        return report_with_disposition(db=database, call=row)
    if row.status in {"completed", "busy", "failed", "no-answer", "canceled", "cancelled"}:
        report = generate_and_persist_report(db=database, call=row)
        sync_agent_call_task_from_call(database, row)
        database.commit()
        return report
    # Call still in flight — return a partial report so the operator can see
    # what's known so far.
    return build_report(db=database, call=row)


# ---------------------------------------------------------------------------
# Managed-number tier (Phase 3.2)
# ---------------------------------------------------------------------------


@router.get("/managed-numbers")
async def list_managed_numbers(
    user=Depends(get_current_user),
    database: Session = Depends(db),
) -> dict[str, Any]:
    """Return the tenant's active managed-number assignments + entitlement."""
    tenant_id = user["tenant_id"]
    plan_code = has_managed_caller_id_entitlement(db=database, tenant_id=tenant_id)

    assignments = (
        database.query(ManagedNumberAssignment)
        .filter(
            ManagedNumberAssignment.tenant_id == tenant_id,
            ManagedNumberAssignment.released_at.is_(None),
        )
        .all()
    )
    rows = []
    for a in assignments:
        n = database.get(ManagedPhoneNumber, a.managed_number_id)
        rows.append(
            {
                "assignment_id": a.id,
                "managed_number_id": a.managed_number_id,
                "phone_number": n.phone_number if n else None,
                "country_code": n.country_code if n else None,
                "display_name": a.display_name,
                "plan_code": a.plan_code,
                "assigned_at": a.assigned_at.isoformat() if a.assigned_at else None,
            }
        )
    return {
        "tenant_id": tenant_id,
        "entitlement_plan_code": plan_code,
        "eligible_plan_codes": sorted(MANAGED_PLAN_CODES),
        "assignments": rows,
    }


class AllocateManagedNumberRequest(BaseModel):
    plan_code: str
    pool: str = "default"
    country_code: str | None = None
    display_name: str | None = None
    user_id: str | None = None


@router.post("/managed-numbers/allocate")
async def allocate_managed_number_endpoint(
    req: AllocateManagedNumberRequest,
    user=Depends(get_current_user),
    database: Session = Depends(db),
) -> dict[str, Any]:
    """Admin-pattern allocate. Phase 5 replaces this with a self-service
    subscribe + auto-allocate flow; today an operator hits this endpoint
    to assign a pre-provisioned number from the pool to the caller's tenant.
    """
    tenant_id = user["tenant_id"]

    # Subscription gate. The user might pass a plan_code that's eligible
    # but they don't actually subscribe to — refuse.
    granted = has_managed_caller_id_entitlement(db=database, tenant_id=tenant_id)
    if granted is None:
        raise HTTPException(
            status_code=402,
            detail={
                "detail": (
                    "An active managed-numbers subscription is required. "
                    f"Allowed plan codes: {sorted(MANAGED_PLAN_CODES)}."
                ),
                "type_slug": "voice/managed-numbers/subscription-required",
            },
        )

    try:
        assignment = allocate_managed_number(
            db=database,
            tenant_id=tenant_id,
            user_id=req.user_id,
            plan_code=req.plan_code,
            display_name=req.display_name,
            pool=req.pool,
            country_code=req.country_code,
        )
    except SubscriptionRequired as exc:
        raise HTTPException(
            status_code=402,
            detail={
                "detail": str(exc),
                "type_slug": "voice/managed-numbers/subscription-required",
            },
        ) from exc
    except ManagedNumberPoolEmpty as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "detail": str(exc),
                "type_slug": "voice/managed-numbers/pool-empty",
            },
        ) from exc

    n = database.get(ManagedPhoneNumber, assignment.managed_number_id)
    return {
        "assignment_id": assignment.id,
        "managed_number_id": assignment.managed_number_id,
        "phone_number": n.phone_number if n else None,
        "country_code": n.country_code if n else None,
        "display_name": assignment.display_name,
        "plan_code": assignment.plan_code,
        "assigned_at": assignment.assigned_at.isoformat() if assignment.assigned_at else None,
    }


# ---------------------------------------------------------------------------
# Recording policy (Phase 3.4) — tenant/user-level on/off toggle
# ---------------------------------------------------------------------------


class UpdateVoicePreferenceRequest(BaseModel):
    # Both fields optional — operators flip one or the other in isolation.
    record_calls_enabled: bool | None = None
    consent_mode: str | None = Field(
        None,
        pattern="^(prompt|bypass|disabled)$",
        description=(
            "'prompt' (default): play the consent <Gather> before recording/streaming. "
            "'bypass': skip the prompt; go straight to STREAMING_MODE path. "
            "'disabled': skip the prompt + force no recording (transcript-only)."
        ),
    )
    user_scope: bool = Field(
        False,
        description=(
            "True ⇒ store the setting for the calling user only. "
            "False ⇒ store tenant-wide (default)."
        ),
    )


@router.get("/preferences")
async def get_voice_preferences(
    user=Depends(get_current_user),
    database: Session = Depends(db),
) -> dict[str, Any]:
    """Read the effective recording policy for the caller.

    Returns the tenant-wide preference (or platform default if unset). If
    the caller has a user-level override, that's reflected in
    ``effective.source`` as ``user``.
    """
    tenant_id = user["tenant_id"]
    user_id = user["user_id"]
    return {
        "tenant": get_preference(db=database, tenant_id=tenant_id, user_id=None),
        "effective": get_preference(db=database, tenant_id=tenant_id, user_id=user_id),
    }


@router.put("/preferences")
async def update_voice_preferences(
    req: UpdateVoicePreferenceRequest,
    user=Depends(get_current_user),
    database: Session = Depends(db),
) -> dict[str, Any]:
    """Update voice preferences for the caller's tenant (default) or user.

    Both fields are optional. Setting only one leaves the other unchanged
    so operators can flip ``consent_mode`` without re-asserting
    ``record_calls_enabled`` (and vice versa).
    """
    if req.record_calls_enabled is None and req.consent_mode is None:
        raise HTTPException(
            status_code=400,
            detail={
                "detail": "At least one of record_calls_enabled or consent_mode must be set",
                "type_slug": "voice/preferences/empty-update",
            },
        )
    tenant_id = user["tenant_id"]
    caller_user_id = user["user_id"]
    target_user_id = caller_user_id if req.user_scope else None
    try:
        return set_preference(
            db=database,
            tenant_id=tenant_id,
            user_id=target_user_id,
            record_calls_enabled=req.record_calls_enabled,
            consent_mode=req.consent_mode,
            updated_by_user_id=caller_user_id,
        )
    except Exception as exc:
        # Phase 5.F.1 item 1 — strict-mode rejection. Imported locally
        # to keep route-level imports tight.
        from app.voice.preferences import StrictModeViolation

        if isinstance(exc, StrictModeViolation):
            raise HTTPException(
                status_code=403,
                detail={
                    "code": "forbidden_strict_mode",
                    "message": ("consent_mode bypass/disabled forbidden for strict-mode tenants."),
                },
            ) from exc
        raise


# ---------------------------------------------------------------------------
# Realtime voice streaming (Phase 4.1) — Twilio MediaStream bridge
# ---------------------------------------------------------------------------


@router.websocket("/stream/{call_id}")
async def voice_stream_endpoint(websocket: WebSocket, call_id: str) -> None:
    """WebSocket endpoint Twilio's ``<Connect><Stream>`` posts media to.

    Authentication: there is no JWT on this socket — Twilio doesn't carry
    our tokens. The bridge validates Twilio's signed upgrade before accepting,
    then binds the start frame's account and call SID to the stored call before
    loading Agent state, accepting media or starting an engine.
    """
    await handle_twilio_stream(websocket, call_id)


@router.get("/caller-ids")
async def list_caller_ids(user=Depends(get_current_user), database: Session = Depends(db)):
    org_id = user["tenant_id"]
    user_id = user["user_id"]

    user_numbers = (
        database.query(VerifiedPhoneNumber)
        .filter(VerifiedPhoneNumber.org_id == org_id, VerifiedPhoneNumber.user_id == user_id)
        .all()
    )

    company_numbers = (
        database.query(CompanyPhoneNumber)
        .filter(CompanyPhoneNumber.org_id == org_id, CompanyPhoneNumber.active.is_(True))
        .all()
    )

    return {
        "user_numbers": [
            {
                "id": r.id,
                "phone_number": r.phone_number,
                "display_name": r.display_name,
                "verified": r.verified,
                "default_for_user": r.default_for_user,
            }
            for r in user_numbers
        ],
        "company_numbers": [
            {
                "id": r.id,
                "phone_number": r.phone_number,
                "display_name": r.display_name,
                "provider": r.provider,
                "default_for_org": r.default_for_org,
            }
            for r in company_numbers
        ],
    }
