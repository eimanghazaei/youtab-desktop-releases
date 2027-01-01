"""Voice call orchestration — Phase 3.

Owns the *placement* path: input validation → caller-ID resolution →
durable ``VoiceCall`` row → provider invocation → initial status →
return. Webhooks (``app.voice.webhooks``) update the same row as
Twilio's callbacks arrive.

In ``CALL_PROVIDER=simulated`` (the smoke and dev defaults) the same
function returns a completed call immediately; the API contract is
identical to the Twilio path.
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlencode

from app.agent_call_wallet.service import NoCredit, WalletError, ensure_call_affordable
from app.core.settings import get_settings
from app.db.database import SessionLocal
from app.db.learning_models import AgentCallTask
from app.db.voice_models import VoiceCall, VoiceCallEvent
from app.i18n.languages import DEFAULT_LANGUAGE, tts_voice_for
from app.security.effect_kill_switch import EffectKillSwitchRefused
from app.voice.caller_id import resolve_caller_id
from app.voice.managed_numbers import (
    ManagedNumberError,
    ManagedNumberNotAssigned,
    SubscriptionRequired,
)
from app.voice.preferences import resolve_preference
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)


class CallIdempotencyConflictError(RuntimeError):
    """Raised when one key is reused for a different billable call request."""


def sync_agent_call_task_from_call(db: Session, row: VoiceCall) -> None:
    """Copy authoritative call state and artifacts to its tenant/user-owned task."""

    if not row.agent_call_task_id:
        return
    report = json.dumps(row.report_payload) if row.report_payload is not None else None
    db.query(AgentCallTask).filter(
        AgentCallTask.id == row.agent_call_task_id,
        AgentCallTask.org_id == row.tenant_id,
        AgentCallTask.user_id == row.user_id,
    ).update(
        {
            AgentCallTask.status: row.status,
            AgentCallTask.claimed_at: None,
            AgentCallTask.recording_url: row.recording_url,
            AgentCallTask.transcript: row.transcription,
            AgentCallTask.report: report,
        },
        synchronize_session=False,
    )


# The platform default, taken from the catalog rather than repeated as a
# literal, so changing the default language cannot leave the phone paths behind.
DEFAULT_LANGUAGE_CODE = DEFAULT_LANGUAGE.code
DEFAULT_VOICE_ID = tts_voice_for(DEFAULT_LANGUAGE_CODE)


def _public_base_url() -> str:
    """The public URL Twilio fetches our TwiML and posts callbacks to.

    Operators set ``PUBLIC_BASE_URL`` to whatever is reachable from the
    public internet — `https://api.youtab.io` in production.
    """
    return os.getenv("PUBLIC_BASE_URL", "http://localhost:8000").rstrip("/")


def _provider_name() -> str:
    return (os.getenv("CALL_PROVIDER") or "simulated").lower()


def _emit_event(
    db: Session, *, call_id: str, tenant_id: str, kind: str, payload: dict[str, Any]
) -> None:
    db.add(VoiceCallEvent(call_id=call_id, tenant_id=tenant_id, kind=kind, payload=payload))


def place_call(
    *,
    tenant_id: str,
    user_id: str,
    to_number: str,
    message: str,
    call_instructions: str | None = None,
    voice_id: str = DEFAULT_VOICE_ID,
    language: str = DEFAULT_LANGUAGE_CODE,
    caller_id_mode: str = "user",
    display_name_override: str | None = None,
    agent_call_task_id: str | None = None,
    agent_name: str = "planner",
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Place an outbound call.

    Returns a dict suitable for direct JSON response. Persists a
    ``VoiceCall`` row in every path so callers can query progress via
    ``GET /v1/voice/calls/{id}``.
    """
    provider_name = _provider_name()
    call_id = str(uuid.uuid4())

    db: Session = SessionLocal()
    try:
        if idempotency_key:
            prior = _find_idempotent_call(
                db, tenant_id=tenant_id, user_id=user_id, idempotency_key=idempotency_key
            )
            if prior is not None:
                _assert_same_idempotent_request(
                    prior,
                    user_id=user_id,
                    to_number=to_number,
                    message=message,
                    call_instructions=call_instructions,
                    voice_id=voice_id,
                    language=language,
                    caller_id_mode=caller_id_mode,
                    display_name=display_name_override,
                    agent_call_task_id=agent_call_task_id,
                    agent_name=agent_name,
                )
                result = _serialise(prior)
                result["idempotent_replay"] = True
                return result

        # Credit gate. No package grants calling — Free, Pro, Enterprise
        # alike. The only thing that opens this gate is prepaid credit,
        # and it must cover at least one whole started minute, because
        # that is the smallest unit a call can be billed at.
        #
        # Skipped in simulated mode: nothing reaches a carrier and
        # `_dispatch_simulated` bills nothing (duration 0), so charging
        # for a free call would be incoherent. Production runs
        # CALL_PROVIDER=twilio, where the gate always applies.
        #
        # The check takes a row lock held until this session commits, so
        # two calls placed in the same instant cannot both spend the
        # same last minute.
        # `or is_production` is the belt to the boot check's braces. Settings
        # already refuse to materialise in production with CALL_PROVIDER unset
        # or `simulated`, so this branch should be unreachable there — but the
        # cost of the two disagreeing is free call time for everyone, and the
        # cost of checking twice is one attribute read. In production the gate
        # applies whatever the provider says it is.
        if provider_name != "simulated" or get_settings().is_production:
            try:
                ensure_call_affordable(db, tenant_id, user_id)
            except NoCredit as exc:
                _emit_event(
                    db,
                    call_id=call_id,
                    tenant_id=tenant_id,
                    kind="error",
                    payload={
                        "stage": "wallet_check",
                        "kind": "no_credit",
                        "minutes_available": exc.minutes_available,
                    },
                )
                db.commit()
                # Minutes, not money — the customer never sees cents.
                return {
                    "ok": False,
                    "call_id": call_id,
                    "status": "blocked",
                    "error": {
                        "code": "no_credit",
                        "message": str(exc),
                        "type_slug": "agent-call/wallet/no-credit",
                        "minutes_available": exc.minutes_available,
                    },
                }
            except WalletError as exc:
                # A wallet with no owner. `ensure_call_affordable` refuses to
                # produce one rather than falling back to a tenant-wide
                # balance, which is the failure this whole change exists to
                # prevent — so the only safe answer here is no call.
                #
                # Caught explicitly rather than left to propagate: unhandled,
                # it is a 500 with a traceback, and a 500 on the credit gate
                # is indistinguishable from the gate being broken.
                _emit_event(
                    db,
                    call_id=call_id,
                    tenant_id=tenant_id,
                    kind="error",
                    payload={"stage": "wallet_check", "kind": "wallet_unowned"},
                )
                db.commit()
                return {
                    "ok": False,
                    "call_id": call_id,
                    "status": "blocked",
                    "error": {
                        "code": "wallet_unowned",
                        "message": str(exc),
                        "type_slug": "agent-call/wallet/unowned",
                    },
                }

        try:
            caller_id = resolve_caller_id(
                db=db,
                org_id=tenant_id,
                user_id=user_id,
                preferred_display_name=display_name_override,
                caller_id_mode=caller_id_mode,
            )
        except SubscriptionRequired as exc:
            _emit_event(
                db,
                call_id=call_id,
                tenant_id=tenant_id,
                kind="error",
                payload={
                    "stage": "caller_id_resolution",
                    "kind": "subscription_required",
                    "caller_id_mode": caller_id_mode,
                    "message": str(exc),
                },
            )
            db.commit()
            return {
                "ok": False,
                "call_id": call_id,
                "status": "blocked",
                "error": {
                    "code": "subscription_required",
                    "message": str(exc),
                    "type_slug": "voice/managed-numbers/subscription-required",
                },
            }
        except ManagedNumberNotAssigned as exc:
            _emit_event(
                db,
                call_id=call_id,
                tenant_id=tenant_id,
                kind="error",
                payload={
                    "stage": "caller_id_resolution",
                    "kind": "managed_number_not_assigned",
                    "caller_id_mode": caller_id_mode,
                    "message": str(exc),
                },
            )
            db.commit()
            return {
                "ok": False,
                "call_id": call_id,
                "status": "blocked",
                "error": {
                    "code": "managed_number_not_assigned",
                    "message": str(exc),
                    "type_slug": "voice/managed-numbers/not-assigned",
                },
            }
        except ManagedNumberError as exc:
            _emit_event(
                db,
                call_id=call_id,
                tenant_id=tenant_id,
                kind="error",
                payload={
                    "stage": "caller_id_resolution",
                    "kind": "managed_number_error",
                    "caller_id_mode": caller_id_mode,
                    "message": str(exc),
                },
            )
            db.commit()
            return {
                "ok": False,
                "call_id": call_id,
                "status": "blocked",
                "error": {
                    "code": "managed_number_error",
                    "message": str(exc),
                    "type_slug": "voice/managed-numbers/error",
                },
            }

        if not caller_id.get("verified") or not caller_id.get("from_number"):
            _emit_event(
                db,
                call_id=call_id,
                tenant_id=tenant_id,
                kind="error",
                payload={
                    "stage": "caller_id_resolution",
                    "caller_id_mode": caller_id_mode,
                },
            )
            db.commit()
            return {
                "ok": False,
                "call_id": call_id,
                "status": "blocked",
                "error": {
                    "code": "caller_id_unverified",
                    "message": (
                        "No verified caller ID is available. Verify a phone number first "
                        "with POST /v1/voice/verified-numbers/start followed by /check."
                    ),
                },
            }

        from_number: str = caller_id["from_number"]
        display_name: str | None = caller_id.get("display_name")

        # Phase 3.4 toggle + Phase 4.5 consent_mode resolution.
        #
        # Decision matrix for the initial ``recording_consent`` state:
        # consent_mode=prompt  + record_calls_enabled=true  → 'not_asked'        (ask before recording)
        # consent_mode=prompt  + record_calls_enabled=false → 'disabled_by_policy' (no recording at all)
        # consent_mode=bypass  + record_calls_enabled=true  → 'consent_bypassed' (record per policy without asking)
        # consent_mode=bypass  + record_calls_enabled=false → 'consent_bypassed' (no recording, but skip prompt anyway)
        # consent_mode=disabled (regardless of record_calls_enabled) → 'disabled_by_policy'
        pref = resolve_preference(db=db, tenant_id=tenant_id, user_id=user_id)
        tenant_recording = pref.record_calls_enabled
        requested_consent_mode = pref.consent_mode

        # Phase 4.7 + 5.F.1: production consent-policy resolver. Considers
        # the tenant's prod-safety lock, destination jurisdiction, AND the
        # tenant's record_calls_enabled value. Strict mode forces
        # record_calls=True (item 2 of 5.F.1) regardless of tenant input.
        # Resolver outputs are persisted on the row + audit-logged below.
        from app.voice.policy_resolver import resolve_effective_policy

        policy = resolve_effective_policy(
            tenant_consent_mode=requested_consent_mode,
            production_safety_strict=pref.production_safety_strict,
            to_number=to_number,
            jurisdiction_override=pref.jurisdiction_override,
            tenant_record_calls_enabled=tenant_recording,
        )
        consent_mode = policy.effective_consent_mode
        recording_allowed = policy.effective_record_calls_enabled

        # Phase 5.F.1 item 2 — emit audit row if the resolver forced
        # recording-on for a strict tenant. This is the silent-enforce
        # path; the call still proceeds, but the override is recorded.
        if policy.record_override_reason is not None:
            from app.admin.safety_controls.audit_kinds import (
                SAFETY_STRICT_ENFORCEMENT_BLOCK,
            )
            from app.auth.audit import record as audit_record

            audit_record(
                db,
                kind=SAFETY_STRICT_ENFORCEMENT_BLOCK,
                org_id=tenant_id,
                user_id=user_id,
                payload={
                    "site": "voice.policy_resolver.record_forced_true",
                    "attempted_value": {"record_calls_enabled": tenant_recording},
                    "effective_value": {"record_calls_enabled": True},
                    "reason": policy.record_override_reason,
                    "to_number_country": policy.destination_country,
                },
                commit=False,
            )
        # Phase 4.8 fix: when STREAMING_MODE=stream, the call is
        # processed in real-time by the OpenAI Realtime relay and no
        # Twilio <Record> is created. Two-party consent law applies
        # to RECORDINGS, not to a live conversation — the AI
        # introduces itself transparently as the opening turn.
        # So in stream mode we always route to the bypassed branch.
        streaming_mode = (os.getenv("STREAMING_MODE") or "record").lower()
        if streaming_mode == "stream":
            initial_consent = "consent_bypassed"
        elif consent_mode == "disabled":
            initial_consent = "disabled_by_policy"
        elif consent_mode == "bypass":
            initial_consent = "consent_bypassed"
        else:  # 'prompt'
            # Phase 4.7: prompt + recording → ask the callee.
            # prompt + no-recording → skip the prompt entirely. Two-party
            # consent law is about recording; if we're not recording, no
            # consent is legally required and the conversation can start
            # immediately via the streaming path.
            if recording_allowed:  # noqa: SIM108
                initial_consent = "not_asked"
            else:
                initial_consent = "consent_bypassed"

        # Persist the row up-front so webhooks can hit a target even if the
        # provider's response is delayed.
        row = VoiceCall(
            id=call_id,
            tenant_id=tenant_id,
            user_id=user_id,
            agent_call_task_id=agent_call_task_id,
            idempotency_key=idempotency_key,
            provider=provider_name,
            direction="outbound",
            from_number=from_number,
            to_number=to_number,
            display_name=display_name,
            voice_id=voice_id,
            language=language,
            message=message,
            call_instructions=call_instructions,
            status="initiated",
            recording_consent=initial_consent,
            provenance={
                "caller_id_mode": caller_id_mode,
                "requested_display_name": display_name_override,
                "recording_allowed": recording_allowed,
                "consent_mode": consent_mode,
                "requested_consent_mode": requested_consent_mode,
                # Phase 4.4: which agent the streaming engine should dispatch to.
                "agent_name": agent_name,
            },
        )
        # Phase 4.7: persist policy-resolver outputs directly on the row
        # for audit. ``setattr`` keeps this code safe on databases where
        # the migration hasn't been applied yet.
        for _col, _val in (
            ("destination_country", policy.destination_country),
            ("jurisdiction_regime", policy.jurisdiction_regime),
            ("effective_consent_mode", policy.effective_consent_mode),
            ("policy_override_reason", policy.override_reason),
        ):
            if hasattr(row, _col):
                setattr(row, _col, _val)
        db.add(row)
        _emit_event(
            db,
            call_id=call_id,
            tenant_id=tenant_id,
            kind="status_change",
            payload={"to": "initiated", "provider": provider_name},
        )
        _emit_event(
            db,
            call_id=call_id,
            tenant_id=tenant_id,
            kind="consent_policy_resolved",
            payload={
                "requested_consent_mode": requested_consent_mode,
                "effective_consent_mode": policy.effective_consent_mode,
                "destination_country": policy.destination_country,
                "jurisdiction_regime": policy.jurisdiction_regime,
                "override_reason": policy.override_reason,
                "production_safety_strict": getattr(pref, "production_safety_strict", False),
            },
        )
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            if not idempotency_key:
                raise
            prior = _find_idempotent_call(
                db, tenant_id=tenant_id, user_id=user_id, idempotency_key=idempotency_key
            )
            if prior is None:
                raise
            _assert_same_idempotent_request(
                prior,
                user_id=user_id,
                to_number=to_number,
                message=message,
                call_instructions=call_instructions,
                voice_id=voice_id,
                language=language,
                caller_id_mode=caller_id_mode,
                display_name=display_name_override,
                agent_call_task_id=agent_call_task_id,
                agent_name=agent_name,
            )
            result = _serialise(prior)
            result["idempotent_replay"] = True
            return result

        # ---- Provider dispatch ----
        if provider_name == "twilio":
            return _dispatch_twilio(db, row, message=message, language=language)
        if provider_name == "sip":
            return _dispatch_sip_stub(db, row)
        # default: simulated
        return _dispatch_simulated(db, row)
    finally:
        db.close()


def _dispatch_simulated(db: Session, row: VoiceCall) -> dict[str, Any]:
    """Simulated-mode dispatch — completes immediately.

    Honours the tenant/user-level Record toggle:
    - If recording is allowed (existing default) AND the caller didn't
      pre-set ``disabled_by_policy``, the simulated provider auto-grants
      consent (with the obvious caveat that nothing real is recorded).
    - If the row already has ``recording_consent='disabled_by_policy'``
      (set in ``place_call`` from the preference layer), we honour it:
      the simulated call returns transcript-only and never produces a
      ``recording_url``.
    """
    now = datetime.now(UTC)
    row.status = "completed"
    row.external_call_sid = f"SIM-{row.id[:12]}"
    row.duration_seconds = 0
    row.ended_at = now
    if row.recording_consent != "disabled_by_policy":
        row.recording_consent = "granted"
        row.consent_asked_at = now
        row.consent_recorded_at = now
        row.consent_response_raw = {
            "provider": "simulated",
            "auto_granted": True,
        }
        row.recording_url = f"simulated://recordings/{row.id}.wav"
    row.transcription = f"Simulated call: {row.message[:200] if row.message else ''}"
    _emit_event(
        db,
        call_id=row.id,
        tenant_id=row.tenant_id,
        kind="status_change",
        payload={"to": "completed", "provider": "simulated"},
    )
    _emit_event(
        db,
        call_id=row.id,
        tenant_id=row.tenant_id,
        kind="consent_response",
        payload={"state": "granted", "raw": {"provider": "simulated"}},
    )
    db.commit()
    # Generate the report so smoke / integration tests see it.
    from app.voice.reports import generate_and_persist_report

    try:
        generate_and_persist_report(db=db, call=row)
    except Exception as exc:
        db.rollback()
        log.warning("simulated voice report generation failed: %s", exc.__class__.__name__)
    return _serialise(row)


def _dispatch_sip_stub(db: Session, row: VoiceCall) -> dict[str, Any]:
    row.status = "initiated"
    row.external_call_sid = f"SIP-{row.id[:12]}"
    _emit_event(
        db,
        call_id=row.id,
        tenant_id=row.tenant_id,
        kind="status_change",
        payload={"to": "initiated", "provider": "sip", "note": "stub provider"},
    )
    db.commit()
    return _serialise(row)


def _dispatch_twilio(db: Session, row: VoiceCall, *, message: str, language: str) -> dict[str, Any]:
    """Place a real outbound call via Twilio.

    Compose webhook URLs that reference our internal call_id (so callbacks
    can route without trusting Twilio's payload alone). Each URL is
    signed by Twilio with the auth-token HMAC; the webhook handler verifies.
    """
    base = _public_base_url()
    qs = urlencode({"call_id": row.id})
    twiml_url = f"{base}/v1/voice/webhooks/twilio/twiml?{qs}"
    status_callback_url = f"{base}/v1/voice/webhooks/twilio/status?{qs}"

    # Lazy import so a Twilio-less boot doesn't blow up.
    from app.voice.twilio_client import TwilioConfigurationError, place_outbound_call

    try:
        result = place_outbound_call(
            from_number=row.from_number,
            to_number=row.to_number,
            twiml_url=twiml_url,
            status_callback_url=status_callback_url,
            db=db,
        )
    except EffectKillSwitchRefused:
        # Authority refusal must remain a refusal; converting it to a normal
        # failed-call payload would make the effect endpoint look successful.
        raise
    except TwilioConfigurationError as exc:
        # Misconfiguration is a clear, recoverable error class — distinct from
        # an in-flight provider failure.
        row.status = "failed"
        row.error_code = "config_error"
        row.error_message = "provider_configuration_error"
        row.ended_at = datetime.now(UTC)
        _emit_event(
            db,
            call_id=row.id,
            tenant_id=row.tenant_id,
            kind="error",
            payload={"stage": "twilio_place", "kind": "config_error"},
        )
        db.commit()
        log.error("twilio configuration failed: %s", exc.__class__.__name__)
        return _serialise(row)
    except Exception as exc:
        row.status = "failed"
        row.error_code = exc.__class__.__name__
        row.error_message = "provider_dispatch_failed"
        row.ended_at = datetime.now(UTC)
        _emit_event(
            db,
            call_id=row.id,
            tenant_id=row.tenant_id,
            kind="error",
            payload={"stage": "twilio_place", "kind": "exception"},
        )
        db.commit()
        log.error("twilio place failed: %s", exc.__class__.__name__)
        return _serialise(row)

    row.external_call_sid = result.external_call_sid
    row.status = result.status or "initiated"
    _emit_event(
        db,
        call_id=row.id,
        tenant_id=row.tenant_id,
        kind="status_change",
        payload={"to": row.status, "external_sid": row.external_call_sid, "provider": "twilio"},
    )
    db.commit()
    return _serialise(row)


#: Roles that may read any call in the tenant rather than only their own.
CALL_STAFF_ROLES = frozenset({"super_admin"})


def is_call_staff(user: dict[str, Any]) -> bool:
    """Whether this session may read calls it does not own.

    A separate flag rather than "``user_id`` is None means staff". Overloading
    absence with privilege is what this module is being fixed for: a session
    carrying no subject would have read every call in the tenant, and the
    quieter the session the more it could see.
    """
    return user.get("role") in CALL_STAFF_ROLES


def read_scope_user_id(user: dict[str, Any]) -> str | None:
    """The ``user_id`` a read is scoped to — whatever the session actually
    carries. Absence is not privilege; see :func:`call_is_visible_to`."""
    return user.get("user_id")


def call_is_visible_to(
    row: VoiceCall | None, *, tenant_id: str, user_id: str | None, staff: bool = False
) -> bool:
    """Whether this caller may read this call. The single authority for it.

    Both read paths — ``get_call`` and ``GET /calls/{id}/report`` — used to
    compare ``row.tenant_id`` inline, in two separate places. Every
    self-signup account was then created in one shared tenant, so that
    comparison passed for every pair of strangers: two authenticated customers
    with no relationship, and either could read the other's call and, through
    the report, every word of the conversation.

    ``user_id`` is what actually separates people here and ``voice_calls`` has
    carried it since the table was created, so this needs no migration and
    covers every call already stored. ``tenant_id`` is kept rather than
    replaced — it costs nothing, and it starts meaning something again the day
    accounts stop sharing a tenant.

    A row with no owner is visible to no customer: ``user_id`` is nullable,
    and reading NULL as "unowned, so anyone may see it" would reopen the hole
    for exactly the rows whose provenance is least clear. A *session* with no
    subject sees nothing for the same reason — an empty ``user_id`` matches no
    row rather than matching all of them.
    """
    if row is None:
        return False
    if row.tenant_id != tenant_id:
        return False
    if staff:
        return True
    return bool(user_id) and row.user_id is not None and row.user_id == user_id


#: Page size for the call history. Bounded because an unbounded list is how
#: one request pulls a practice's whole year in a single response.
CALL_PAGE_LIMIT_DEFAULT = 50
CALL_PAGE_LIMIT_MAX = 200

#: How much of a conversation a list entry carries. Enough to recognise which
#: call it was; the words themselves stay behind ``/report``.
CALL_PREVIEW_CHARS = 160


def _summarise_call(row: VoiceCall) -> dict[str, Any]:
    """One entry in the call history.

    Deliberately not ``_serialise``: this is a list, and a busy practice must
    not ship every transcript it holds on every page load. It also carries no
    ``user_id`` or ``tenant_id`` — those are how the scope is enforced, not the
    customer's business, and an id in a payload is an id that gets probed.

    Every field is read defensively. ``report_payload`` is JSON written by
    whichever release was live at the time, and one malformed row must not take
    down a customer's whole history.
    """
    payload = row.report_payload if isinstance(row.report_payload, dict) else {}
    raw_turns = payload.get("turns")
    turns = [t for t in raw_turns if isinstance(t, dict)] if isinstance(raw_turns, list) else []

    preview = ""
    for turn in turns:
        spoken = (turn.get("callee") or turn.get("agent") or "").strip()
        if spoken:
            preview = spoken[:CALL_PREVIEW_CHARS]
            break

    return {
        "call_id": row.id,
        "direction": row.direction,
        "provider": row.provider,
        "from_number": row.from_number,
        "to_number": row.to_number,
        "display_name": row.display_name,
        "language": row.language,
        "status": row.status,
        # Only what the report actually recorded. The panel already falls back
        # to `status` when this is absent, and a guess here would override a
        # correct fallback with a wrong answer.
        "disposition": payload.get("disposition"),
        "duration_seconds": row.duration_seconds,
        "started_at": row.started_at.isoformat() if row.started_at else None,
        "answered_at": row.answered_at.isoformat() if row.answered_at else None,
        "ended_at": row.ended_at.isoformat() if row.ended_at else None,
        "recording_consent": row.recording_consent,
        # Whether there is audio to play at all, so the view shows a player
        # only when one would work. An empty player on every historical call
        # reads as a broken product.
        "has_recording": bool(row.recording_url or row.recording_external_url),
        "turn_count": len(turns),
        "preview": preview,
    }


def list_calls(
    db: Session,
    *,
    tenant_id: str,
    user_id: str | None,
    staff: bool = False,
    limit: int = CALL_PAGE_LIMIT_DEFAULT,
    before: datetime | None = None,
) -> dict[str, Any]:
    """The caller's own call history, newest first.

    A list is where a scoping mistake costs the most: one wrong filter hands
    over every customer's history in a single response, rather than one row at
    a time to somebody who already guessed an id. The rules are the same as
    :func:`call_is_visible_to` — scoped by ``user_id`` because a call belongs
    to the person who placed it and not to whatever container they sit in,
    staff by explicit flag, and a session with no subject gets nothing rather
    than everything.

    Keyset pagination on ``started_at``, which is ``nullable=False`` with a
    server default, so every row has one and no page can be unreachable.
    """
    if not staff and not user_id:
        # Not staff and no subject. Returning an unscoped query here is the
        # single worst thing this function could do, so it does not build one.
        return {"calls": [], "next_before": None}

    page = max(1, min(int(limit), CALL_PAGE_LIMIT_MAX))

    query = db.query(VoiceCall).filter(VoiceCall.tenant_id == tenant_id)
    if not staff:
        query = query.filter(VoiceCall.user_id == user_id)
    if before is not None:
        query = query.filter(VoiceCall.started_at < before)

    # One row past the page, so `next_before` is set only when a next page
    # really exists rather than on every response.
    rows = query.order_by(VoiceCall.started_at.desc(), VoiceCall.id.desc()).limit(page + 1).all()

    has_more = len(rows) > page
    visible = rows[:page]
    next_before = None
    if has_more and visible and visible[-1].started_at:
        next_before = visible[-1].started_at.isoformat()

    return {"calls": [_summarise_call(row) for row in visible], "next_before": next_before}


def get_call(
    *, tenant_id: str, call_id: str, user_id: str | None, staff: bool = False
) -> dict[str, Any] | None:
    """Read one call. ``user_id`` is required so no caller can forget to scope.

    ``staff=True`` lifts the owner check and has to be passed on purpose.
    """
    db: Session = SessionLocal()
    try:
        row = db.get(VoiceCall, call_id)
        # Same answer for "no such call" and "not yours" — a distinguishable
        # response is an id oracle.
        if not call_is_visible_to(row, tenant_id=tenant_id, user_id=user_id, staff=staff):
            return None
        return _serialise(row)
    finally:
        db.close()


def _find_idempotent_call(
    db: Session, *, tenant_id: str, user_id: str | None, idempotency_key: str
) -> VoiceCall | None:
    """The replay lookup, scoped to the caller as well as the tenant.

    Matching on (tenant, key) alone meant two customers who send the same key
    — and on this deployment they share a tenant — would collide: the second
    one's placement returned the first one's call row, handing over a call
    they never made. Keys are chosen by the client, so this was reachable
    deliberately, not only by coincidence.
    """
    return (
        db.query(VoiceCall)
        .filter(
            VoiceCall.tenant_id == tenant_id,
            VoiceCall.user_id == user_id,
            VoiceCall.idempotency_key == idempotency_key,
        )
        .one_or_none()
    )


def _assert_same_idempotent_request(
    row: VoiceCall,
    *,
    user_id: str | None,
    to_number: str,
    message: str,
    call_instructions: str | None,
    voice_id: str,
    language: str,
    caller_id_mode: str,
    display_name: str | None,
    agent_call_task_id: str | None,
    agent_name: str,
) -> None:
    provenance = row.provenance or {}
    if (
        row.user_id != user_id
        or row.to_number != to_number
        or (row.message or "") != message
        or row.call_instructions != call_instructions
        or row.voice_id != voice_id
        or row.language != language
        or provenance.get("requested_display_name") != display_name
        or row.agent_call_task_id != agent_call_task_id
        or provenance.get("caller_id_mode") != caller_id_mode
        or provenance.get("agent_name") != agent_name
    ):
        raise CallIdempotencyConflictError("key already belongs to another call request")


#: The statuses that mean this call did NOT happen. Everything else is `ok`.
#:
#: Stated as the failures rather than as the good states, which is the whole
#: point of this constant. It used to be an allow-list —
#: ``{"initiated", "ringing", "in-progress", "completed"}`` — and it was
#: missing ``queued``, which is the status Twilio gives EVERY call the instant
#: it is created. So every real call was serialised `ok: False` the moment it
#: was placed. Since #255 turns `ok: False` into a non-200, the customer's
#: phone rang while the panel told them "The call request did not go through."
#:
#: An allow-list gets this wrong in the dangerous direction: a status nobody
#: listed becomes a failure, and a working call is reported as broken. A
#: deny-list gets it wrong in the harmless direction: an unrecognised status
#: reads as in-progress until the next poll sees the terminal state. These are
#: not symmetric, so the list names what is actually bad.
#:
#: The members are Twilio's own terminal failure statuses.
FAILED_CALL_STATUSES = frozenset({"failed", "busy", "no-answer", "canceled", "blocked"})


def _serialise(row: VoiceCall) -> dict[str, Any]:
    return {
        "ok": row.status not in FAILED_CALL_STATUSES,
        "call_id": row.id,
        "external_call_sid": row.external_call_sid,
        "provider": row.provider,
        "status": row.status,
        "from_number": row.from_number,
        "to_number": row.to_number,
        "display_name": row.display_name,
        "voice_id": row.voice_id,
        "language": row.language,
        "duration_seconds": row.duration_seconds,
        "cost_micros_usd": row.cost_micros_usd,
        "recording_url": row.recording_url,
        "recording_consent": row.recording_consent,
        "transcription": row.transcription,
        "report_available": row.report_payload is not None,
        "report": row.report_payload,
        "error": (
            {"code": row.error_code, "message": row.error_message} if row.error_code else None
        ),
        "started_at": row.started_at.isoformat() if row.started_at else None,
        "answered_at": row.answered_at.isoformat() if row.answered_at else None,
        "ended_at": row.ended_at.isoformat() if row.ended_at else None,
    }
