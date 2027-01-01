"""Inbound voicemail orchestration.

A caller dials the Twilio number configured for the owner's voicemail. Twilio
POSTs to ``/v1/voice/webhooks/twilio/incoming``; we create an inbound
``VoiceCall`` row and return TwiML that dials the owner's real phone for a few
seconds. If the owner does not answer, a second webhook routes the call into the
OpenAI-Realtime agent.

Security: the webhook is authenticated by Twilio's HMAC signature (see
``webhooks.py``) — there is no JWT on a Twilio webhook. Attribution to a
tenant/user is resolved from the platform ``super_admin`` (the owner), not from
operator configuration, so no tenant/user UUID is required. If there is no
active super_admin — or ``VOICEMAIL_OWNER_NUMBER`` is unset — the call is
refused, fail-closed.
"""

from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any

from app.db.database import SessionLocal
from app.db.user_models import PLATFORM_TENANT_ID, ROLE_SUPER_ADMIN, User
from app.db.voice_models import VoiceCall, VoiceCallEvent
from app.i18n.languages import DEFAULT_LANGUAGE, tts_voice_for
from app.voice.twiml import connect_stream_twiml, dial_then_agent_twiml, hangup_twiml
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)

DEFAULT_VOICEMAIL_GREETING = "Hi, I am assistant of Youtab Company, can I help you?"
DEFAULT_VOICEMAIL_DISCLOSURE = (
    "I am recording this call so Eiman can be informed of this conversation."
)
DEFAULT_VOICEMAIL_BUSY_REPLY = "Eiman is busy now, I help you."
DEFAULT_RING_TIMEOUT = 10

#: How long a "sending" notification claim may be in flight before a later
#: callback may treat it as abandoned and retry.
_CLAIM_LEASE_SECONDS = 300

#: The voicemail email is sent once per claim. A blind immediate retry could
#: duplicate delivery when SMTP accepted the message and then raised during
#: connection shutdown, so durable retry belongs in an outbox/worker rather
#: than here — a "failed" claim remains retryable by a later callback.


def _claim_is_fresh(occurred_at: Any) -> bool:
    """True when a ``sending`` claim is still within its lease (i.e. another
    callback is mid-flight and we must not double-send)."""
    if occurred_at is None:
        return False
    if occurred_at.tzinfo is None:
        occurred_at = occurred_at.replace(tzinfo=timezone.utc)
    age = (datetime.now(timezone.utc) - occurred_at).total_seconds()
    return 0 <= age < _CLAIM_LEASE_SECONDS


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def voicemail_config() -> dict[str, Any]:
    """Resolve the inbound voicemail configuration from the environment."""
    return {
        "owner_number": _env("VOICEMAIL_OWNER_NUMBER"),
        "owner_email": _env("VOICEMAIL_OWNER_EMAIL"),
        "ring_timeout": int(
            _env("VOICEMAIL_RING_TIMEOUT", str(DEFAULT_RING_TIMEOUT)) or DEFAULT_RING_TIMEOUT
        ),
        "greeting": _env("VOICEMAIL_GREETING", DEFAULT_VOICEMAIL_GREETING)
        or DEFAULT_VOICEMAIL_GREETING,
        "disclosure": _env("VOICEMAIL_RECORDING_DISCLOSURE", DEFAULT_VOICEMAIL_DISCLOSURE)
        or DEFAULT_VOICEMAIL_DISCLOSURE,
        "busy_reply": _env("VOICEMAIL_BUSY_REPLY", DEFAULT_VOICEMAIL_BUSY_REPLY)
        or DEFAULT_VOICEMAIL_BUSY_REPLY,
    }


def resolve_owner(db: Session) -> User | None:
    """The voicemail owner is the active platform super_admin.

    super_admins live in the synthetic ``_platform`` tenant (see
    ``app.db.user_models.PLATFORM_TENANT_ID``). The operator never has to
    hand-configure a tenant or user UUID for the voicemail — the owner is the
    platform admin, resolved here from the role, not from configuration.
    """
    return (
        db.query(User)
        .filter(
            User.org_id == PLATFORM_TENANT_ID,
            User.role == ROLE_SUPER_ADMIN,
            User.active.is_(True),
        )
        .first()
    )


def is_configured(cfg: dict[str, Any]) -> bool:
    """The voicemail needs a number to dial; the owner comes from the platform
    super_admin, not from configuration."""
    return bool(cfg["owner_number"])


def _opening_message(cfg: dict[str, Any]) -> str:
    return f"{cfg['greeting']} {cfg['disclosure']}".strip()


def create_inbound_call(db: Session, params: dict[str, str]) -> VoiceCall | None:
    """Create the inbound ``VoiceCall`` row for a Twilio incoming call.

    Returns ``None`` (call refused) when the voicemail is not configured. The
    opening message (greeting + disclosure) becomes ``row.message`` so the
    streaming engine speaks it as the agent's first turn; the "Eiman is busy"
    reply is carried in ``call_instructions`` and appended to the persona.
    """
    cfg = voicemail_config()
    owner = resolve_owner(db)
    if not is_configured(cfg) or owner is None:
        log.error(
            "inbound voicemail refused: VOICEMAIL_OWNER_NUMBER and a platform "
            "super_admin are both required"
        )
        return None

    call_id = str(uuid.uuid4())
    caller = (params.get("From") or "").strip()
    called = (params.get("To") or "").strip()
    call_sid = (params.get("CallSid") or "").strip() or None

    row = VoiceCall(
        id=call_id,
        tenant_id=PLATFORM_TENANT_ID,
        user_id=owner.id,
        provider="twilio",
        external_call_sid=call_sid,
        direction="inbound",
        from_number=caller or "unknown",
        to_number=called or "unknown",
        display_name=caller or None,
        voice_id=tts_voice_for(DEFAULT_LANGUAGE.code),
        language=DEFAULT_LANGUAGE.code,
        message=_opening_message(cfg),
        call_instructions=(
            f'If the caller asks to speak to Eiman Ghazaei, reply exactly: '
            f'"{cfg["busy_reply"]}"'
        ),
        status="ringing",
        recording_consent="consent_bypassed",
        provenance={
            "inbound": True,
            "agent_name": "planner",
            "owner_number": cfg["owner_number"],
            "ring_timeout": cfg["ring_timeout"],
        },
    )
    db.add(row)
    db.add(
        VoiceCallEvent(
            call_id=call_id,
            tenant_id=PLATFORM_TENANT_ID,
            kind="status_change",
            payload={"to": "ringing", "direction": "inbound", "caller": caller},
        )
    )
    db.commit()
    return row


def incoming_twiml(db: Session, params: dict[str, str]) -> tuple[str, VoiceCall | None]:
    """Return the TwiML for a fresh incoming call: dial the owner."""
    row = create_inbound_call(db, params)
    if row is None:
        return hangup_twiml("Voicemail is not available."), None
    cfg = voicemail_config()
    base = (os.getenv("PUBLIC_BASE_URL") or "http://localhost:8000").rstrip("/")
    action_url = f"{base}/v1/voice/webhooks/twilio/incoming/no-answer?call_id={row.id}"
    twiml = dial_then_agent_twiml(
        owner_number=cfg["owner_number"],
        timeout=cfg["ring_timeout"],
        no_answer_action_url=action_url,
    )
    return twiml, row


#: Dial outcomes that mean "the owner did not take the call".
NO_ANSWER_STATUSES = frozenset({"no-answer", "no_answer", "busy", "failed"})

#: Call statuses after which no further terminal processing is needed.
TERMINAL_CALL_STATUSES = frozenset(
    {"completed", "busy", "failed", "no-answer", "canceled", "cancelled"}
)


def no_answer_twiml(db: Session, call_id: str, dial_status: str) -> str:
    """Return the TwiML for the end of the owner dial.

    Routes to the realtime agent when the owner did not answer; otherwise hangs
    up (the owner took the call, or the caller hung up first).
    """
    row = db.get(VoiceCall, call_id) if call_id else None
    if row is None:
        return hangup_twiml("Call not recognised.")

    status = (dial_status or "").strip().lower()
    if status in NO_ANSWER_STATUSES:
        if not row.answered_at:
            row.answered_at = datetime.now(timezone.utc)
        row.status = "in-progress"
        prov = dict(row.provenance or {})
        prov["agent_handled"] = True
        row.provenance = prov
        db.add(
            VoiceCallEvent(
                call_id=row.id,
                tenant_id=row.tenant_id,
                kind="status_change",
                payload={"to": "in-progress", "reason": f"owner_{status}", "agent": True},
            )
        )
        db.commit()
        base = (os.getenv("PUBLIC_BASE_URL") or "http://localhost:8000").rstrip("/")
        wss_base = base.replace("https://", "wss://").replace("http://", "ws://")
        return connect_stream_twiml(
            stream_url=f"{wss_base}/v1/voice/stream/{row.id}",
            action=f"{base}/v1/voice/webhooks/twilio/incoming/agent-ended?call_id={row.id}",
            method="POST",
        )

    # Owner answered, or the caller hung up before the agent was needed.
    return hangup_twiml()


def notify_voicemail(db: Session, report: dict[str, Any]) -> bool:
    """Email the owner a voicemail transcript with a PDF attached.

    Never raises: a notification failure must not fail the webhook that
    triggered it. Returns True only when an email was actually handed to SMTP.

    Idempotent under concurrency: the notification is *claimed* atomically
    (the call row is locked, a ``voicemail_notified`` marker is inserted, then
    the lock is released) before the SMTP round-trip, so two callbacks that
    race — the ``<Connect action>`` and the console status callback — cannot
    both send the email.
    """
    from app.voice.pdf import build_voicemail_html, build_voicemail_pdf

    call_id = report.get("call_id")

    cfg = voicemail_config()
    owner = resolve_owner(db)
    to = cfg.get("owner_email") or (owner.email if owner else None)
    if not to:
        log.info("voicemail email skipped: no owner email configured")
        return False

    # Serialise concurrent terminal callbacks for this call, then claim the
    # notification atomically. The row lock is released by the commit below,
    # before the SMTP round-trip, so the lock is never held across a network
    # call.
    db.query(VoiceCall).filter(VoiceCall.id == call_id).with_for_update().first()
    latest = (
        db.query(VoiceCallEvent)
        .filter(
            VoiceCallEvent.call_id == call_id,
            VoiceCallEvent.kind == "voicemail_notified",
        )
        .order_by(VoiceCallEvent.occurred_at.desc())
        .first()
    )
    if latest is not None:
        state = (latest.payload or {}).get("state")
        if state == "sent":
            return False  # delivered — never re-send
        if state == "sending" and _claim_is_fresh(latest.occurred_at):
            return False  # another callback is mid-flight
        # "failed" (or an abandoned "sending" claim) is retryable — fall through.

    marker = VoiceCallEvent(
        call_id=call_id,
        tenant_id=report.get("tenant_id"),
        kind="voicemail_notified",
        payload={"to": to, "has_pdf": True, "state": "sending"},
    )
    db.add(marker)
    db.commit()  # durable claim; releases the row lock

    sent = False
    last_error: str | None = None
    try:
        from app.email.service import send_voicemail_email

        pdf_bytes = build_voicemail_pdf(report)
        subject = f"Voicemail from {report.get('from_number') or 'unknown'}"
        html_body = build_voicemail_html(report)

        # Single attempt: a blind immediate retry could duplicate delivery if
        # SMTP accepted the message and then raised during connection shutdown.
        # The "failed" marker remains retryable by a later callback / worker.
        try:
            result = send_voicemail_email(
                to=to,
                subject=subject,
                html_body=html_body,
                pdf_bytes=pdf_bytes,
                db=db,
            )
            sent = bool(result.get("sent"))
        except Exception as exc:  # noqa: BLE001 — notification must not break the webhook
            last_error = exc.__class__.__name__
    except Exception as exc:  # noqa: BLE001 — render/import must not raise
        last_error = exc.__class__.__name__

    if not sent:
        log.error(
            "voicemail email failed%s",
            f" (last error: {last_error})" if last_error else "",
        )

    try:
        marker.payload = {
            "to": to,
            "has_pdf": sent,
            "state": "sent" if sent else "failed",
        }
        db.add(marker)
        db.commit()
    except Exception as exc:  # noqa: BLE001 — marker update must not raise
        log.warning("voicemail marker update failed: %s", exc.__class__.__name__)

    return sent


def finalize_voicemail(call_id: str, *, notify: bool) -> None:
    """Finalise an inbound voicemail call: mark terminal, derive the duration,
    and (when ``notify``) generate the report and email it.

    Opens its own session so it can run off the event loop (see
    ``schedule_voicemail_finalize``) without sharing a request-scoped session
    across threads. This is the single place an inbound voicemail report is
    generated and emailed. The streaming bridge schedules it (``notify=True``)
    directly after it persists ``stream_closed`` — the authoritative signal
    that the final transcript turns are committed — so finalisation never races
    the HTTP callback. The webhooks schedule it (``notify=closed``) as a
    fallback after confirming the closing event.
    """
    db = SessionLocal()
    try:
        row = db.get(VoiceCall, call_id)
        if row is None:
            return
        if row.direction != "inbound" or not (row.provenance or {}).get("agent_handled"):
            return  # not an agent-handled inbound voicemail — nothing to do

        if row.status not in TERMINAL_CALL_STATUSES:
            row.status = "completed"
            if row.ended_at is None:
                row.ended_at = datetime.now(timezone.utc)
            db.add(
                VoiceCallEvent(
                    call_id=row.id,
                    tenant_id=row.tenant_id,
                    kind="status_change",
                    payload={"to": "completed", "reason": "agent_ended", "agent": True},
                )
            )
            db.commit()

        if not row.duration_seconds and row.answered_at and row.ended_at:
            row.duration_seconds = int((row.ended_at - row.answered_at).total_seconds())
            db.commit()

        if not notify:
            return

        from app.voice.reports import generate_and_persist_report
        from app.voice.service import sync_agent_call_task_from_call

        report = None
        try:
            report = generate_and_persist_report(db=db, call=row)
        except Exception as exc:  # noqa: BLE001 — report must not break finalisation
            log.warning("voice report generation failed: %s", exc.__class__.__name__)
            db.rollback()
            row = db.get(VoiceCall, call_id)

        sync_agent_call_task_from_call(db, row)
        db.commit()

        if report is not None:
            try:
                notify_voicemail(db=db, report=report)
            except Exception as exc:  # noqa: BLE001
                log.warning("voicemail notify failed: %s", exc.__class__.__name__)
    finally:
        db.close()


def schedule_voicemail_finalize(call_id: str, *, notify: bool) -> None:
    """Run finalisation off the event loop so report generation and SMTP
    delivery never block an async handler or the WebSocket teardown.

    Falls back to running inline when no event loop is available (e.g. a plain
    worker thread calling the bridge helper directly).
    """
    import asyncio

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        finalize_voicemail(call_id, notify=notify)
        return
    loop.run_in_executor(None, lambda: finalize_voicemail(call_id, notify=notify))
