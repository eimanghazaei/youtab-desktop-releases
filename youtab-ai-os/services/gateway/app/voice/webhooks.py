"""Twilio webhook handlers.

Mounted at ``/v1/voice/webhooks/twilio``. Three callbacks:

- ``/twiml``     — Twilio fetches the TwiML to execute when the call connects.
- ``/status``    — Twilio posts call status transitions (initiated, ringing,
                   answered, completed, busy, failed, no-answer).
- ``/recording`` — Twilio posts when a recording is finalised; we download
                   and mirror to MinIO.

Security
--------
Every POST is verified with Twilio's HMAC-SHA1 signature
(``X-Twilio-Signature``) over the full URL + sorted POST params, keyed
with ``TWILIO_AUTH_TOKEN``. Reject on mismatch. Disabling verification
is an explicit ``ALLOW_UNSIGNED_TWILIO_WEBHOOKS=true`` env (local dev
only). Webhooks are otherwise unauthenticated — Twilio doesn't carry our
JWT — so the signature is the only trust anchor.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from urllib.parse import urlencode

from app.agent_call_wallet.service import charge_for_call
from app.db.database import SessionLocal
from app.db.voice_models import VoiceCall, VoiceCallEvent
from app.i18n.languages import DEFAULT_LANGUAGE
from app.voice.consent import consent_prompt_for, parse_consent_response
from app.voice.inbound import incoming_twiml, no_answer_twiml, schedule_voicemail_finalize
from app.voice.reports import CLOSING_EVENT_KINDS, generate_and_persist_report
from app.voice.request_auth import verify_twilio_signature
from app.voice.service import sync_agent_call_task_from_call
from app.voice.twiml import (
    connect_stream_twiml,
    consent_prompt_twiml,
    hangup_twiml,
    speak_only_twiml,
    speak_then_record_twiml,
)
from fastapi import APIRouter, Request, Response
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/voice/webhooks/twilio", tags=["voice-webhooks"])

#: Call statuses after which no further terminal processing is needed.
_TERMINAL_STATUSES = frozenset(
    {"completed", "busy", "failed", "no-answer", "canceled", "cancelled"}
)

#: How long to wait for the bridge's closing event before finalising a report.
_STREAM_CLOSE_POLL_SECONDS = 2.5
_STREAM_CLOSE_POLL_INTERVAL = 0.5


async def _wait_for_stream_close(db: Session, call_id: str) -> bool:
    """Wait briefly for the bridge's closing event (``stream_closed`` /
    ``realtime_session_closed``), which carries the final transcript turns.

    The bridge writes it from its own ASGI cleanup, which can race this HTTP
    callback. Returns True once the event is observed, False if it never
    appears within the poll window.
    """
    import asyncio

    attempts = max(1, int(_STREAM_CLOSE_POLL_SECONDS / _STREAM_CLOSE_POLL_INTERVAL))
    for _ in range(attempts):
        if _closing_event_exists(db, call_id):
            return True
        await asyncio.sleep(_STREAM_CLOSE_POLL_INTERVAL)
    # Final check at the deadline — the last sleep may have crossed it.
    return _closing_event_exists(db, call_id)


def _closing_event_exists(db: Session, call_id: str) -> bool:
    return (
        db.query(VoiceCallEvent)
        .filter(
            VoiceCallEvent.call_id == call_id,
            VoiceCallEvent.kind.in_(CLOSING_EVENT_KINDS),
        )
        .first()
        is not None
    )


async def _finalize_inbound_voicemail(db: Session, row: VoiceCall) -> None:
    """Single finalisation path for an agent-handled inbound voicemail.

    Both the console status callback and the ``<Connect action>`` endpoint
    route here. We wait for the bridge's closing event, then hand off to
    ``inbound.finalize_voicemail`` — which also runs directly from the bridge
    after it persists ``stream_closed``, the authoritative signal.
    """
    closed = await _wait_for_stream_close(db, row.id)
    schedule_voicemail_finalize(row.id, notify=closed)


# ---------------------------------------------------------------------------
# Signature verification
# ---------------------------------------------------------------------------


def _verify_twilio_signature(*, url: str, params: dict[str, str], signature: str) -> bool:
    """Backward-compatible private wrapper for the shared verifier."""
    return verify_twilio_signature(url=url, params=params, signature=signature)


async def _verify_request(request: Request) -> tuple[bool, dict[str, str], str]:
    """Pull params + signature off the request and verify.

    Returns (verified, form_dict, reconstructed_url).

    Twilio signs the **public** URL it POSTed to. When the request
    arrives at uvicorn through nginx, ``str(request.url)`` returns the
    *internal* URL the reverse proxy forwarded (e.g. ``http://youtab-gateway-api:8000/...``),
    not what Twilio signed. Without correction the HMAC comparison
    always fails. We rebuild the public URL from ``PUBLIC_BASE_URL`` +
    the request's path + query string so the signature matches.

    Falls back to ``str(request.url)`` only when ``PUBLIC_BASE_URL`` is
    unset (e.g. local dev without a reverse proxy).
    """
    form = await request.form()
    params = {k: v for k, v in form.items() if isinstance(v, str)}
    base = (os.getenv("PUBLIC_BASE_URL") or "").rstrip("/")
    if base:
        path = request.url.path
        query = request.url.query
        url = f"{base}{path}" + (f"?{query}" if query else "")
    else:
        url = str(request.url)
    signature = request.headers.get("X-Twilio-Signature", "")
    ok = _verify_twilio_signature(url=url, params=params, signature=signature)
    return ok, params, url


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------


@router.post("/twiml")
async def twiml_callback(request: Request):
    """Twilio fetches the TwiML to execute when the call connects.

    Phase 3.3: this no longer immediately speaks the message and starts
    recording. Instead it asks the callee for consent first via
    ``<Gather>``; the gather POSTs to ``/twiml/consent`` which decides
    whether the next TwiML includes ``<Record>``.
    """
    ok, _params, _url = await _verify_request(request)
    if not ok:
        return Response(content=hangup_twiml(), media_type="application/xml", status_code=403)

    call_id = request.query_params.get("call_id", "")
    db: Session = SessionLocal()
    try:
        row = db.get(VoiceCall, call_id) if call_id else None
        if row is None:
            return Response(
                content=hangup_twiml("Call not recognised."),
                media_type="application/xml",
            )

        language = row.language or DEFAULT_LANGUAGE.code
        message = row.message or "Hello, this is Youtab AI calling."
        base = os.getenv("PUBLIC_BASE_URL", "http://localhost:8000").rstrip("/")
        qs = urlencode({"call_id": row.id})

        # ----- Phase 3.4 / 4.5 routing -------------------------------------
        # The initial ``recording_consent`` state, set in place_call, decides
        # which TwiML we return here. Three branches:
        #
        # 1. ``disabled_by_policy``   — no prompt, no recording, no stream.
        #                               Just speak and hang up.
        # 2. ``consent_bypassed``     — Phase 4.5 bypass mode. Skip the
        #                               <Gather>; go straight to the
        #                               configured STREAMING_MODE path.
        # 3. anything else (default ``not_asked``) — Phase 3.3 prompt flow.

        if row.recording_consent == "disabled_by_policy":
            twiml = speak_only_twiml(message=message, language=language)
            db.add(
                VoiceCallEvent(
                    call_id=row.id,
                    tenant_id=row.tenant_id,
                    kind="consent_skipped",
                    payload={
                        "reason": "disabled_by_policy",
                        "language": language,
                    },
                )
            )
            db.commit()
            return Response(content=twiml, media_type="application/xml")

        if row.recording_consent == "consent_bypassed":
            twiml = _twiml_for_bypassed_call(
                row=row, message=message, language=language, base=base, qs=qs
            )
            db.add(
                VoiceCallEvent(
                    call_id=row.id,
                    tenant_id=row.tenant_id,
                    kind="consent_skipped",
                    payload={
                        "reason": "consent_bypassed",
                        "streaming_mode": (os.getenv("STREAMING_MODE") or "record").lower(),
                        "recording_allowed": bool((row.provenance or {}).get("recording_allowed")),
                    },
                )
            )
            db.commit()
            return Response(content=twiml, media_type="application/xml")

        # Default: prompt for consent (Phase 3.3).
        consent_cb = f"{base}/v1/voice/webhooks/twilio/twiml/consent?{qs}"
        prompt = consent_prompt_for(language)
        twiml = consent_prompt_twiml(
            prompt=prompt,
            consent_callback_url=consent_cb,
            language=language,
        )
        row.recording_consent = "pending"
        row.consent_asked_at = datetime.now(timezone.utc)
        db.add(
            VoiceCallEvent(
                call_id=row.id,
                tenant_id=row.tenant_id,
                kind="consent_prompt",
                payload={"language": language, "chars": len(twiml)},
            )
        )
        db.commit()
        return Response(content=twiml, media_type="application/xml")
    finally:
        db.close()


def _twiml_for_bypassed_call(
    *,
    row: VoiceCall,
    message: str,
    language: str,
    base: str,
    qs: str,
) -> str:
    """Compose the TwiML for a call where consent was bypassed by policy.

    Decision tree:
    - STREAMING_MODE=stream         → ``<Connect><Stream>`` (no audio recording;
                                       transcript via Deepgram lands in memory).
    - STREAMING_MODE=record + record_calls_enabled=true → speak_then_record.
    - STREAMING_MODE=record + record_calls_enabled=false → speak_only
                                       (transcript-only via Twilio's transcribe).
    """
    streaming_mode = (os.getenv("STREAMING_MODE") or "record").lower()
    recording_allowed = bool((row.provenance or {}).get("recording_allowed"))

    if streaming_mode == "stream":
        wss_base = base.replace("https://", "wss://").replace("http://", "ws://")
        stream_url = f"{wss_base}/v1/voice/stream/{row.id}"
        return connect_stream_twiml(stream_url=stream_url)

    if recording_allowed:
        record_cb = f"{base}/v1/voice/webhooks/twilio/recording?{qs}"
        return speak_then_record_twiml(
            message=message,
            record=True,
            language=language,
            record_callback_url=record_cb,
            transcribe_callback_url=record_cb,
        )
    # bypass + record-mode + record_calls_enabled=false → transcript-only path.
    return speak_only_twiml(message=message, language=language)


@router.post("/twiml/consent")
async def twiml_consent_callback(request: Request):
    """Twilio posts the Gather result here. We update consent state and
    return the *next* TwiML — with or without ``<Record>``."""
    ok, params, _url = await _verify_request(request)
    if not ok:
        return Response(content=hangup_twiml(), media_type="application/xml", status_code=403)

    call_id = request.query_params.get("call_id", "")
    db: Session = SessionLocal()
    try:
        row = db.get(VoiceCall, call_id) if call_id else None
        if row is None:
            return Response(
                content=hangup_twiml("Call not recognised."),
                media_type="application/xml",
            )

        state, raw = parse_consent_response(params)
        row.recording_consent = state
        row.consent_response_raw = raw
        row.consent_recorded_at = datetime.now(timezone.utc)
        db.add(
            VoiceCallEvent(
                call_id=row.id,
                tenant_id=row.tenant_id,
                kind="consent_response",
                payload={"state": state, "raw": raw},
            )
        )

        message = row.message or "Hello, this is Youtab AI calling."
        language = row.language or DEFAULT_LANGUAGE.code
        base = os.getenv("PUBLIC_BASE_URL", "http://localhost:8000").rstrip("/")
        qs = urlencode({"call_id": row.id})

        # Phase 4.7: route consent-granted calls into the realtime stream
        # (when STREAMING_MODE=stream) — same path bypass mode uses. Without
        # this, even a callee who consented would still drop into the
        # legacy <Record> path and never see the OpenAI realtime engine.
        # Phase 4.6 made the bypass path realtime; this finishes the job
        # for the prompt path so production consent flow gets live audio.
        if state == "granted":
            twiml = _twiml_for_bypassed_call(
                row=row,
                message=message,
                language=language,
                base=base,
                qs=qs,
            )
        else:
            # Denied / ambiguous — speak the message but do NOT record.
            twiml = speak_only_twiml(message=message, language=language)

        db.commit()
        return Response(content=twiml, media_type="application/xml")
    finally:
        db.close()


@router.post("/status")
async def status_callback(request: Request):
    ok, params, _url = await _verify_request(request)
    if not ok:
        return Response(status_code=403)

    call_id = request.query_params.get("call_id", "")
    new_status = (params.get("CallStatus") or "").lower()
    duration = params.get("CallDuration")
    sid = params.get("CallSid")

    db: Session = SessionLocal()
    try:
        row = db.get(VoiceCall, call_id) if call_id else None
        if row is None:
            return Response(status_code=204)

        prior = row.status
        row.status = new_status or prior
        if sid and not row.external_call_sid:
            row.external_call_sid = sid
        if duration:
            try:
                row.duration_seconds = int(duration)
            except ValueError:
                pass
        if new_status in {"completed", "busy", "failed", "no-answer", "canceled", "cancelled"}:
            row.ended_at = datetime.now(timezone.utc)
        if new_status in {"in-progress", "answered"} and not row.answered_at:
            row.answered_at = datetime.now(timezone.utc)

        db.add(
            VoiceCallEvent(
                call_id=row.id,
                tenant_id=row.tenant_id,
                kind="status_change",
                payload={"from": prior, "to": row.status, "raw": params},
            )
        )
        db.commit()

        terminal = row.status in _TERMINAL_STATUSES
        is_inbound_voicemail = row.direction == "inbound" and (row.provenance or {}).get(
            "agent_handled"
        )

        if terminal and is_inbound_voicemail:
            # Close-aware finalisation: waits for the stream close, derives the
            # duration, generates the report and emails it (idempotent). This is
            # the same path the <Connect action> endpoint uses, so whichever
            # callback arrives first sends the one complete transcript.
            await _finalize_inbound_voicemail(db, row)
        else:
            if terminal:
                try:
                    generate_and_persist_report(db=db, call=row)
                except Exception as exc:
                    # Report generation must never make the provider webhook fail.
                    log.warning("voice report generation failed: %s", exc.__class__.__name__)
                    db.rollback()
                    row = db.get(VoiceCall, call_id)
                    if row is None:
                        return Response(status_code=204)
                    row.report_payload = None
                    row.report_generated_at = None

            # Reconcile the authoritative provider state before billing side
            # effects. This remains durable even if the later step fails, and
            # duplicate callbacks remain idempotent.
            sync_agent_call_task_from_call(db, row)
            db.commit()

            # Bill terminal calls. Idempotent per call_id, so duplicate provider
            # callbacks cannot double-charge; a zero-duration call costs nothing.
            # Inbound voicemail is the owner's personal service, attributed to
            # the synthetic _platform tenant, which has no wallet to charge —
            # skip it rather than mint a negative balance there.
            if terminal and row.direction != "inbound":
                try:
                    charge_for_call(
                        db,
                        org_id=row.tenant_id,
                        call_id=row.id,
                        seconds=row.duration_seconds,
                        user_id=row.user_id,
                    )
                except Exception as exc:
                    log.error("voice wallet charge failed: %s", exc.__class__.__name__)

        return Response(status_code=204)
    finally:
        db.close()


@router.post("/recording")
async def recording_callback(request: Request):
    """Twilio fires this when a recording (or transcription) is finalised."""
    ok, params, _url = await _verify_request(request)
    if not ok:
        return Response(status_code=403)

    call_id = request.query_params.get("call_id", "")
    rec_sid = params.get("RecordingSid")
    rec_url = params.get("RecordingUrl")
    transcription_text = params.get("TranscriptionText")

    db: Session = SessionLocal()
    try:
        row = db.get(VoiceCall, call_id) if call_id else None
        if row is None:
            return Response(status_code=204)

        if rec_sid and not row.recording_sid:
            row.recording_sid = rec_sid
        if rec_url and not row.recording_external_url:
            row.recording_external_url = rec_url

        # Mirror the recording into MinIO. Best-effort: on failure we leave
        # ``recording_url`` unset so the dashboard can show "external only".
        mirror: str | None = None
        if rec_url and not row.recording_url:
            try:
                from app.voice.storage import store_recording
                from app.voice.twilio_client import fetch_recording_bytes

                audio = fetch_recording_bytes(rec_url)
                mirror = store_recording(
                    tenant_id=row.tenant_id,
                    call_id=row.id,
                    recording_sid=rec_sid or "unknown",
                    audio=audio,
                )
                if mirror:
                    row.recording_url = mirror
            except Exception as exc:
                log.warning("voice recording mirror failed: %s", exc.__class__.__name__)

        if transcription_text and not row.transcription:
            row.transcription = transcription_text

        db.add(
            VoiceCallEvent(
                call_id=row.id,
                tenant_id=row.tenant_id,
                kind="recording_ready",
                payload={
                    "recording_sid": rec_sid,
                    "external_url": rec_url,
                    "mirror_url": mirror,
                    "has_transcription": bool(transcription_text),
                },
            )
        )
        db.commit()
        try:
            generate_and_persist_report(db=db, call=row)
        except Exception as exc:
            log.warning("voice report refresh failed: %s", exc.__class__.__name__)
            db.rollback()
            row = db.get(VoiceCall, call_id)
            if row is None:
                return Response(status_code=204)
            row.report_payload = None
            row.report_generated_at = None
        sync_agent_call_task_from_call(db, row)
        db.commit()
        return Response(status_code=204)
    finally:
        db.close()


@router.post("/incoming")
async def incoming_callback(request: Request):
    """Twilio calls this when a call arrives on the inbound voicemail number.

    Creates an inbound ``VoiceCall`` and returns TwiML that dials the owner for
    a few seconds. The dial's ``action`` points at ``/incoming/no-answer``.
    """
    ok, params, _url = await _verify_request(request)
    if not ok:
        return Response(content=hangup_twiml(), media_type="application/xml", status_code=403)

    db: Session = SessionLocal()
    try:
        twiml, _row = incoming_twiml(db, params)
        return Response(content=twiml, media_type="application/xml")
    finally:
        db.close()


@router.post("/incoming/no-answer")
async def incoming_no_answer_callback(request: Request):
    """Twilio fetches this when the owner dial ends.

    Routes to the realtime agent when the owner did not answer; otherwise hangs
    up (the owner took the call, or the caller hung up first).
    """
    ok, params, _url = await _verify_request(request)
    if not ok:
        return Response(content=hangup_twiml(), media_type="application/xml", status_code=403)

    call_id = request.query_params.get("call_id", "")
    dial_status = params.get("DialCallStatus", "")
    db: Session = SessionLocal()
    try:
        twiml = no_answer_twiml(db, call_id, dial_status)
        return Response(content=twiml, media_type="application/xml")
    finally:
        db.close()


@router.post("/incoming/agent-ended")
async def incoming_agent_ended_callback(request: Request):
    """Twilio fetches this ``<Connect action>`` when the agent stream ends.

    The stream ending is the terminal event for an inbound voicemail, even when
    the provider's ``CallStatus`` is still ``in-progress`` (a dropped WebSocket
    ends the stream while the call remains active). This handler therefore
    finalises the call, generates the report and emails the transcript, and
    returns terminating TwiML.
    """
    ok, params, _url = await _verify_request(request)
    if not ok:
        return Response(content=hangup_twiml(), media_type="application/xml", status_code=403)

    call_id = request.query_params.get("call_id", "")
    db: Session = SessionLocal()
    try:
        row = db.get(VoiceCall, call_id) if call_id else None
        if row is None:
            return Response(
                content=hangup_twiml("Call not recognised."),
                media_type="application/xml",
            )

        # Stream ended -> the agent session is over. Finalise via the shared
        # close-aware path (wait for the stream close, derive duration, generate
        # the report, email it).
        await _finalize_inbound_voicemail(db, row)
        return Response(content=hangup_twiml(), media_type="application/xml")
    finally:
        db.close()
