"""Twilio MediaStream ↔ STT/TTS WebSocket bridge.

Twilio's ``<Connect><Stream>`` protocol delivers four JSON event types
to our WebSocket: ``connected``, ``start``, ``media``, ``stop``. We
respond with ``media`` events (outbound audio) and ``mark`` events for
flow control. The full spec is at
https://www.twilio.com/docs/voice/twiml/stream.

This Phase-4.1 bridge owns the *plumbing*:

- Accept the WebSocket.
- Resolve the call (the URL has ``?call_id=...``) and build the
  ``StreamSession``.
- Stream inbound audio frames into the configured STT provider.
- Synthesise placeholder responses through the configured TTS provider
  and write them back to the Twilio WebSocket as ``media`` events.
- Persist a ``voice_call_events`` row for every major transition.
- Honour the Phase 3.3 consent state and the Phase 3.4 record-toggle
  policy: if ``recording_consent='disabled_by_policy'`` the bridge
  refuses to open (the consent webhook would never have routed to a
  stream TwiML in the first place, but this is defense-in-depth).

The actual conversation engine — turn-taking, interruption, silence
detection, agent-runtime dispatch — lands in Phase 4.4. This module
gives that engine a clean interface to talk to.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import time
from collections.abc import AsyncIterator
from typing import Any

from app.db.database import SessionLocal
from app.db.voice_models import VoiceCall, VoiceCallEvent
from app.i18n.languages import tts_voice_for
from app.voice.memory_boundary import bound_voice_memory_boundary
from app.voice.request_auth import verify_twilio_signature
from app.voice.streaming.base import AudioChunk, StreamSession
from app.voice.streaming.engine import ConversationEngine, _summarise_turns
from app.voice.streaming.realtime_relay import (
    OpenAIRealtimeEngine,
    RealtimeUnavailable,
)
from app.voice.streaming.stt import get_stt_provider
from app.voice.streaming.tts import get_tts_provider
from fastapi import WebSocket, WebSocketDisconnect
from starlette.responses import Response

log = logging.getLogger(__name__)


async def handle_twilio_stream(websocket: WebSocket, call_id: str) -> None:
    """Drive one Twilio MediaStream connection from ``connected`` to ``stop``.

    Subprotocol negotiation: per RFC 6455 the server can only confirm a
    subprotocol the client offered. Twilio's MediaStreams WebSocket
    historically offered ``audio.twilio.com`` but current versions often
    offer nothing. A hardcoded ``subprotocol="twilio"`` triggers Twilio
    error 31924 (Stream - WebSocket - Bad Subprotocol) — the upgrade
    completes at TCP level but Twilio immediately tears the connection
    down before sending the ``start`` frame. The correct behaviour is
    to echo whatever the client offered (taking the first if multiple)
    or accept with no subprotocol when the client offered none.
    """
    # The start frame is client-controlled and therefore cannot authenticate
    # the socket. Twilio requires Media Stream endpoints to validate the
    # X-Twilio-Signature on the upgrade request. Refuse before accept(), DB
    # lookup, Agent loading or model construction so an unauthenticated client
    # cannot create memory, billing or inference effects.
    if not _verify_twilio_websocket(websocket):
        log.warning("stream upgrade refused — invalid Twilio signature")
        # Make the pre-upgrade transport contract explicit. Relying on
        # close-before-accept leaves HTTP denial mapping to the ASGI server.
        try:
            await websocket.send_denial_response(Response(status_code=403))
        except RuntimeError:
            # Older ASGI servers may not advertise the denial-response
            # extension. Closing before accept remains a fail-closed fallback.
            await websocket.close(code=4401, reason="provider authentication failed")
        return

    offered_header = websocket.headers.get("sec-websocket-protocol", "")
    offered = [p.strip() for p in offered_header.split(",") if p.strip()]
    if offered:
        await websocket.accept(subprotocol=offered[0])
    else:
        await websocket.accept()

    provider_start = await _authenticate_twilio_start(websocket)
    if provider_start is None:
        return
    account_sid, stream_sid, provider_call_sid = provider_start
    binding_started = time.monotonic()

    # Only an authenticated, structurally valid provider start may select a
    # call row. Bind all provider identifiers and consent before constructing
    # the StreamSession so unknown and inaccessible call IDs expose the same
    # external refusal as every other pre-engine binding failure.
    session: StreamSession | None = None
    agent_name = "planner"
    opening_message: str | None = None
    call_instructions: str | None = None
    refusal_reason: str | None = None
    db = SessionLocal()
    try:
        row = db.get(VoiceCall, call_id)
        if row is None:
            refusal_reason = "call_binding_failed"
        # Phase 4.5: the bridge opens for two states — 'granted' (Phase 3.3
        # callee said yes) and 'consent_bypassed' (Phase 4.5 tenant policy
        # skipped the prompt). Every other state means the WS shouldn't
        # have been routed here at all; refuse + audit.
        elif row.provider != "twilio":
            refusal_reason = "provider_mismatch"
        elif not row.external_call_sid or row.external_call_sid != provider_call_sid:
            refusal_reason = "call_sid_mismatch"
        elif row.recording_consent not in {"granted", "consent_bypassed"}:
            refusal_reason = "consent_forbids_streaming"

        if refusal_reason is not None:
            log.warning("stream binding refused reason=%s", refusal_reason)
        else:
            assert row is not None
            started = asyncio.Event()
            started.set()
            session = StreamSession(
                call_id=row.id,
                tenant_id=row.tenant_id,
                user_id=row.user_id,
                language=row.language or _default_call_language(),
                voice_id=row.voice_id or tts_voice_for(row.language),
                stream_sid=stream_sid,
                account_sid=account_sid,
                stream_started=started,
                memory_boundary=bound_voice_memory_boundary(
                    tenant_id=row.tenant_id,
                    user_id=row.user_id,
                    call_id=row.id,
                ),
            )
            # Phase 4.4: the call row may carry the agent_name in provenance
            # (set by place_call). Default to 'planner' if unset.
            provenance = row.provenance or {}
            agent_name = str(provenance.get("agent_name") or "planner")
            # Phase 4.5: the placement message becomes the opening greeting on
            # bypass-mode calls so the callee isn't greeted by silence. On
            # consent-prompt calls the prompt itself is the greeting, so we
            # only speak the message when consent was bypassed.
            opening_message = row.message if row.recording_consent == "consent_bypassed" else None
            # Read HERE, while the SQLAlchemy session remains open. db.commit()
            # expires mapped attributes, and no ORM object may outlive this
            # bounded binding transaction.
            call_instructions = row.call_instructions
    finally:
        db.close()

    if session is None:
        # Existing rows used to write+commit an audit event while unknown rows
        # returned immediately, creating a structural timing oracle. Keep the
        # external failure path read-only and apply one small bounded floor to
        # every call-binding refusal. Internal logs retain the stable reason.
        await asyncio.sleep(max(0.0, 0.010 - (time.monotonic() - binding_started)))
        await websocket.close(code=4401, reason="provider authentication failed")
        return

    inbound_queue: asyncio.Queue[AudioChunk | None] = asyncio.Queue(maxsize=512)

    async def _produce_audio() -> AsyncIterator[AudioChunk]:
        """Yield audio chunks from the queue until the bridge closes."""
        while True:
            item = await inbound_queue.get()
            if item is None:
                return
            yield item

    # Phase 4.6: pick the engine. ``openai_realtime`` (default) talks
    # directly to OpenAI's Realtime API for near-zero-latency natural
    # conversation. ``stt_tts_chain`` keeps the Phase 4.4 path
    # (Deepgram + planner agent + ElevenLabs) as a fallback for
    # operators who don't have an OpenAI key or who want to use a
    # different reasoning backend.
    llm_backend = (os.getenv("LLM_BACKEND") or "openai_realtime").lower()
    engine: ConversationEngine | OpenAIRealtimeEngine
    consumer_task: asyncio.Task[None] | None = None
    try:
        # Phase 4.6.1: load the Agent only after provider authentication. The
        # lookup may auto-seed tenant state and is therefore itself an effect.
        agent_spec = _load_agent_spec(tenant_id=session.tenant_id, agent_name=agent_name)
        if llm_backend == "openai_realtime" and os.getenv("OPENAI_API_KEY"):
            try:
                engine = OpenAIRealtimeEngine(
                    session=session,
                    websocket=websocket,
                    instructions=_resolve_instructions(agent_spec, call_instructions),
                    voice=_resolve_voice(agent_spec),
                    opening_message=opening_message,
                    agent_name=agent_name,
                    language=session.language,
                )
                log.info(
                    "stream call_id=%s using OpenAIRealtimeEngine (model=%s)",
                    session.call_id,
                    os.getenv("OPENAI_REALTIME_MODEL") or "default",
                )
            except RealtimeUnavailable as exc:
                log.warning("realtime backend unavailable, falling back to chain: %s", exc)
                engine = _build_chain_engine(session, websocket, agent_name, opening_message)
        else:
            engine = _build_chain_engine(session, websocket, agent_name, opening_message)

        consumer_task = asyncio.create_task(engine.run(_produce_audio()), name="stream-engine")
        # "opened" means a bound engine task exists, not merely that a socket
        # was accepted. Recording this earlier left synthetic open sessions
        # when provider construction failed.
        _persist_stream_open(session=session, agent_name=agent_name)
    except Exception as exc:
        log.exception("stream startup failed after authentication: %s", exc)
        if consumer_task is not None:
            consumer_task.cancel()
            with _suppress_cancel():
                await consumer_task
        _persist_stream_failure(session=session, reason="engine_start_failed")
        try:
            await websocket.close(code=1011, reason="stream startup failed")
        except Exception:
            pass
        return

    assert consumer_task is not None

    async def _read_twilio_events() -> None:
        """Pump Twilio MediaStream events until the stream ends.

        Returns when Twilio sends ``stop`` (call over) or the WebSocket
        disconnects. Everything else — ``connected``, ``start``, ``media`` —
        is handled here; ``stop``/disconnect are the only exits, mirroring
        the old inline loop.
        """
        try:
            while True:
                raw = await websocket.receive_text()
                event = _parse_event(raw)
                if event is None:
                    continue
                kind = event.get("event")
                if kind == "connected":
                    continue
                if kind == "start":
                    # A second start frame cannot change the identity already
                    # bound by _authenticate_twilio_start(). Ignore it rather
                    # than mutating the authenticated session.
                    continue
                if kind == "media":
                    payload = event.get("media")
                    if not isinstance(payload, dict):
                        log.warning("stream call_id=%s malformed media frame", session.call_id)
                        return
                    b64 = payload.get("payload", "")
                    if b64:
                        try:
                            data = base64.b64decode(b64)
                        except (ValueError, TypeError):
                            continue
                        chunk = AudioChunk(data=data, encoding="mulaw", sample_rate_hz=8000)
                        # Drop the chunk if the queue is at capacity — better
                        # to drop frames than block the WebSocket reader.
                        if not inbound_queue.full():
                            await inbound_queue.put(chunk)
                    continue
                if kind == "stop":
                    return
        except WebSocketDisconnect:
            log.info("stream call_id=%s websocket disconnected", session.call_id)

    reader_task = asyncio.create_task(_read_twilio_events(), name="stream-reader")
    terminal_error = False

    try:
        # Wait for EITHER side to finish. Twilio closing the stream
        # (``stop``/disconnect) is one way a call ends; the engine
        # deciding the conversation is over — silence exhausted, budget
        # kill-switch, agent farewell — is the other. Previously only
        # the Twilio side was observed: an engine that finished on its
        # own left ``consumer_task`` done and the reader loop still
        # blocked on ``receive_text``, so the WebSocket stayed open and
        # the call hung with nobody able to hang it up.
        done, pending = await asyncio.wait(
            {reader_task, consumer_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        for task in pending:
            with _suppress_cancel():
                await task
        for task in done:
            if task.cancelled():
                continue
            task_error = task.exception()
            if task_error is not None and not isinstance(task_error, asyncio.CancelledError):
                terminal_error = True
                log.warning(
                    "stream task %s ended with error: %s",
                    task.get_name(),
                    task_error,
                )
        if terminal_error:
            _persist_stream_failure(session=session, reason="engine_or_reader_failed")
    finally:
        await inbound_queue.put(None)
        if not consumer_task.done():
            consumer_task.cancel()
            with _suppress_cancel():
                await consumer_task
        _persist_stream_close(
            session=session,
            turns_summary=_summarise_engine_turns(engine),
        )
        try:
            if terminal_error:
                await websocket.close(code=1011, reason="stream runtime failed")
            else:
                await websocket.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_event(raw: str) -> dict[str, Any] | None:
    try:
        event = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return event if isinstance(event, dict) else None


def _public_websocket_url(websocket: WebSocket) -> str:
    """Return the exact public WebSocket URL Twilio was configured to call."""
    base = (os.getenv("PUBLIC_BASE_URL") or "").rstrip("/")
    if not base:
        return str(websocket.url)
    ws_base = base.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
    path = websocket.url.path
    query = websocket.url.query
    return f"{ws_base}{path}" + (f"?{query}" if query else "")


def _verify_twilio_websocket(websocket: WebSocket) -> bool:
    """Authenticate the WebSocket upgrade before accepting or doing work."""
    signature = websocket.headers.get("x-twilio-signature", "")
    return verify_twilio_signature(
        url=_public_websocket_url(websocket),
        params={},
        signature=signature,
    )


async def _authenticate_twilio_start(
    websocket: WebSocket,
) -> tuple[str, str, str] | None:
    """Authenticate the bounded provider prelude without selecting a call.

    The bounded prelude accepts only Twilio's optional ``connected`` frame
    followed by ``start``. Media before identity binding is a protocol/auth
    failure and never reaches an engine queue.
    """
    refusal_reason = "invalid_start"
    try:
        for _ in range(3):
            raw = await asyncio.wait_for(websocket.receive_text(), timeout=5.0)
            event = _parse_event(raw)
            if event is None:
                break
            kind = event.get("event")
            if kind == "connected":
                continue
            if kind != "start":
                refusal_reason = "frame_before_start"
                break

            start = event.get("start")
            if not isinstance(start, dict):
                break
            account_sid = start.get("accountSid")
            stream_sid = start.get("streamSid")
            call_sid = start.get("callSid")
            expected_account_sid = os.getenv("TWILIO_ACCOUNT_SID")

            if not expected_account_sid:
                refusal_reason = "account_not_configured"
                break
            if account_sid != expected_account_sid:
                refusal_reason = "account_sid_mismatch"
                break
            if not isinstance(call_sid, str) or not call_sid:
                refusal_reason = "call_sid_missing"
                break
            if not isinstance(stream_sid, str) or not stream_sid:
                refusal_reason = "stream_sid_missing"
                break

            return account_sid, stream_sid, call_sid
    except (TimeoutError, WebSocketDisconnect):
        refusal_reason = "start_timeout_or_disconnect"
    except Exception as exc:
        refusal_reason = "start_transport_failure"
        log.warning("stream start transport failed: %s", exc.__class__.__name__)

    log.warning(
        "stream refused before call lookup and engine start reason=%s",
        refusal_reason,
    )
    try:
        await websocket.close(code=4401, reason="provider authentication failed")
    except Exception:
        pass
    return None


def _default_call_language() -> str:
    """Language to open a call in when the caller stated none.

    Deliberately separate from ``app.i18n.DEFAULT_LANGUAGE`` (en-US),
    which is the platform-wide default for Chat and the UI. Outbound
    voice is a Netherlands-first product: an unstated call language
    means Dutch, not English. Keeping the two apart means changing the
    calling default never silently re-languages Chat.

    The agent still switches the moment the callee answers in another
    language — see the LANGUAGE directive in ``realtime_relay``.
    """
    configured = (os.getenv("AGENT_CALL_DEFAULT_LANGUAGE") or "").strip()
    return configured or "nl-NL"


def _resolve_instructions(
    agent_spec: dict[str, Any] | None,
    call_instructions: str | None = None,
) -> str:
    """Assemble the system prompt: identity floor, then persona, then brief.

    The floor is not a fallback
    ---------------------------
    ``DEFAULT_INSTRUCTIONS`` used to be the LAST resort — reachable only when no
    agent record existed. But ``_load_agent_spec`` auto-seeds on first call, so
    in practice every tenant has agent rows and the phone identity was never
    reached at all.

    That is how call ``e6fc51cf`` was given the ``coding`` agent's prompt — *"You
    are a coding agent. You propose code diffs in unified-diff format"* — as its
    entire persona on a live phone line. Nothing told it who it was, that it was
    on a call, or that it must not claim to send messages. Handed a four-word
    brief and a persona that makes no sense down a telephone, the model invented
    a caller named Sarah arriving at 3 PM and said so, confidently, to a real
    person.

    So the identity rules are now a FLOOR. They are stated on every call, first,
    and everything else adds to them. An agent record can give the call a role;
    it cannot say who is speaking, deny being on a phone call, or license a
    claim the floor forbids.

    Ordering, and why the brief still cannot redefine identity
    ---------------------------------------------------------
      1. ``DEFAULT_INSTRUCTIONS`` — always, unconditionally.
      2. ``OPENAI_REALTIME_INSTRUCTIONS`` (operator) or the agent's
         ``system_prompt`` (tenant), as an ADDITIONAL role.
      3. ``call_instructions`` — the brief for this one call.

    Each layer is subordinate to the one above it and is labelled as such. The
    brief is appended rather than substituted for the same reason as before: the
    persona is operator and tenant configuration, the brief arrives in a request
    body, and a request body must not be able to overwrite "you are Youtab, a
    real person on a phone call" with arbitrary system-level identity. That
    property is unchanged — what changed is that the identity now exists to be
    protected on every call rather than on calls that happened to have no agent.

    Note for operators: ``OPENAI_REALTIME_INSTRUCTIONS`` now ADDS to the floor
    rather than replacing it. A white-label deployment that needs to replace the
    identity entirely is a deliberate feature and not this variable's accidental
    side effect.
    """
    from app.voice.streaming.realtime_relay import DEFAULT_INSTRUCTIONS

    sections = [DEFAULT_INSTRUCTIONS]

    env_override = (os.getenv("OPENAI_REALTIME_INSTRUCTIONS") or "").strip()
    agent_persona = ""
    if agent_spec:
        agent_persona = str(agent_spec.get("system_prompt") or "").strip()
    persona = env_override or agent_persona
    if persona:
        sections.append(
            "ADDITIONAL ROLE — this adds to who you are above and "
            "never replaces it. If it conflicts with the identity rules above, "
            "the identity rules win:\n" + persona
        )

    brief = (call_instructions or "").strip()
    if brief:
        sections.append(
            "THIS CALL — the person who asked you to make it wrote the "
            "following brief. Follow it, within everything above:\n" + brief
        )

    return "\n\n".join(sections)


def _resolve_voice(agent_spec: dict[str, Any] | None) -> str | None:
    """Resolve the realtime voice name.

    Lookup order:
      1. ``OPENAI_REALTIME_VOICE`` env — operator-wide override.
      2. The agent's ``voice`` column (Phase 4.6.1 — per-tenant voice).
      3. ``None`` → engine falls through to its hardcoded default
         (``alloy``).
    """
    env_override = (os.getenv("OPENAI_REALTIME_VOICE") or "").strip()
    if env_override:
        return env_override
    if agent_spec and (agent_spec.get("voice") or "").strip():
        return str(agent_spec["voice"]).strip()
    return None


def _load_agent_spec(*, tenant_id: str, agent_name: str) -> dict[str, Any] | None:
    """Look up the agent record for this tenant; auto-seed on first call.

    The seed (``ensure_seeded_for_tenant``) is idempotent and runs only
    when the tenant has no agent rows yet. After seeding we re-fetch so
    the call benefits from the seeded persona without waiting for the
    next call.
    """
    try:
        from app.agents.registry import ensure_seeded_for_tenant, get_agent_for
    except Exception as exc:
        log.warning("agent registry unavailable: %s", exc)
        return None
    try:
        spec = get_agent_for(agent_name, tenant_id=tenant_id) or None
        if spec is None:
            inserted = ensure_seeded_for_tenant(tenant_id=tenant_id)
            if inserted:
                log.info("seeded %d default agents for tenant=%s", inserted, tenant_id)
                spec = get_agent_for(agent_name, tenant_id=tenant_id) or None
        return spec
    except Exception as exc:
        log.warning(
            "agent lookup/seed failed for tenant=%s agent=%s: %s",
            tenant_id,
            agent_name,
            exc,
        )
        return None


def _build_chain_engine(
    session: StreamSession,
    websocket: WebSocket,
    agent_name: str,
    opening_message: str | None,
) -> ConversationEngine:
    """Legacy STT→agent→TTS engine. Used when LLM_BACKEND != openai_realtime
    or when OPENAI_API_KEY is missing."""
    return ConversationEngine(
        session=session,
        websocket=websocket,
        stt=get_stt_provider(),
        tts=get_tts_provider(),
        agent_name=agent_name,
        opening_message=opening_message,
    )


def _summarise_engine_turns(engine) -> dict[str, Any]:
    """Pick the right summariser for whichever engine ran.

    ConversationEngine emits :class:`TurnRecord` instances (with timing).
    OpenAIRealtimeEngine emits dicts (no per-turn timing — server-side
    VAD owns that). We normalise to the same shape so reports don't have
    to branch.
    """
    turns = getattr(engine, "turns", None) or []
    memory_report = getattr(engine, "memory_report", None)
    if memory_report is None:
        session = getattr(engine, "session", None)
        boundary = getattr(session, "memory_boundary", None)
        memory_report = boundary.no_write_report() if boundary is not None else None
    durable_memory = memory_report.as_dict() if memory_report is not None else None
    if not turns:
        return {"turns": [], "n_turns": 0, "durable_memory": durable_memory}

    first = turns[0]
    if isinstance(first, dict):
        return {
            "turns": [
                {
                    "transcript": t.get("transcript", ""),
                    "response": t.get("response", ""),
                    "duration_ms": int(t.get("duration_ms") or 0),
                    "error": t.get("error"),
                    "recalled_count": int(t.get("recalled_count") or 0),
                    "durable_memory": t.get("durable_memory") or durable_memory,
                }
                for t in turns
            ],
            "n_turns": len(turns),
            "durable_memory": durable_memory,
        }
    summary = _summarise_turns(turns)
    summary["durable_memory"] = durable_memory
    return summary


async def _send_tts_response(
    *,
    websocket: WebSocket,
    tts,
    session: StreamSession,
    reply_text: str,
) -> None:
    """Stream a TTS response back to Twilio as ``media`` events."""
    if session.stream_sid is None:
        # Twilio hasn't started the stream yet; skip outbound until it has.
        return
    seq = 0
    async for chunk in tts.synthesise(reply_text, session=session):
        seq += 1
        envelope = {
            "event": "media",
            "streamSid": session.stream_sid,
            "media": {
                "payload": base64.b64encode(chunk.data).decode("ascii"),
            },
        }
        try:
            await websocket.send_text(json.dumps(envelope))
        except Exception as exc:
            log.warning("stream send failed call_id=%s: %s", session.call_id, exc)
            return
    # Send a mark so we know when Twilio has finished playing the audio.
    mark_envelope = {
        "event": "mark",
        "streamSid": session.stream_sid,
        "mark": {"name": f"tts-{seq}"},
    }
    try:
        await websocket.send_text(json.dumps(mark_envelope))
    except Exception:
        pass


def _persist_stream_open(*, session: StreamSession, agent_name: str) -> None:
    db = SessionLocal()
    try:
        db.add(
            VoiceCallEvent(
                call_id=session.call_id,
                tenant_id=session.tenant_id,
                kind="stream_opened",
                payload={
                    "stt": os.getenv("STT_PROVIDER") or "echo",
                    "tts": os.getenv("TTS_PROVIDER") or "echo",
                    "agent": agent_name,
                    "durable_memory": session.memory_boundary.no_write_report().as_dict(),
                },
            )
        )
        db.commit()
    finally:
        db.close()


def _persist_stream_failure(*, session: StreamSession, reason: str) -> None:
    """Best-effort terminal audit for a bound stream that never started."""
    db = SessionLocal()
    try:
        db.add(
            VoiceCallEvent(
                call_id=session.call_id,
                tenant_id=session.tenant_id,
                kind="stream_failed",
                payload={"reason": reason},
            )
        )
        db.commit()
    except Exception as exc:
        log.warning("stream failure event write failed: %s", exc)
    finally:
        db.close()


def _persist_stream_close(*, session: StreamSession, turns_summary: dict[str, Any]) -> None:
    db = SessionLocal()
    try:
        db.add(
            VoiceCallEvent(
                call_id=session.call_id,
                tenant_id=session.tenant_id,
                kind="stream_closed",
                payload={
                    "bytes_in": session.bytes_in,
                    "bytes_out": session.bytes_out,
                    "transcripts": len(session.transcripts),
                    "n_turns": turns_summary.get("n_turns", 0),
                    "turns": turns_summary.get("turns", []),
                    "durable_memory": turns_summary.get("durable_memory"),
                },
            )
        )
        db.commit()

        # The final turns are now durable — finalise any inbound voicemail from
        # the authoritative signal (the stream close), off the event loop so
        # report generation + SMTP never block the WebSocket teardown.
        try:
            from app.voice.inbound import schedule_voicemail_finalize

            schedule_voicemail_finalize(session.call_id, notify=True)
        except Exception as exc:
            log.warning("voicemail finalise after stream close failed: %s", exc)
    except Exception as exc:
        log.warning("stream close event write failed: %s", exc)
    finally:
        db.close()


class _suppress_cancel:
    """Context manager that swallows CancelledError on awaiting the task.

    Avoids a noisy traceback every time we tear down the stream.
    """

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return exc_type is asyncio.CancelledError
