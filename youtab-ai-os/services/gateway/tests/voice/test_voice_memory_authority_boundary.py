"""Voice recording permission must never impersonate Memory authority."""

from __future__ import annotations

import inspect
import json
from datetime import datetime

import pytest
from app.brain.contracts import MemoryWriteDisposition
from app.voice.memory_boundary import (
    DatabaseVoiceMemoryGrantResolver,
    VOICE_MEMORY_AUTHORITY_NOT_ESTABLISHED,
    VoiceMemoryGrant,
    VoiceMemoryReport,
    bound_voice_memory_boundary,
    current_voice_memory_boundary,
)
from app.voice.streaming.base import StreamSession, Transcript
from app.voice.streaming.brain_turn import VoiceBrainTurnResult
from app.voice.streaming.bridge import _summarise_engine_turns
from app.voice.streaming.engine import ConversationEngine
from app.voice.streaming.realtime_relay import OpenAIRealtimeEngine
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker


class _WebSocket:
    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send_text(self, payload: str) -> None:
        self.sent.append(payload)


class _STT:
    name = "test"


class _TTS:
    name = "test"

    async def synthesise(self, text, *, session):
        del text, session
        if False:
            yield None


class _GrantResolver:
    def __init__(self, *, active: bool = True) -> None:
        self.active = active
        self.calls = 0

    def resolve_current(
        self, *, tenant_id: str, user_id: str, now: datetime
    ) -> VoiceMemoryGrant | None:
        del now
        self.calls += 1
        if not self.active:
            return None
        return VoiceMemoryGrant("grant-1", tenant_id, user_id, 7)


def _database_grant_resolver() -> tuple[DatabaseVoiceMemoryGrantResolver, sessionmaker]:
    engine = create_engine("sqlite://")
    factory = sessionmaker(bind=engine)
    with factory.begin() as db:
        db.execute(
            text(
                "CREATE TABLE voice_memory_grants ("
                "id TEXT NOT NULL, tenant_id TEXT NOT NULL, user_id TEXT NOT NULL, "
                "capability TEXT NOT NULL, grant_epoch INTEGER NOT NULL, "
                "expires_at TIMESTAMP NULL, revoked_at TIMESTAMP NULL)"
            )
        )
    return DatabaseVoiceMemoryGrantResolver(factory), factory


def _session(*, authorized: bool = False, resolver: _GrantResolver | None = None) -> StreamSession:
    grant_resolver = resolver or _GrantResolver(active=authorized)
    return StreamSession(
        call_id="call-1",
        tenant_id="tenant-1",
        user_id="user-1",
        language="en-US",
        voice_id="voice-1",
        stream_sid="stream-1",
        memory_boundary=(
            bound_voice_memory_boundary(
                tenant_id="tenant-1",
                user_id="user-1",
                call_id="call-1",
                resolver=grant_resolver,
            )
            if authorized or resolver is not None
            else current_voice_memory_boundary()
        ),
    )


def _brain_result(*, written: bool = False, disposition: str = "not_attempted"):
    return VoiceBrainTurnResult(
        response="I can still answer.",
        recalled_ids=["memory-1"],
        recalled_reference=[{"id": "memory-1", "trusted": False, "content": "useful fact"}],
        brain={
            "brain_run_id": "brain-1",
            "outcome": "completed",
            "engine_ref": None,
            "memory_disposition": disposition,
            "memory_written": written,
            "recall_count": 1,
            "brain_name": "Simorgh",
            "identity_revision": "test",
        },
        recall_ms=1.0,
        brain_overhead_ms=2.0,
        outcome="completed",
        durable_memory=VoiceMemoryReport(
            attempted=disposition != "not_attempted",
            written=written,
            disposition=disposition,
            reason=None if written else VOICE_MEMORY_AUTHORITY_NOT_ESTABLISHED,
        ),
    )


def test_recording_consent_cannot_be_passed_to_the_memory_authority_resolver() -> None:
    """The resolver is structurally independent of recording permission."""

    assert list(inspect.signature(current_voice_memory_boundary).parameters) == []
    report = current_voice_memory_boundary().no_write_report()
    assert report.as_dict() == {
        "attempted": False,
        "written": False,
        "disposition": "not_attempted",
        "reason": VOICE_MEMORY_AUTHORITY_NOT_ESTABLISHED,
    }
    assert "recording_consent" not in inspect.signature(bound_voice_memory_boundary).parameters
    resolver = _GrantResolver()
    bound = bound_voice_memory_boundary(
        tenant_id="tenant-1", user_id="user-1", call_id="call-1", resolver=resolver
    )
    resolved = bound.resolve_current()
    assert resolved.durable_write_authorized is True
    assert resolved.authority is not None
    assert resolved.authority.grant_reference == "voice-memory-grant:grant-1:epoch:7"
    assert resolved.authority.consent_basis.value == "explicit_voice_memory_grant"
    assert resolved.authority.retention_expires_at is None


def test_database_resolver_observes_independent_revocation() -> None:
    resolver, factory = _database_grant_resolver()
    with factory.begin() as db:
        db.execute(
            text(
                "INSERT INTO voice_memory_grants "
                "(id, tenant_id, user_id, capability, grant_epoch) "
                "VALUES ('grant-1', 'tenant-1', 'user-1', 'long_term_memory', 3)"
            )
        )

    assert resolver.resolve_current(
        tenant_id="tenant-1", user_id="user-1", now=datetime.now().astimezone()
    ) == VoiceMemoryGrant("grant-1", "tenant-1", "user-1", 3)

    with factory.begin() as db:
        db.execute(
            text("UPDATE voice_memory_grants SET revoked_at = CURRENT_TIMESTAMP WHERE id='grant-1'")
        )
    assert (
        resolver.resolve_current(
            tenant_id="tenant-1", user_id="user-1", now=datetime.now().astimezone()
        )
        is None
    )


def test_database_resolver_denies_ambiguous_active_grants() -> None:
    resolver, factory = _database_grant_resolver()
    with factory.begin() as db:
        for grant_id, epoch in (("grant-1", 1), ("grant-2", 2)):
            db.execute(
                text(
                    "INSERT INTO voice_memory_grants "
                    "(id, tenant_id, user_id, capability, grant_epoch) "
                    "VALUES (:id, 'tenant-1', 'user-1', 'long_term_memory', :epoch)"
                ),
                {"id": grant_id, "epoch": epoch},
            )

    assert (
        resolver.resolve_current(
            tenant_id="tenant-1", user_id="user-1", now=datetime.now().astimezone()
        )
        is None
    )


def test_database_resolver_fails_closed_when_authority_store_is_unavailable() -> None:
    def unavailable():
        raise RuntimeError("database unavailable")

    resolver = DatabaseVoiceMemoryGrantResolver(unavailable)
    assert (
        resolver.resolve_current(
            tenant_id="tenant-1", user_id="user-1", now=datetime.now().astimezone()
        )
        is None
    )


@pytest.mark.asyncio
async def test_chain_keeps_brain_recall_and_reasoning_but_does_not_fake_a_write(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    async def fake_voice_turn(**kwargs):
        captured.update(kwargs)
        return _brain_result()

    monkeypatch.setattr(
        "app.voice.streaming.engine.run_voice_brain_turn",
        fake_voice_turn,
    )
    engine = ConversationEngine(
        session=_session(),
        websocket=_WebSocket(),
        stt=_STT(),
        tts=_TTS(),
    )

    await engine._handle_turn(Transcript(text="What did we decide?"))

    # The caller requests continuity; run_voice_brain_turn independently
    # resolves and attenuates that request before any durable effect.
    assert captured["persist_memory"] is True
    assert captured["memory_boundary"] is engine.session.memory_boundary
    assert engine.turns[0].response == "I can still answer."
    assert engine.turns[0].recalled_ids == ["memory-1"]
    assert engine.turns[0].durable_memory is not None
    assert engine.turns[0].durable_memory.as_dict()["reason"] == (
        VOICE_MEMORY_AUTHORITY_NOT_ESTABLISHED
    )


def test_unresolved_boundary_refuses_a_claimed_unauthorized_write() -> None:
    resolved = current_voice_memory_boundary().resolve_current()
    with pytest.raises(RuntimeError, match="without current authority"):
        resolved.report_brain_outcome({"memory_written": True, "memory_disposition": "persisted"})


@pytest.mark.asyncio
async def test_bound_chain_preserves_governed_voice_memory_capability(monkeypatch) -> None:
    captured: dict[str, object] = {}

    async def fake_voice_turn(**kwargs):
        captured.update(kwargs)
        return _brain_result(written=True, disposition="persisted")

    monkeypatch.setattr("app.voice.streaming.engine.run_voice_brain_turn", fake_voice_turn)
    engine = ConversationEngine(
        session=_session(authorized=True),
        websocket=_WebSocket(),
        stt=_STT(),
        tts=_TTS(),
    )

    await engine._handle_turn(Transcript(text="remember this call"))

    assert captured["persist_memory"] is True
    assert engine.turns[0].durable_memory is not None
    assert engine.turns[0].durable_memory.written is True


@pytest.mark.asyncio
async def test_revoked_grant_denies_the_next_turn_without_reducing_reasoning(monkeypatch) -> None:
    resolver = _GrantResolver(active=True)
    responses = iter(
        [
            _brain_result(written=True, disposition="persisted"),
            _brain_result(written=False, disposition="not_attempted"),
        ]
    )

    async def fake_voice_turn(**kwargs):
        # Exercise the real resolver timing even though this test stubs the Brain.
        resolved = kwargs["memory_boundary"].resolve_current()
        result = next(responses)
        result.durable_memory = resolved.report_brain_outcome(result.brain)
        return result

    monkeypatch.setattr("app.voice.streaming.engine.run_voice_brain_turn", fake_voice_turn)
    engine = ConversationEngine(
        session=_session(resolver=resolver), websocket=_WebSocket(), stt=_STT(), tts=_TTS()
    )

    await engine._handle_turn(Transcript(text="remember this authorized turn"))
    resolver.active = False
    await engine._handle_turn(Transcript(text="continue reasoning after revocation"))

    assert engine.turns[0].durable_memory is not None
    assert engine.turns[0].durable_memory.written is True
    assert engine.turns[1].response == "I can still answer."
    assert engine.turns[1].durable_memory is not None
    assert engine.turns[1].durable_memory.attempted is False
    assert resolver.calls == 2


@pytest.mark.asyncio
async def test_realtime_turn_and_event_explicitly_report_no_durable_memory(monkeypatch) -> None:
    engine = OpenAIRealtimeEngine(session=_session(), websocket=_WebSocket())
    events: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        engine, "_persist_event", lambda kind, payload: events.append((kind, payload))
    )

    class _Events:
        def __aiter__(self):
            self._events = iter(
                [
                    json.dumps(
                        {
                            "type": "conversation.item.input_audio_transcription.completed",
                            "transcript": "hello",
                        }
                    ),
                    json.dumps({"type": "response.output_audio_transcript.delta", "delta": "hi"}),
                    json.dumps({"type": "response.done"}),
                ]
            )
            return self

        async def __anext__(self):
            try:
                return next(self._events)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

    await engine._forward_openai_events(_Events())

    assert engine.turns[0]["transcript"] == "hello"
    assert engine.turns[0]["response"] == "hi"
    report = engine.turns[0]["durable_memory"]
    assert report["written"] is False
    assert report["reason"] == VOICE_MEMORY_AUTHORITY_NOT_ESTABLISHED
    assert events[-1][0] == "transcript_turn"
    assert events[-1][1]["durable_memory"] == report
    summary = _summarise_engine_turns(engine)
    assert summary["durable_memory"] == report
    assert summary["turns"][0]["durable_memory"] == report


@pytest.mark.asyncio
async def test_bound_realtime_turn_uses_governed_memory_and_reports_real_receipt(
    monkeypatch,
) -> None:
    engine = OpenAIRealtimeEngine(session=_session(authorized=True), websocket=_WebSocket())
    monkeypatch.setattr(engine, "_persist_event", lambda *_args, **_kwargs: None)

    async def persisted(_self, **kwargs):
        assert kwargs["authority"].grant_reference == "voice-memory-grant:grant-1:epoch:7"
        assert kwargs["source"].value == "call_segment"
        return MemoryWriteDisposition.PERSISTED, None

    monkeypatch.setattr("app.brain.memory_link.BrainMemory.remember_turn", persisted)

    class _Events:
        def __aiter__(self):
            self._events = iter(
                [
                    json.dumps(
                        {
                            "type": "conversation.item.input_audio_transcription.completed",
                            "transcript": "remember this",
                        }
                    ),
                    json.dumps(
                        {"type": "response.output_audio_transcript.delta", "delta": "remembered"}
                    ),
                    json.dumps({"type": "response.done"}),
                ]
            )
            return self

        async def __anext__(self):
            try:
                return next(self._events)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

    await engine._forward_openai_events(_Events())

    assert engine.turns[0]["durable_memory"]["written"] is True
    assert engine.memory_report.written is True


@pytest.mark.asyncio
async def test_realtime_rechecks_revocation_before_each_durable_write(monkeypatch) -> None:
    resolver = _GrantResolver(active=True)
    engine = OpenAIRealtimeEngine(session=_session(resolver=resolver), websocket=_WebSocket())
    writes = 0

    async def persisted(_self, **kwargs):
        nonlocal writes
        del kwargs
        writes += 1
        return MemoryWriteDisposition.PERSISTED, None

    monkeypatch.setattr("app.brain.memory_link.BrainMemory.remember_turn", persisted)

    first = await engine._remember_realtime_turn(user="remember", assistant="stored")
    resolver.active = False
    second = await engine._remember_realtime_turn(user="still answer", assistant="without write")

    assert first.written is True
    assert second.as_dict() == {
        "attempted": False,
        "written": False,
        "disposition": "not_attempted",
        "reason": VOICE_MEMORY_AUTHORITY_NOT_ESTABLISHED,
    }
    assert writes == 1
    assert resolver.calls == 2


@pytest.mark.asyncio
async def test_legacy_direct_helper_cannot_bypass_the_brain_boundary(monkeypatch) -> None:
    called = False

    class _Bus:
        async def remember(self, event):
            nonlocal called
            called = True

    monkeypatch.setattr("app.memory.bus.get_memory_bus", lambda: _Bus())
    engine = ConversationEngine(
        session=_session(),
        websocket=_WebSocket(),
        stt=_STT(),
        tts=_TTS(),
    )

    report = await engine._remember_segment("private words", role="user")

    assert called is False
    assert report.written is False
    assert report.reason == VOICE_MEMORY_AUTHORITY_NOT_ESTABLISHED
