"""Agent Call UI contract, OWASP boundary, and latency regression tests."""

from __future__ import annotations

import importlib.util
import json
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from app.db.voice_models import VoiceCall, VoiceCallEvent
from app.voice import routes, service, twilio_client
from app.voice.routes import PlaceCallRequest
from app.voice.service import CallIdempotencyConflictError
from app.voice.streaming.base import StreamSession
from app.voice.streaming.realtime_relay import (
    SERVER_VAD_SILENCE_DURATION_MS,
    OpenAIRealtimeEngine,
)
from fastapi import HTTPException
from pydantic import ValidationError
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from starlette.requests import Request


class _FakeTwilioRestError(Exception):
    """Stand-in exception type used by the lazy Twilio SDK wrapper."""


class _FakeCalls:
    def __init__(self) -> None:
        self.create_args: list[dict] = []

    def create(self, **kwargs):
        self.create_args.append(kwargs)
        return SimpleNamespace(
            sid="CA-test",
            status="queued",
            direction="outbound-api",
            from_formatted=kwargs["from_"],
            to_formatted=kwargs["to"],
            uri="/Calls/CA-test.json",
        )


class _FakeClient:
    latest: _FakeClient | None = None

    def __init__(self, _sid: str, _token: str) -> None:
        self.calls = _FakeCalls()
        type(self).latest = self


def _install_fake_twilio(monkeypatch: pytest.MonkeyPatch) -> None:
    # This unit isolates the Twilio request shape; emergency-authority behavior
    # is exercised independently by test_communication_effect_kill_switch.py.
    monkeypatch.setattr(
        twilio_client, "communication_effect_permit", lambda _db=None: nullcontext()
    )
    monkeypatch.setattr(
        twilio_client,
        "twilio_create_call",
        lambda _authority, **kwargs: _FakeClient("AC-test", "secret").calls.create(
            **kwargs["create_args"]
        ),
    )


def _place_outbound_call() -> None:
    twilio_client.place_outbound_call(
        from_number="+31611111111",
        to_number="+31622222222",
        twiml_url="https://api.example.test/twiml",
        status_callback_url="https://api.example.test/status",
    )


def test_interactive_call_omits_synchronous_amd(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: synchronous AMD caused seconds of dead air before MediaStream."""
    _install_fake_twilio(monkeypatch)

    _place_outbound_call()

    assert _FakeClient.latest is not None
    request = _FakeClient.latest.calls.create_args[0]
    assert "machine_detection" not in request


def test_explicit_noninteractive_amd_remains_available(monkeypatch: pytest.MonkeyPatch) -> None:
    """Callers that explicitly need voicemail detection can still opt in."""
    _install_fake_twilio(monkeypatch)

    twilio_client.place_outbound_call(
        from_number="+31611111111",
        to_number="+31622222222",
        twiml_url="https://api.example.test/twiml",
        status_callback_url="https://api.example.test/status",
        machine_detection="Enable",
    )

    assert _FakeClient.latest is not None
    assert _FakeClient.latest.calls.create_args[0]["machine_detection"] == "Enable"


@pytest.mark.parametrize(
    "payload",
    [
        {"to_number": "0612345678", "message": "hello"},
        {"to_number": "+0123456789", "message": "hello"},
        {"to_number": "+31612345678", "message": "hello", "tenant_id": "forged"},
        {"to_number": "+31612345678", "message": "hello", "agent_name": "../admin"},
    ],
)
def test_place_call_schema_rejects_unsafe_input(payload: dict) -> None:
    """A03/A04: malformed E.164, unknown authority, and unsafe names fail closed."""
    with pytest.raises(ValidationError):
        PlaceCallRequest.model_validate(payload)


def test_place_call_schema_accepts_bounded_ui_payload() -> None:
    """The exact frontend payload remains provider-neutral and accepted."""
    req = PlaceCallRequest.model_validate(
        {
            "to_number": "+31612345678",
            "message": "  Hello from Youtab  ",
            "language": "en-US",
            "caller_id_mode": "user",
            "agent_name": "planner",
        }
    )
    assert req.message == "Hello from Youtab"


def _install_sqlite_call_service(monkeypatch: pytest.MonkeyPatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    VoiceCall.__table__.create(engine)
    VoiceCallEvent.__table__.create(engine)
    session_factory = sessionmaker(bind=engine)
    monkeypatch.setattr(service, "SessionLocal", session_factory)
    monkeypatch.setattr(
        service,
        "resolve_caller_id",
        lambda **_kwargs: {
            "from_number": "+31611111111",
            "display_name": "Youtab",
            "verified": True,
        },
    )
    monkeypatch.setattr(
        service,
        "resolve_preference",
        lambda **_kwargs: SimpleNamespace(
            record_calls_enabled=False,
            consent_mode="bypass",
            production_safety_strict=False,
            jurisdiction_override=None,
        ),
    )
    monkeypatch.setenv("CALL_PROVIDER", "simulated")
    monkeypatch.setenv("STREAMING_MODE", "stream")
    return session_factory


def _service_call(*, tenant: str, key: str, message: str = "hello") -> dict:
    return service.place_call(
        tenant_id=tenant,
        user_id="user-1",
        to_number="+31622222222",
        message=message,
        agent_name="planner",
        idempotency_key=key,
    )


def test_billable_call_idempotency_is_tenant_scoped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A04: retries reuse one call while another tenant has an independent keyspace."""
    session_factory = _install_sqlite_call_service(monkeypatch)

    first = _service_call(tenant="tenant-a", key="agent-call-1234567890abcdef")
    replay = _service_call(tenant="tenant-a", key="agent-call-1234567890abcdef")
    other = _service_call(tenant="tenant-b", key="agent-call-1234567890abcdef")

    assert first["call_id"] == replay["call_id"]
    assert replay["idempotent_replay"] is True
    assert other["call_id"] != first["call_id"]
    with session_factory() as db:
        assert db.query(VoiceCall).count() == 2


def test_idempotency_key_reuse_with_different_payload_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A04: a key cannot silently alias a different destination or message."""
    _install_sqlite_call_service(monkeypatch)
    _service_call(tenant="tenant-a", key="agent-call-1234567890abcdef")

    with pytest.raises(CallIdempotencyConflictError):
        _service_call(
            tenant="tenant-a",
            key="agent-call-1234567890abcdef",
            message="different",
        )


def test_idempotency_migration_upgrade_and_downgrade_round_trip() -> None:
    """The applied schema and its rollback are executable, not documentary SQL."""
    migration_path = (
        Path(__file__).parents[2] / "alembic" / "versions" / "0045_voice_call_idempotency.py"
    )
    spec = importlib.util.spec_from_file_location("voice_call_idempotency", migration_path)
    assert spec is not None and spec.loader is not None
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)

    engine = create_engine("sqlite://")
    with engine.begin() as connection:
        connection.exec_driver_sql(
            "CREATE TABLE voice_calls (id VARCHAR PRIMARY KEY, tenant_id VARCHAR NOT NULL)"
        )
        migration.op = Operations(MigrationContext.configure(connection))

        migration.upgrade()
        assert "idempotency_key" in {
            column["name"] for column in inspect(connection).get_columns("voice_calls")
        }
        indexes = {index["name"]: index for index in inspect(connection).get_indexes("voice_calls")}
        assert indexes["uq_voice_calls_tenant_idempotency_key"]["unique"] == 1

        migration.downgrade()
        assert "idempotency_key" not in {
            column["name"] for column in inspect(connection).get_columns("voice_calls")
        }


@pytest.mark.asyncio
async def test_route_derives_tenant_and_user_from_authenticated_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A01/BOLA: body fields cannot select the tenant or user being billed."""
    captured: dict = {}

    def _fake_place_call(**kwargs):
        captured.update(kwargs)
        return {"ok": True, "call_id": "call-1", "status": "initiated"}

    monkeypatch.setattr(routes, "place_call", _fake_place_call)
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/voice/calls",
            "headers": [(b"idempotency-key", b"ui-1234567890abcdef")],
        }
    )
    payload = PlaceCallRequest(to_number="+31612345678", message="hello")

    await routes.place_call_endpoint(
        payload,
        request,
        user={"tenant_id": "tenant-from-jwt", "user_id": "user-from-jwt"},
    )

    assert captured["tenant_id"] == "tenant-from-jwt"
    assert captured["user_id"] == "user-from-jwt"
    assert captured["idempotency_key"] == "ui-1234567890abcdef"


@pytest.mark.asyncio
async def test_route_rejects_malformed_idempotency_key() -> None:
    """A04: billable placement keys are bounded before reaching persistence."""
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/voice/calls",
            "headers": [(b"idempotency-key", b"bad key")],
        }
    )
    payload = PlaceCallRequest(to_number="+31612345678", message="hello")

    with pytest.raises(HTTPException) as exc_info:
        await routes.place_call_endpoint(
            payload,
            request,
            user={"tenant_id": "tenant", "user_id": "user"},
        )
    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_browser_body_idempotency_avoids_custom_cors_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A05: browser placement works with the existing Cloudflare header allow-list."""
    captured: dict = {}
    monkeypatch.setattr(
        routes,
        "place_call",
        lambda **kwargs: (
            captured.update(kwargs) or {"ok": True, "call_id": "call-1", "status": "initiated"}
        ),
    )
    request = Request({"type": "http", "method": "POST", "path": "/v1/voice/calls", "headers": []})
    payload = PlaceCallRequest(
        to_number="+31612345678",
        message="hello",
        idempotency_key="agent-call-1234567890abcdef",
    )

    await routes.place_call_endpoint(
        payload,
        request,
        user={"tenant_id": "tenant", "user_id": "user"},
    )

    assert captured["idempotency_key"] == "agent-call-1234567890abcdef"


@pytest.mark.asyncio
async def test_conflicting_header_and_body_keys_fail_closed() -> None:
    """A04: two transports cannot ambiguously select different billable calls."""
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/voice/calls",
            "headers": [(b"idempotency-key", b"agent-call-header-1234")],
        }
    )
    payload = PlaceCallRequest(
        to_number="+31612345678",
        message="hello",
        idempotency_key="agent-call-body-123456",
    )

    with pytest.raises(HTTPException) as exc_info:
        await routes.place_call_endpoint(
            payload,
            request,
            user={"tenant_id": "tenant", "user_id": "user"},
        )
    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "conflicting_idempotency_key"


def _session() -> StreamSession:
    return StreamSession(
        call_id="call-1",
        tenant_id="tenant-1",
        user_id="user-1",
        language="en-US",
        voice_id="alloy",
        stream_sid="MZ-stream",
    )


@pytest.mark.asyncio
async def test_realtime_config_uses_explicit_low_latency_server_vad() -> None:
    """Server VAD is explicit and ends a turn faster than the 500 ms default."""
    engine = OpenAIRealtimeEngine(session=_session(), websocket=MagicMock())
    sent: list[dict] = []

    class _OpenAIWebSocket:
        async def send(self, payload: str) -> None:
            sent.append(json.loads(payload))

    await engine._send_session_config(_OpenAIWebSocket())

    vad = sent[0]["session"]["audio"]["input"]["turn_detection"]
    assert vad == {
        "type": "server_vad",
        "threshold": 0.5,
        "prefix_padding_ms": 300,
        "silence_duration_ms": SERVER_VAD_SILENCE_DURATION_MS,
        "create_response": True,
        "interrupt_response": True,
    }
    assert SERVER_VAD_SILENCE_DURATION_MS == 300


@pytest.mark.asyncio
async def test_realtime_records_speech_to_first_audio_latency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A09: every spoken turn emits measurable first-audio latency evidence."""
    twilio_ws = MagicMock()
    twilio_ws.send_text = AsyncMock()
    engine = OpenAIRealtimeEngine(session=_session(), websocket=twilio_ws)
    engine._session_configured_at = time.monotonic()
    events: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        engine, "_persist_event", lambda kind, payload: events.append((kind, payload))
    )

    class _OpenAIEvents:
        def __init__(self) -> None:
            self._events = iter(
                [
                    {"type": "input_audio_buffer.speech_stopped"},
                    {"type": "response.output_audio.delta", "delta": "aGVsbG8="},
                    {"type": "response.output_audio_transcript.delta", "delta": "hello"},
                    {"type": "response.done"},
                ]
            )

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return json.dumps(next(self._events))
            except StopIteration as exc:
                raise StopAsyncIteration from exc

    await engine._forward_openai_events(_OpenAIEvents())

    latency_events = [payload for kind, payload in events if kind == "realtime_turn_latency"]
    first_audio_events = [
        payload for kind, payload in events if kind == "realtime_first_audio_latency"
    ]
    assert len(first_audio_events) == 1
    assert first_audio_events[0]["session_to_first_audio_ms"] >= 0
    assert len(latency_events) == 1
    assert latency_events[0]["speech_to_first_audio_ms"] >= 0
    assert engine.turns[0]["response"] == "hello"
    assert engine.turns[0]["duration_ms"] >= 0
