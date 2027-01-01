"""Inbound voicemail: dial the owner, then hand off to the agent on no-answer."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

from app.db.user_models import PLATFORM_TENANT_ID, User
from app.db.voice_models import VoiceCall
from app.voice import inbound
from app.voice.twiml import dial_then_agent_twiml

_ENV_NAMES = (
    "VOICEMAIL_OWNER_NUMBER",
    "VOICEMAIL_OWNER_EMAIL",
    "VOICEMAIL_RING_TIMEOUT",
    "VOICEMAIL_GREETING",
    "VOICEMAIL_RECORDING_DISCLOSURE",
    "VOICEMAIL_BUSY_REPLY",
)


class _FakeQuery:
    def __init__(self, result):
        self._result = result

    def filter(self, *args, **kwargs):
        return self

    def with_for_update(self, *args, **kwargs):
        return self

    def order_by(self, *args, **kwargs):
        return self

    def first(self):
        return self._result


class _FakeSession:
    """Minimal stand-in for the SQLAlchemy session: query(User) returns the
    owner, query(VoiceCallEvent) returns a notification marker whose state and
    age are configurable so idempotency/retry logic can be exercised."""

    def __init__(self, owner=None, notify_state=None, notify_age_seconds=0, rows=None):
        self._owner = owner
        self._notify_state = notify_state
        self._notify_age_seconds = notify_age_seconds
        self._rows = rows or {}
        self.added = []

    def add(self, obj):
        self.added.append(obj)

    def commit(self):
        pass

    def rollback(self):
        pass

    def close(self):
        pass

    def get(self, model, pk):
        return self._rows.get(pk)

    def refresh(self, obj):
        pass

    def query(self, model):
        if model is User:
            return _FakeQuery(self._owner)
        if model is VoiceCall:
            return _FakeQuery(None)
        if self._notify_state is None:
            return _FakeQuery(None)
        marker = MagicMock()
        marker.payload = {"state": self._notify_state}
        marker.occurred_at = datetime.now(timezone.utc) - timedelta(
            seconds=self._notify_age_seconds
        )
        return _FakeQuery(marker)


def _owner(email: str | None = "eiman.ghazaei@gmail.com"):
    owner = MagicMock()
    owner.id = "super-admin-id"
    owner.email = email
    return owner


@pytest.fixture(autouse=True)
def _clear_voicemail_env(monkeypatch):
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def _configure(monkeypatch):
    monkeypatch.setenv("VOICEMAIL_OWNER_NUMBER", "+31631349090")
    monkeypatch.setenv("VOICEMAIL_OWNER_EMAIL", "eiman.ghazaei@gmail.com")


def test_dial_then_agent_twiml_dials_owner():
    twiml = dial_then_agent_twiml(
        owner_number="+31631349090",
        timeout=10,
        no_answer_action_url=(
            "https://api.youtab.io/v1/voice/webhooks/twilio/incoming/no-answer?call_id=c1"
        ),
    )
    assert '<Dial timeout="10"' in twiml
    assert "+31631349090" in twiml
    assert "incoming/no-answer?call_id=c1" in twiml


def test_create_inbound_call_refuses_without_owner_number():
    db = _FakeSession(owner=_owner())
    assert inbound.create_inbound_call(db, {"From": "+1555"}) is None


def test_create_inbound_call_refuses_without_super_admin(monkeypatch):
    _configure(monkeypatch)
    db = _FakeSession(owner=None)
    assert inbound.create_inbound_call(db, {"From": "+1555"}) is None


def test_create_inbound_call_builds_inbound_row(monkeypatch):
    _configure(monkeypatch)
    db = _FakeSession(owner=_owner())
    row = inbound.create_inbound_call(
        db, {"From": "+15551234567", "To": "+3197010224249", "CallSid": "CA123"}
    )
    assert row is not None
    assert row.direction == "inbound"
    assert row.from_number == "+15551234567"
    assert row.to_number == "+3197010224249"
    assert row.external_call_sid == "CA123"
    assert row.tenant_id == PLATFORM_TENANT_ID
    assert row.user_id == "super-admin-id"
    assert row.recording_consent == "consent_bypassed"
    assert "recording this call" in row.message
    assert "Eiman is busy now, I help you." in row.call_instructions
    assert row.provenance["inbound"] is True
    assert row.provenance["agent_name"] == "planner"


def test_incoming_twiml_dials_owner(monkeypatch):
    _configure(monkeypatch)
    db = _FakeSession(owner=_owner())
    twiml, row = inbound.incoming_twiml(db, {"From": "+1555", "To": "+3197"})
    assert row is not None
    assert '<Dial timeout="10"' in twiml
    assert "+31631349090" in twiml


def test_no_answer_routes_to_agent(monkeypatch):
    _configure(monkeypatch)
    row = MagicMock()
    row.id = "call-1"
    row.tenant_id = "org-123"
    row.answered_at = None
    row.status = "ringing"
    row.provenance = {}
    db = _FakeSession(owner=_owner(), rows={"call-1": row})
    twiml = inbound.no_answer_twiml(db, "call-1", "no-answer")
    assert "<Connect" in twiml
    assert "<Stream" in twiml
    # The agent leg must report its completion via the <Connect action> so the
    # stream-ending handler can finalise + email the transcript.
    assert 'action="' in twiml
    assert "/v1/voice/webhooks/twilio/incoming/agent-ended?call_id=call-1" in twiml
    assert row.provenance.get("agent_handled") is True
    assert row.status == "in-progress"


def test_no_answer_hangs_up_when_owner_answered(monkeypatch):
    _configure(monkeypatch)
    row = MagicMock()
    row.id = "call-1"
    row.tenant_id = "org-123"
    row.provenance = {}
    db = _FakeSession(owner=_owner(), rows={"call-1": row})
    twiml = inbound.no_answer_twiml(db, "call-1", "completed")
    assert "<Hangup" in twiml
    assert row.provenance.get("agent_handled") is None


def test_no_answer_unknown_call_hangs_up(monkeypatch):
    _configure(monkeypatch)
    db = _FakeSession(owner=_owner())
    twiml = inbound.no_answer_twiml(db, "missing", "no-answer")
    assert "<Hangup" in twiml


def test_notify_voicemail_skips_when_already_sent(monkeypatch):
    _configure(monkeypatch)
    db = _FakeSession(owner=_owner(), notify_state="sent")
    report = {"call_id": "c1", "tenant_id": "org-123", "from_number": "+1555"}
    assert inbound.notify_voicemail(db, report) is False


def test_notify_voicemail_retries_after_failed(monkeypatch):
    _configure(monkeypatch)
    db = _FakeSession(owner=_owner(), notify_state="failed")
    monkeypatch.setattr("app.email.service.send_voicemail_email", lambda **kw: {"sent": True})
    report = {
        "call_id": "c1",
        "tenant_id": PLATFORM_TENANT_ID,
        "from_number": "+1555",
        "to_number": "+3197",
        "started_at": "2026-08-14T00:00:00+00:00",
        "disposition": "completed",
        "duration_seconds": 42,
        "turns": [{"callee": "hi", "agent": "hello"}],
    }
    assert inbound.notify_voicemail(db, report) is True


def test_notify_voicemail_skips_fresh_sending(monkeypatch):
    _configure(monkeypatch)
    db = _FakeSession(owner=_owner(), notify_state="sending", notify_age_seconds=0)
    report = {"call_id": "c1", "tenant_id": "org-123", "from_number": "+1555"}
    assert inbound.notify_voicemail(db, report) is False


def test_notify_voicemail_retries_stale_sending(monkeypatch):
    _configure(monkeypatch)
    db = _FakeSession(owner=_owner(), notify_state="sending", notify_age_seconds=400)
    monkeypatch.setattr("app.email.service.send_voicemail_email", lambda **kw: {"sent": True})
    report = {
        "call_id": "c1",
        "tenant_id": PLATFORM_TENANT_ID,
        "from_number": "+1555",
        "to_number": "+3197",
        "started_at": "2026-08-14T00:00:00+00:00",
        "disposition": "completed",
        "duration_seconds": 42,
        "turns": [{"callee": "hi", "agent": "hello"}],
    }
    assert inbound.notify_voicemail(db, report) is True


def test_notify_voicemail_sends_email(monkeypatch):
    _configure(monkeypatch)
    db = _FakeSession(owner=_owner())
    monkeypatch.setattr("app.email.service.send_voicemail_email", lambda **kw: {"sent": True})
    report = {
        "call_id": "c1",
        "tenant_id": PLATFORM_TENANT_ID,
        "from_number": "+1555",
        "to_number": "+3197",
        "started_at": "2026-08-14T00:00:00+00:00",
        "disposition": "completed",
        "duration_seconds": 42,
        "turns": [{"callee": "hi", "agent": "hello"}],
    }
    assert inbound.notify_voicemail(db, report) is True
    assert any(getattr(obj, "kind", None) == "voicemail_notified" for obj in db.added)


def test_notify_voicemail_skips_without_owner_email(monkeypatch):
    monkeypatch.setenv("VOICEMAIL_OWNER_NUMBER", "+31631349090")
    db = _FakeSession(owner=_owner(email=None))
    report = {"call_id": "c1", "tenant_id": PLATFORM_TENANT_ID, "from_number": "+1555"}
    assert inbound.notify_voicemail(db, report) is False


def test_agent_ended_endpoint_finalises_and_returns_hangup(monkeypatch):
    import asyncio

    from app.voice import webhooks as wh

    _configure(monkeypatch)
    row = MagicMock()
    row.id = "call-1"
    row.tenant_id = PLATFORM_TENANT_ID
    row.status = "in-progress"
    row.ended_at = None
    row.answered_at = datetime(2026, 8, 14, 10, 0, 0, tzinfo=timezone.utc)
    row.duration_seconds = None  # real inbound lifecycle: unset until derived
    row.provenance = {"agent_handled": True}
    row.direction = "inbound"

    db = _FakeSession(owner=_owner(), rows={"call-1": row})
    monkeypatch.setattr(wh, "SessionLocal", lambda: db)

    async def _verify_ok(request):
        return (
            True,
            {},
            "https://x/v1/voice/webhooks/twilio/incoming/agent-ended?call_id=call-1",
        )

    monkeypatch.setattr(wh, "_verify_request", _verify_ok)

    async def _noop_wait(db, call_id):
        return True  # stream already closed

    monkeypatch.setattr(wh, "_wait_for_stream_close", _noop_wait)

    schedule_mock = MagicMock()
    monkeypatch.setattr(wh, "schedule_voicemail_finalize", schedule_mock)

    req = MagicMock()
    req.query_params.get.return_value = "call-1"

    resp = asyncio.run(wh.incoming_agent_ended_callback(req))
    body = resp.body.decode("utf-8") if isinstance(resp.body, bytes) else str(resp.body)
    assert "<Hangup" in body
    schedule_mock.assert_called_once_with("call-1", notify=True)


def test_wait_for_stream_close_returns_when_closing_event_present():
    import asyncio

    from app.voice import webhooks as wh

    # query(VoiceCallEvent) returns a marker, so the poll sees a closing event
    # and returns without sleeping.
    db = _FakeSession(notify_state="sent")
    assert asyncio.run(wh._wait_for_stream_close(db, "c1")) is True


def test_wait_for_stream_close_returns_false_on_timeout(monkeypatch):
    import asyncio

    from app.voice import webhooks as wh

    monkeypatch.setattr(wh, "_STREAM_CLOSE_POLL_INTERVAL", 0.001)
    monkeypatch.setattr(wh, "_STREAM_CLOSE_POLL_SECONDS", 0.005)
    db = _FakeSession()  # no closing event
    assert asyncio.run(wh._wait_for_stream_close(db, "c1")) is False


def test_finalize_schedules_without_notify_when_stream_not_closed(monkeypatch):
    import asyncio

    from app.voice import webhooks as wh

    row = MagicMock()
    row.id = "call-1"
    row.tenant_id = PLATFORM_TENANT_ID
    row.direction = "inbound"
    row.provenance = {"agent_handled": True}

    db = _FakeSession(owner=_owner(), rows={"call-1": row})

    async def _not_closed(db, call_id):
        return False

    monkeypatch.setattr(wh, "_wait_for_stream_close", _not_closed)
    schedule_mock = MagicMock()
    monkeypatch.setattr(wh, "schedule_voicemail_finalize", schedule_mock)

    asyncio.run(wh._finalize_inbound_voicemail(db, row))
    schedule_mock.assert_called_once_with("call-1", notify=False)


def test_finalize_voicemail_marks_terminal_and_notifies(monkeypatch):
    _configure(monkeypatch)
    row = MagicMock()
    row.id = "call-1"
    row.tenant_id = PLATFORM_TENANT_ID
    row.direction = "inbound"
    row.status = "in-progress"
    row.ended_at = None
    row.answered_at = datetime(2026, 8, 14, 10, 0, 0, tzinfo=timezone.utc)
    row.duration_seconds = None
    row.provenance = {"agent_handled": True}

    db = _FakeSession(owner=_owner(), rows={"call-1": row})
    monkeypatch.setattr(inbound, "SessionLocal", lambda: db)

    report_mock = MagicMock(return_value={"turns": []})
    sync_mock = MagicMock()
    notify_mock = MagicMock(return_value=True)
    monkeypatch.setattr("app.voice.reports.generate_and_persist_report", report_mock)
    monkeypatch.setattr("app.voice.service.sync_agent_call_task_from_call", sync_mock)
    monkeypatch.setattr("app.voice.inbound.notify_voicemail", notify_mock)

    inbound.finalize_voicemail("call-1", notify=True)

    assert row.status == "completed"
    assert row.ended_at is not None
    assert row.duration_seconds is not None  # derived from answered_at -> ended_at
    report_mock.assert_called_once()
    sync_mock.assert_called_once()
    notify_mock.assert_called_once()


def test_notify_rendering_failure_marks_failed_and_returns_false(monkeypatch):
    _configure(monkeypatch)
    row = MagicMock()
    row.id = "call-1"
    row.tenant_id = PLATFORM_TENANT_ID
    db = _FakeSession(owner=_owner(), rows={"call-1": row})

    monkeypatch.setattr(
        "app.voice.pdf.build_voicemail_pdf",
        MagicMock(side_effect=RuntimeError("render boom")),
    )

    report = {
        "call_id": "call-1",
        "tenant_id": PLATFORM_TENANT_ID,
        "from_number": "+31999999999",
    }

    # A rendering defect must not raise, must return False, and must transition
    # the durable claim to "failed" (retryable) instead of leaving it "sending".
    assert inbound.notify_voicemail(db=db, report=report) is False
    markers = [e for e in db.added if getattr(e, "kind", None) == "voicemail_notified"]
    assert markers
    assert markers[-1].payload["state"] == "failed"
