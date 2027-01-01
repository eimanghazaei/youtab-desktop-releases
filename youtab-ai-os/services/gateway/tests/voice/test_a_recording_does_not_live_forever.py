"""Audio goes at thirty days, words at ninety, and the receipt stays.

Nothing deleted either one before this. There was no sweep, no expiry column
and no scheduled job anywhere in the gateway — a third party's voice and a
transcript of their words were kept for as long as the database lived.

The test that matters most here is
``test_a_realtime_conversation_is_erased_from_where_it_actually_lives``. Read
the schema and you would erase ``voice_calls.transcription``; on a realtime
call that column is empty and the entire conversation is in
``voice_call_events`` payloads. A sweep that cleared the obvious column would
have deleted nothing at all for the calls that had the most to say, while the
product claimed a ninety-day policy.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from app.db.voice_models import (
    CompanyPhoneNumber,
    PhoneVerificationAttempt,
    VerifiedPhoneNumber,
    VoiceCall,
    VoiceCallEvent,
)
from app.voice import retention, storage
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

NOW = datetime(2026, 8, 14, 12, 0, tzinfo=timezone.utc)
ORG = "org_user-owner"
OWNER = "user-owner"


@pytest.fixture()
def db():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    for model in (
        VoiceCall,
        VoiceCallEvent,
        VerifiedPhoneNumber,
        CompanyPhoneNumber,
        PhoneVerificationAttempt,
    ):
        model.__table__.create(engine)
    session = sessionmaker(bind=engine)()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture(autouse=True)
def deletions(monkeypatch):
    """Object storage that succeeds, and remembers what it was asked to drop."""
    dropped: list[str] = []
    monkeypatch.setattr(storage, "delete_recording", lambda url: (dropped.append(url), True)[1])
    return dropped


def make_call(
    db,
    *,
    days_old: float,
    recording_url: str | None = "s3://youtab-recordings/org_user-owner/c/r.wav",
    transcription: str | None = "the callee said the appointment is fine",
    report: dict | None = None,
    consent: str = "granted",
) -> VoiceCall:
    ended = NOW - timedelta(days=days_old)
    call = VoiceCall(
        id=f"call-{uuid.uuid4().hex[:8]}",
        tenant_id=ORG,
        user_id=OWNER,
        provider="twilio",
        direction="outbound",
        from_number="+3110",
        to_number="+3120",
        status="completed",
        duration_seconds=87,
        cost_micros_usd=41_000,
        started_at=ended - timedelta(minutes=2),
        ended_at=ended,
        recording_consent=consent,
        recording_url=recording_url,
        recording_external_url="https://api.twilio.com/rec.wav" if recording_url else None,
        transcription=transcription,
        report_payload=report if report is not None else {"summary": "87s call", "turns": []},
    )
    db.add(call)
    db.commit()
    return call


def erasure_events(db, call_id: str) -> list[VoiceCallEvent]:
    return (
        db.query(VoiceCallEvent)
        .filter(VoiceCallEvent.call_id == call_id, VoiceCallEvent.kind == "retention_erasure")
        .all()
    )


# ---------------------------------------------------------------------------
# The finding this module exists for
# ---------------------------------------------------------------------------


def test_a_realtime_conversation_is_erased_from_where_it_actually_lives(db):
    """`voice_calls.transcription` is empty on exactly the richest calls.

    Twilio's transcription callback only fires on the `<Record>` path. A
    realtime call leaves that column NULL and puts the conversation in event
    payloads, which is where `reports.build_report` reads it from. Erasing the
    column alone would delete nothing and still look like a working policy.
    """
    call = make_call(db, days_old=100, transcription=None, report={"summary": "s", "turns": []})
    db.add_all(
        [
            VoiceCallEvent(
                call_id=call.id,
                tenant_id=ORG,
                kind="transcript_turn",
                payload={"index": 0, "transcript": "yes, Tuesday works", "response": "booked"},
            ),
            VoiceCallEvent(
                call_id=call.id,
                tenant_id=ORG,
                kind="realtime_session_closed",
                payload={"turns": [{"transcript": "yes, Tuesday works", "response": "booked"}]},
            ),
        ]
    )
    db.commit()

    assert retention.has_transcript(db, call), "precondition: the words are findable"

    retention.sweep(db, now=NOW)
    db.expire_all()

    remaining = " ".join(
        str(e.payload)
        for e in db.query(VoiceCallEvent).filter(VoiceCallEvent.call_id == call.id).all()
    )
    assert "Tuesday" not in remaining, "the callee's words survived in the event payloads"
    assert "booked" not in remaining, "the agent's line quoted the callee and survived"
    assert not retention.has_transcript(db, db.get(VoiceCall, call.id))


def test_the_event_rows_themselves_survive_the_redaction(db):
    """They are the audit log. The kind and the time are not personal data."""
    call = make_call(db, days_old=100, transcription=None)
    db.add(
        VoiceCallEvent(
            call_id=call.id,
            tenant_id=ORG,
            kind="transcript_turn",
            payload={"index": 3, "transcript": "hello", "response": "hi"},
        )
    )
    db.commit()

    retention.sweep(db, now=NOW)
    db.expire_all()

    turn = (
        db.query(VoiceCallEvent)
        .filter(VoiceCallEvent.call_id == call.id, VoiceCallEvent.kind == "transcript_turn")
        .one()
    )
    assert turn.occurred_at is not None
    assert turn.payload["index"] == 3, "the sequence position is bookkeeping, not speech"
    assert turn.payload["transcript"] == ""
    assert turn.payload["redacted"] is True


def test_the_copy_inside_the_report_goes_too(db):
    """`build_report` embeds the timeline, so the words are stored twice."""
    call = make_call(
        db,
        days_old=100,
        transcription="the callee said yes",
        report={
            "summary": "87s call",
            "turns": [{"callee": "yes", "agent": "booked"}],
            "transcription": "the callee said yes",
            "events": [
                {
                    "kind": "transcript_turn",
                    "payload": {"transcript": "yes", "response": "booked"},
                }
            ],
        },
    )

    retention.sweep(db, now=NOW)
    db.expire_all()

    payload = db.get(VoiceCall, call.id).report_payload
    assert payload["transcription"] is None
    assert payload["turns"] == []
    assert payload["events"][0]["payload"]["transcript"] == ""
    assert payload["summary"] == "87s call", "the summary is not a transcript"


# ---------------------------------------------------------------------------
# The two clocks
# ---------------------------------------------------------------------------


def test_audio_goes_at_thirty_days(db):
    call = make_call(db, days_old=31)

    retention.sweep(db, now=NOW)
    db.expire_all()

    row = db.get(VoiceCall, call.id)
    assert row.recording_url is None
    assert row.recording_external_url is None, "the provider-hosted pointer stayed"


def test_audio_survives_its_twenty_ninth_day(db):
    """The negative half. Without it, 'erase everything' would also pass."""
    call = make_call(db, days_old=29)

    retention.sweep(db, now=NOW)
    db.expire_all()

    assert db.get(VoiceCall, call.id).recording_url is not None


def test_the_transcript_outlives_the_audio(db):
    """Two policies, not one. At day 31 the words are still the customer's."""
    call = make_call(db, days_old=31)

    retention.sweep(db, now=NOW)
    db.expire_all()

    row = db.get(VoiceCall, call.id)
    assert row.recording_url is None
    assert row.transcription == "the callee said the appointment is fine"


def test_words_go_at_ninety_days(db):
    call = make_call(db, days_old=91)

    retention.sweep(db, now=NOW)
    db.expire_all()

    assert db.get(VoiceCall, call.id).transcription is None


def test_words_survive_their_eighty_ninth_day(db):
    call = make_call(db, days_old=89)

    retention.sweep(db, now=NOW)
    db.expire_all()

    assert db.get(VoiceCall, call.id).transcription is not None


def test_a_call_that_never_ended_still_ages_out(db):
    """`ended_at` is NULL on a call that died without a final webhook.

    Clocking only from `ended_at` would keep those forever — and a call that
    failed halfway is exactly the one nobody tidies up by hand.
    """
    call = make_call(db, days_old=100)
    call.ended_at = None
    db.commit()

    assert retention.call_age_reference(call) is not None
    retention.sweep(db, now=NOW)
    db.expire_all()

    assert db.get(VoiceCall, call.id).recording_url is None


# ---------------------------------------------------------------------------
# What must not happen
# ---------------------------------------------------------------------------


def test_a_recording_that_could_not_be_deleted_keeps_its_address(db, monkeypatch):
    """Clearing the pointer after a failed delete is worse than not deleting.

    The object stays in the bucket and the only record of where it lives goes
    with the pointer, so no later sweep can find it. That is a leak wearing a
    deletion's clothes, and the row would report the audio as gone.
    """
    monkeypatch.setattr(storage, "delete_recording", lambda url: False)
    call = make_call(db, days_old=31)

    counts = retention.sweep(db, now=NOW)
    db.expire_all()

    row = db.get(VoiceCall, call.id)
    assert row.recording_url is not None, "the address of a surviving object was thrown away"
    assert counts["audio_failed"] == 1
    assert counts["audio_erased"] == 0
    assert erasure_events(db, call.id) == [], "an erasure was recorded that did not happen"


def test_the_receipt_survives_the_erasure(db):
    """What the customer paid for, and our evidence that consent was given."""
    call = make_call(db, days_old=100)

    retention.sweep(db, now=NOW)
    db.expire_all()

    row = db.get(VoiceCall, call.id)
    assert row.duration_seconds == 87
    assert row.cost_micros_usd == 41_000
    assert row.to_number == "+3120"
    assert row.recording_consent == "granted", "the proof that we were allowed to record"
    assert row.report_payload["summary"] == "87s call"


def test_running_it_twice_changes_nothing_the_second_time(db):
    call = make_call(db, days_old=100)

    first = retention.sweep(db, now=NOW)
    second = retention.sweep(db, now=NOW)
    db.expire_all()

    assert first["audio_erased"] == 1 and first["transcripts_erased"] == 1
    assert second["audio_erased"] == 0 and second["transcripts_erased"] == 0
    assert len(erasure_events(db, call.id)) == 2, "the second run logged erasures again"


def test_a_call_that_was_never_recorded_is_left_alone(db):
    """Consent denied. There is nothing to erase and nothing to announce."""
    call = make_call(db, days_old=100, recording_url=None, transcription=None, consent="denied")

    counts = retention.sweep(db, now=NOW)

    assert counts["audio_erased"] == 0
    assert counts["transcripts_erased"] == 0
    assert erasure_events(db, call.id) == []


def test_erasing_nothing_is_not_an_erasure(db):
    """Called directly, not through the sweep.

    The sweep asks `has_audio` before calling, so its own guard hides this
    one: a control that removed the check inside `erase_audio` changed no
    test result at all. The function is public and the endpoint is a second
    caller, so its contract is pinned here rather than only its use.
    """
    call = make_call(db, days_old=100, recording_url=None)

    assert retention.erase_audio(db, call) is False
    db.commit()

    assert erasure_events(db, call.id) == [], "an erasure was announced for nothing"


# ---------------------------------------------------------------------------
# The record that it happened
# ---------------------------------------------------------------------------


def test_each_erasure_leaves_proof(db):
    call = make_call(db, days_old=100)

    retention.sweep(db, now=NOW)

    events = {e.payload["erased"]: e.payload for e in erasure_events(db, call.id)}
    assert set(events) == {"audio", "transcript"}
    assert events["audio"]["reason"] == "retention_expiry"
    assert events["audio"]["policy_days"] == 30
    assert events["transcript"]["policy_days"] == 90
    assert events["audio"]["at"]


def test_a_dry_run_reports_what_a_real_run_would_do(db):
    """And a dry run that lies is worse than no dry run."""
    make_call(db, days_old=100)
    make_call(db, days_old=40)
    make_call(db, days_old=5)

    preview = retention.sweep(db, now=NOW, dry_run=True)
    db.expire_all()
    assert all(c.recording_url for c in db.query(VoiceCall).all()), "a dry run erased something"

    real = retention.sweep(db, now=NOW)

    assert preview["audio_erased"] == real["audio_erased"] == 2
    assert preview["transcripts_erased"] == real["transcripts_erased"] == 1


def test_the_sweep_does_not_read_the_whole_table(db):
    """It runs on a schedule forever against a table that only grows."""
    make_call(db, days_old=1)
    make_call(db, days_old=2)
    make_call(db, days_old=100)

    counts = retention.sweep(db, now=NOW, dry_run=True)

    assert counts["examined"] == 1, "rows too young to touch were loaded anyway"


# ---------------------------------------------------------------------------
# "Delete it now" — thirty days is the outside limit, not a sentence
# ---------------------------------------------------------------------------


@pytest.fixture()
def client(db):
    from app.auth.dependencies import get_current_user
    from app.voice import routes as voice_routes
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    def _as(user_id: str, tenant_id: str) -> TestClient:
        app = FastAPI()
        app.include_router(voice_routes.router)
        app.dependency_overrides[get_current_user] = lambda: {
            "user_id": user_id,
            "tenant_id": tenant_id,
            "role": "viewer",
        }
        app.dependency_overrides[voice_routes.db] = lambda: db
        return TestClient(app)

    return _as


def test_the_customer_can_delete_a_recording_today(db, client, deletions):
    """The callee asking for it back should not have to wait a month."""
    call = make_call(db, days_old=1)

    response = client(OWNER, ORG).delete(f"/v1/voice/calls/{call.id}/recording")
    db.expire_all()

    assert response.status_code == 200
    assert response.json()["erased"] is True
    assert db.get(VoiceCall, call.id).recording_url is None
    assert deletions, "the object was never removed from storage"


def test_deleting_it_now_says_why_in_the_record(db, client):
    call = make_call(db, days_old=1)

    client(OWNER, ORG).delete(f"/v1/voice/calls/{call.id}/recording")

    event = erasure_events(db, call.id)[0]
    assert event.payload["reason"] == "user_request", "recorded as an expiry that had not expired"


def test_a_stranger_cannot_delete_your_recording(db, client, deletions):
    """The same 404 as playback: no listening, and no learning it is real."""
    call = make_call(db, days_old=1)

    response = client("user-stranger", "org_user-stranger").delete(
        f"/v1/voice/calls/{call.id}/recording"
    )
    db.expire_all()

    assert response.status_code == 404
    assert db.get(VoiceCall, call.id).recording_url is not None
    assert deletions == [], "storage was touched for a call the caller cannot see"


def test_deleting_one_that_is_already_gone_is_not_an_error(db, client):
    """The caller asked for a state that already holds."""
    call = make_call(db, days_old=1, recording_url=None)

    response = client(OWNER, ORG).delete(f"/v1/voice/calls/{call.id}/recording")

    assert response.status_code == 200
    assert response.json()["erased"] is False


def test_a_delete_that_did_not_delete_says_so(db, client, monkeypatch):
    """Answering 200 here is the worst outcome available.

    The customer tells the person who asked that their recording is gone,
    and it is sitting in the bucket.
    """
    monkeypatch.setattr(storage, "delete_recording", lambda url: False)
    call = make_call(db, days_old=1)

    response = client(OWNER, ORG).delete(f"/v1/voice/calls/{call.id}/recording")
    db.expire_all()

    assert response.status_code == 503
    assert db.get(VoiceCall, call.id).recording_url is not None
