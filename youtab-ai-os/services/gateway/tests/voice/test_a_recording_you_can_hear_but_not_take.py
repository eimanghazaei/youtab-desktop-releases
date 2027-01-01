"""A recording plays for the person who owns the call, and for nobody else.

There was no playback at all before this. `store_recording` returns an
`s3://bucket/key` reference and the panel was handed that string, which a
browser cannot open — so the recording the customer consented to, paid for and
owns has never once been audible to them.

The obvious fix is a presigned bucket URL, and it is the wrong one: such a URL
is a bearer token for the audio that works with no session, outlives the page
that minted it, and can be pasted to anyone. These pin the properties that
made the endpoint worth writing instead of the shortcut.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import pytest
from app.auth.dependencies import get_current_user
from app.db.voice_models import (
    CompanyPhoneNumber,
    PhoneVerificationAttempt,
    VerifiedPhoneNumber,
    VoiceCall,
    VoiceCallEvent,
)
from app.voice import routes as voice_routes
from app.voice import storage
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

OWNER = "user-owner"
STRANGER = "user-stranger"
ORG_OWNER = "org_user-owner"
ORG_STRANGER = "org_user-stranger"
AUDIO = b"RIFF....WAVEfake audio bytes"


class _FakeStream:
    """Stands in for MinIO's response, including the release it insists on."""

    def __init__(self, payload: bytes):
        self.payload = payload
        self.closed = False
        self.released = False

    def stream(self, chunk):
        for i in range(0, len(self.payload), chunk):
            yield self.payload[i : i + chunk]

    def close(self):
        self.closed = True

    def release_conn(self):
        self.released = True


@pytest.fixture()
def Session():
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
    return sessionmaker(bind=engine)


@pytest.fixture()
def call(Session):
    def _make(*, consent="granted", recording_url="s3://youtab-recordings/_public/c1/r1.wav"):
        db = Session()
        try:
            call_id = f"call-{uuid.uuid4().hex[:8]}"
            db.add(
                VoiceCall(
                    id=call_id,
                    tenant_id=ORG_OWNER,
                    user_id=OWNER,
                    provider="twilio",
                    direction="outbound",
                    from_number="+3110",
                    to_number="+3120",
                    status="completed",
                    duration_seconds=42,
                    ended_at=datetime.now(timezone.utc),
                    recording_consent=consent,
                    recording_url=recording_url,
                )
            )
            db.commit()
            return call_id
        finally:
            db.close()

    return _make


@pytest.fixture()
def client(Session, monkeypatch):
    def _as(user_id: str, tenant_id: str) -> TestClient:
        app = FastAPI()
        app.include_router(voice_routes.router)
        app.dependency_overrides[get_current_user] = lambda: {
            "user_id": user_id,
            "tenant_id": tenant_id,
            "role": "viewer",
        }
        app.dependency_overrides[voice_routes.db] = lambda: Session()
        return TestClient(app)

    return _as


@pytest.fixture()
def stored(monkeypatch):
    """The bytes MinIO would hand back, and a record of what was asked for."""
    opened: list[str] = []
    streams: list[_FakeStream] = []

    def _open(url: str):
        opened.append(url)
        if not url:
            return None
        stream = _FakeStream(AUDIO)
        streams.append(stream)
        return stream

    monkeypatch.setattr(storage, "open_recording", _open)
    return opened, streams


def test_the_owner_can_hear_their_own_recording(client, call, stored):
    response = client(OWNER, ORG_OWNER).get(f"/v1/voice/calls/{call()}/recording")

    assert response.status_code == 200
    assert response.content == AUDIO
    assert response.headers["content-type"].startswith("audio/")


def test_the_audio_is_played_not_offered_as_a_download(client, call, stored):
    """`attachment` is a save-file dialogue for a third party's voice."""
    response = client(OWNER, ORG_OWNER).get(f"/v1/voice/calls/{call()}/recording")

    disposition = response.headers.get("content-disposition", "")
    assert disposition.startswith("inline"), disposition
    assert "attachment" not in disposition


def test_nothing_in_the_response_points_at_the_bucket(client, call, stored):
    """The shortcut this endpoint exists to avoid.

    A presigned URL is a bearer token for the audio: no session needed, valid
    after the page is gone, and pasteable to anyone.
    """
    response = client(OWNER, ORG_OWNER).get(f"/v1/voice/calls/{call()}/recording")

    blob = str(response.headers) + response.text[:200]
    for leak in ("s3://", "youtab-recordings", "X-Amz-Signature", "minio"):
        assert leak not in blob, f"the response exposed {leak}"


def test_someone_elses_recording_is_not_found(client, call, stored):
    """A stranger must not be able to listen, or to learn the call is real."""
    response = client(STRANGER, ORG_STRANGER).get(f"/v1/voice/calls/{call()}/recording")

    assert response.status_code == 404
    assert stored[0] == [], "storage was touched for a call the caller cannot see"


def test_an_unknown_call_answers_exactly_like_someone_elses(client, call, stored):
    """Same status and same body, so the endpoint cannot enumerate call ids."""
    theirs = client(STRANGER, ORG_STRANGER).get(f"/v1/voice/calls/{call()}/recording")
    missing = client(OWNER, ORG_OWNER).get("/v1/voice/calls/call-does-not-exist/recording")

    assert theirs.status_code == missing.status_code == 404
    assert theirs.json() == missing.json()


@pytest.mark.parametrize("consent", ["denied", "ambiguous", "not_asked"])
def test_without_granted_consent_there_is_no_audio_to_serve(client, call, stored, consent):
    """The answer the person on the other end gave.

    `ambiguous` is not a maybe — the consent parser treats it as refusal — and
    `not_asked` means nobody has the standing to say yes.
    """
    call_id = call(consent=consent)

    response = client(OWNER, ORG_OWNER).get(f"/v1/voice/calls/{call_id}/recording")

    assert response.status_code == 404
    assert stored[0] == [], "audio was fetched for a call with no consent to record"


def test_a_call_with_no_stored_audio_is_not_a_server_error(client, call, stored):
    response = client(OWNER, ORG_OWNER).get(f"/v1/voice/calls/{call(recording_url=None)}/recording")

    assert response.status_code == 404


def test_the_pooled_connection_is_released(client, call, stored):
    """MinIO's response holds a connection until it is closed and released.

    Leaking them exhausts the pool, and the symptom is every later playback
    hanging rather than anything pointing here.
    """
    client(OWNER, ORG_OWNER).get(f"/v1/voice/calls/{call()}/recording")

    streams = stored[1]
    assert len(streams) == 1
    assert streams[0].closed, "the stream was never closed"
    assert streams[0].released, "the pooled connection was never released"


def test_the_audio_is_read_from_where_it_was_written(client, call, stored):
    """Not rebuilt from the call's current tenant.

    The object key embeds the tenant the recording was stored under, and
    migration 0058 moved every account out of `_public`. A key rebuilt from
    the row would miss every recording made before that move — which is all of
    them.
    """
    stored_url = "s3://youtab-recordings/_public/older-call/r9.wav"

    client(OWNER, ORG_OWNER).get(f"/v1/voice/calls/{call(recording_url=stored_url)}/recording")

    assert stored[0] == [
        stored_url
    ], f"the endpoint asked storage for {stored[0]!r} rather than the stored URL"


def test_the_recording_is_never_cached_by_anything_in_the_middle(client, call, stored):
    response = client(OWNER, ORG_OWNER).get(f"/v1/voice/calls/{call()}/recording")

    cache = response.headers.get("cache-control", "")
    assert "no-store" in cache and "private" in cache, cache


# ---------------------------------------------------------------------------
# The URL parser, which decides where the bytes are read from.
# ---------------------------------------------------------------------------


def test_the_stored_url_is_split_into_bucket_and_key():
    assert storage.parse_recording_url("s3://bucket-name/tenant/call/rec.wav") == (
        "bucket-name",
        "tenant/call/rec.wav",
    )


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "https://example.com/rec.wav",
        "s3://",
        "s3://bucket-only",
        "not a url",
        "file:///etc/passwd",
    ],
)
def test_anything_that_is_not_a_stored_s3_url_is_refused(bad):
    """A row whose recording_url was never set, or was set to something else."""
    assert storage.parse_recording_url(bad) is None
