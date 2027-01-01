"""The stream's own values must outlive the session; the ORM row must not.

Written against a REAL session on a real engine. That is not a stylistic
preference — it is the only way this defect is visible. Every existing test of
this handler hands it a mocked session and a plain stand-in row, and a plain
object has no session to be detached from, so the entire suite stayed green
while every production call died 250ms after connecting.

What each test below proves, stated exactly:

* the first two prove the *mechanism* — that with this project's real session
  configuration, an instance read after ``commit()`` + ``close()`` raises, and
  that ``getattr(..., default)`` does not soften it. They are the reproduction.
* the third proves the *fix* — that the value the realtime engine needs is
  captured while the session is open, so the same lifetime no longer raises.

What they do NOT prove: that the WebSocket handshake, the Twilio frames, or the
realtime engine work. Those need a live call, and a live call is the acceptance
test, not this file.
"""

from __future__ import annotations

import uuid

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from sqlalchemy.orm.exc import DetachedInstanceError

from app.db.voice_models import VoiceCall

BRIEF = "Ask whether Tuesday at 10:00 works. If they ask about price, say a colleague will email."


@pytest.fixture()
def sessions():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    VoiceCall.__table__.create(engine)
    # The same knobs `app.db.database` builds `SessionLocal` with. In
    # particular `expire_on_commit` is NOT set, so it is True — which is the
    # half of the defect that makes a *committed* instance unreadable even
    # before it is detached.
    return sessionmaker(bind=engine, autocommit=False, autoflush=False)


def _call(db) -> str:
    row = VoiceCall(
        id=str(uuid.uuid4()),
        tenant_id="_public",
        user_id="u-1",
        provider="twilio",
        direction="outbound",
        from_number="+31000000000",
        to_number="+31612345678",
        message="Hello, I am calling on behalf of Youtab.",
        call_instructions=BRIEF,
        recording_consent="consent_bypassed",
        status="in-progress",
    )
    db.add(row)
    db.commit()
    return row.id


def test_the_project_session_really_does_expire_on_commit(sessions) -> None:
    """The premise. If this ever stops holding, the tests below prove nothing."""
    assert sessions.kw.get("expire_on_commit", True) is True


def test_reading_the_row_after_the_session_closes_raises(sessions) -> None:
    """The production defect, reproduced.

    This is the exact lifetime `handle_twilio_stream` had: load, commit an
    event, close in a `finally`, then read one more column off the same
    instance. The read is where every Agent Call died.
    """
    db = sessions()
    call_id = _call(db)
    db.close()

    db = sessions()
    try:
        row = db.get(VoiceCall, call_id)
        assert row is not None
        db.commit()  # the stream_opened event commit
    finally:
        db.close()

    with pytest.raises(DetachedInstanceError):
        _ = row.call_instructions


def test_getattr_with_a_default_does_not_soften_it(sessions) -> None:
    """Why the code read like it was already defensive, and was not.

    `getattr(row, "call_instructions", None)` looks like it tolerates a missing
    value. Its default only catches `AttributeError`; `call_instructions` is a
    real mapped column, so the attribute exists, the refresh is attempted, and
    the error that comes back is not the one the default is for.
    """
    db = sessions()
    call_id = _call(db)
    db.close()

    db = sessions()
    try:
        row = db.get(VoiceCall, call_id)
        db.commit()
    finally:
        db.close()

    with pytest.raises(DetachedInstanceError):
        getattr(row, "call_instructions", None)


def test_a_value_read_inside_the_session_survives_it(sessions) -> None:
    """The fix, in one line: read it while the session is open.

    The brief is a string by the time the session closes, so the hour-long half
    of the call holds no ORM state at all — which is what makes closing the
    session before the stream starts the right design rather than a bug.
    """
    db = sessions()
    call_id = _call(db)
    db.close()

    db = sessions()
    try:
        row = db.get(VoiceCall, call_id)
        call_instructions = row.call_instructions
        message = row.message
        db.commit()
    finally:
        db.close()

    assert call_instructions == BRIEF
    assert message.startswith("Hello")


def test_the_handler_captures_the_brief_before_it_closes(sessions) -> None:
    """The guard against the fix being undone by a plausible-looking edit.

    Asserted on the source, because the alternative is a live call. The order
    is the whole property: the read must appear before the `finally`, and the
    engine construction must use the captured name rather than the row.
    """
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[2] / "app" / "voice" / "streaming" / "bridge.py"
    ).read_text(encoding="utf-8")

    capture = source.index("call_instructions = row.call_instructions")
    closes = source.index("        db.close()")
    use = source.index("_resolve_instructions(agent_spec, call_instructions)")

    assert capture < closes, "the brief is read after the session is closed again"
    assert closes < use, "the test is anchored on the wrong close"
    # Deliberately no "the old expression must not appear" assertion here. The
    # first version had one and it failed on the fix's own explanatory comment,
    # which quotes the defective line — a text scan cannot tell code from prose.
    # `tests/db/test_no_orm_object_outlives_its_session.py` makes that assertion
    # properly, over the parsed tree, for every module in the app rather than
    # this one.
