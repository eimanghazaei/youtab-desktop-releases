"""Sign in once, and stay signed in.

The Owner's requirement, in their words: one login, no expiry while you keep
using it, and a forced sign-in only after thirty days without visiting.

The access token is not what implements that, and is deliberately left short.
The client exchanges it silently, so a signed-in customer never sees it
expire; making it long instead would mean a stolen one stays valid for two
days with no way to revoke it. What a person actually feels is the session,
and that is what these are about.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from app.auth import sessions, tokens
from app.db.database import engine as app_engine
from app.db.user_models import User, UserSession
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

# SQLite stores `DateTime(timezone=True)` without the offset, so a session read
# back is naive and `sessions.verify`'s comparison against an aware `now`
# raises there — and only there. Tests that go through verify() need the real
# column type; the arithmetic ones do not.
_IS_POSTGRES = app_engine.dialect.name == "postgresql"
_PG_ONLY = pytest.mark.skipif(
    not _IS_POSTGRES,
    reason=(
        "verify() compares timezone-aware timestamps and SQLite drops the offset "
        "on write. CI runs PostgreSQL, where these MUST pass."
    ),
)

ORG = "org_someone"


@pytest.fixture()
def db():
    engine = (
        app_engine
        if _IS_POSTGRES
        else create_engine(
            "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
        )
    )
    for model in (User, UserSession):
        model.__table__.create(engine, checkfirst=True)
    session = sessionmaker(bind=engine)()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture()
def user_id(db) -> str:
    """A fresh account per test.

    `user_sessions.user_id` is a foreign key, so the sessions below need a real
    account to hang off. Unique per test because on PostgreSQL these commit and
    the rows outlive the run.
    """
    account = f"user-{uuid.uuid4()}"
    db.add(
        User(
            id=account,
            org_id=ORG,
            username=f"{account}@example.com",
            email=f"{account}@example.com",
            hashed_password="x",
            role="viewer",
        )
    )
    db.commit()
    return account


def _hours_from_now(when) -> float:
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return (when - datetime.now(timezone.utc)).total_seconds() / 3600


# ---------------------------------------------------------------------------
# How long a session lasts, and what extends it.
# ---------------------------------------------------------------------------


def test_a_session_lasts_thirty_days(db, user_id):
    _raw, row = sessions.issue(db, user_id=user_id, org_id=ORG)

    assert tokens.REFRESH_TOKEN_TTL_DAYS == 30
    assert 29.5 < _hours_from_now(row.expires_at) / 24 <= 30.0


def test_using_it_buys_another_full_window(db, user_id):
    """The sliding half, and the whole point of the request.

    An active customer must never be signed out, so every visit has to reset
    the clock rather than count down from the original login.
    """
    _raw, row = sessions.issue(db, user_id=user_id, org_id=ORG)

    # As if it were used 29 days in, with one left on the original clock.
    row.expires_at = datetime.now(timezone.utc) + timedelta(days=1)
    db.commit()

    _new_raw, new_row = sessions.rotate(db, row)

    assert (
        _hours_from_now(new_row.expires_at) > 47
    ), "a visit did not extend the session; it would still expire on the original clock"


@_PG_ONLY
def test_a_session_past_its_window_is_over(db, user_id):
    raw, row = sessions.issue(db, user_id=user_id, org_id=ORG)
    row.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
    db.commit()

    assert sessions.verify(db, raw) is None, "an expired session was still accepted"


@_PG_ONLY
def test_a_session_inside_the_window_is_still_good(db, user_id):
    """The negative test above would also pass if verify rejected everything."""
    raw, _row = sessions.issue(db, user_id=user_id, org_id=ORG)

    assert sessions.verify(db, raw) is not None


@_PG_ONLY
def test_the_old_token_stops_working_the_moment_it_is_rotated(db, user_id):
    """Rotation is what makes a short window worth having.

    A refresh token is a bearer credential: whoever holds it can mint access
    tokens. Rotating on every use means a stolen one surfaces — the real
    customer's next refresh finds it already spent.
    """
    raw, row = sessions.issue(db, user_id=user_id, org_id=ORG)
    sessions.rotate(db, row)

    assert sessions.verify(db, raw) is None, "the rotated-away token still worked"


# ---------------------------------------------------------------------------
# The two ways this could be "fixed" wrongly.
# ---------------------------------------------------------------------------


def test_the_access_token_stays_short():
    """Guard against solving the logout by lengthening this instead.

    A long access token cannot be revoked — it is valid until it expires, no
    matter what the session says or who signs out. Length belongs on the
    session, which is revocable.
    """
    assert (
        tokens.ACCESS_TOKEN_TTL_MINUTES <= 60
    ), "the access token was lengthened; revocation stops being immediate"


def test_blank_settings_do_not_take_the_gateway_down_on_boot():
    """These are declared in compose now, and declared-but-unset arrives as `""`.

    `int(os.getenv(name, "15"))` would be `int("")` — an exception at import
    time, before anything serves a single request.
    """
    import importlib

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ACCESS_TOKEN_TTL_MINUTES", "")
        mp.setenv("REFRESH_TOKEN_TTL_DAYS", "")
        reloaded = importlib.reload(tokens)
        try:
            assert reloaded.ACCESS_TOKEN_TTL_MINUTES == 15
            assert reloaded.REFRESH_TOKEN_TTL_DAYS == 30
        finally:
            importlib.reload(tokens)


def test_both_settings_are_declared_in_the_compose_environment():
    """A variable not named there never reaches the container.

    The mail settings were absent for exactly this reason, and every invoice
    email silently went nowhere. An operator changing the session length in
    .env must not be quietly ignored the same way.
    """
    import pathlib

    compose = pathlib.Path(__file__).resolve().parents[4] / "docker-compose.production.yml"
    assert compose.exists(), f"compose file not found at {compose}"
    text = compose.read_text()
    for name in ("ACCESS_TOKEN_TTL_MINUTES", "REFRESH_TOKEN_TTL_DAYS"):
        assert f"{name}:" in text, (
            f"{name} is not declared in the gateway's compose environment, so "
            "setting it in .env would do nothing"
        )
