"""ISO-06 — token scope and revocation.

Four properties that together say "a credential grants exactly what it was
issued for, and no more, and stops the moment it is revoked":

  (a) An API key missing a required scope is refused (403) by the real
      ``require_scope`` gate — a key scoped ``chat:write`` cannot reach a
      ``chat:admin`` action.
  (b) A revoked refresh token no longer verifies, so ``/v1/auth/refresh``
      cannot mint anything from it.
  (c) Revoking a session kills the *only* path that renews access: the access
      token itself is stateless and still decodes until it expires (that is the
      documented design — revocation is by session, so the short access TTL is
      the exposure window), but no NEW access token can be minted once the
      session behind it is gone.
  (d) A token issued for user A carries A's identity, and a user-scoped handler
      driven by that identity returns only A's rows — B's rows are invisible and
      unmutatable through A's credential.

These exercise the real code: ``app/apikeys/permissions.require_scope``,
``app/auth/sessions.{issue,revoke,verify,rotate}``,
``app/auth/tokens.{create_access_token,decode_access_token}``, and the real
``list_keys`` / ``revoke_key`` handlers over a real session.

DB-dialect note (mirrors ``test_one_login_and_you_stay_signed_in.py``):
``UserSession.expires_at`` is ``DateTime(timezone=True)`` and sqlite drops the
offset on write, so ``sessions.verify``'s aware/naive comparison of an *unexpired*
row raises only on sqlite. The revocation path we assert returns ``None`` at the
``revoked`` check *before* that comparison, so it runs everywhere; the positive
"unrevoked still verifies" control and the full ``/v1/auth/refresh`` route go
through the comparison and are therefore marked PostgreSQL-only, where CI runs
them. They are skipped, never deleted.

Synthetic principals only.
"""

from __future__ import annotations

import asyncio
import uuid

import pytest
from app.apikeys.permissions import require_scope
from app.auth import sessions, tokens
from app.db.apikey_models import APIKey
from app.db.database import engine as app_engine
from app.db.user_models import User, UserSession
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

_PG_SKIP_REASON = (
    "verify() compares timezone-aware timestamps against an unexpired row and "
    "sqlite drops the offset on write. CI runs PostgreSQL, where these MUST pass."
)

_pg_available_cache: bool | None = None


def _pg_reachable() -> bool:
    """A real, connectable PostgreSQL — not merely a postgres-shaped URL.

    ``app_engine.dialect.name`` is ``"postgresql"`` from the default DATABASE_URL
    even off-CI where nothing is listening, so it cannot decide skips. CI has a
    live server; local runs fail the connect fast (the host does not resolve).

    Evaluated LAZILY — never at import — and BOUNDED: the probe uses a throwaway
    engine carrying a short ``connect_timeout`` so an unreachable-but-postgres-
    shaped ``DATABASE_URL`` fails in ~2s instead of stalling pytest collection
    until the OS timeout. The result is cached, so the connect is attempted at
    most once per process.
    """
    global _pg_available_cache
    if _pg_available_cache is not None:
        return _pg_available_cache

    reachable = False
    if app_engine.dialect.name == "postgresql":
        probe = create_engine(app_engine.url, connect_args={"connect_timeout": 2})
        try:
            probe.connect().close()
            reachable = True
        except Exception:
            reachable = False
        finally:
            probe.dispose()

    _pg_available_cache = reachable
    return reachable


ORG = "org-iso06"


def _sqlite_session() -> Session:
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    for model in (User, UserSession):
        model.__table__.create(engine, checkfirst=True)
    return sessionmaker(bind=engine)()


# ===========================================================================
# (a) Scope enforcement — the real require_scope gate
# ===========================================================================


def _key_with_scopes(scopes: str) -> APIKey:
    return APIKey(
        id="k1",
        org_id=ORG,
        user_id="user-a",
        name="k1",
        hashed_key="hash-k1",
        scopes=scopes,
        rate_limit="100/min",
        usage_count=0,
        active=True,
    )


def test_key_without_the_required_scope_is_refused() -> None:
    """A ``chat:write`` key reaching for a ``chat:admin`` action → 403."""
    from fastapi import HTTPException

    key = _key_with_scopes("chat:write")
    with pytest.raises(HTTPException) as exc:
        require_scope(key, "chat:admin")
    assert exc.value.status_code == 403
    assert exc.value.detail == "missing_required_scope"


def test_key_with_the_required_scope_passes() -> None:
    """Positive control: the same gate must ALLOW the scope it was issued.
    Without this, a gate that denied everything would also pass the test above.
    """
    key = _key_with_scopes("chat:write,chat:admin")
    assert require_scope(key, "chat:admin") is True
    assert require_scope(key, "chat:write") is True


def test_scope_matching_is_exact_not_substring() -> None:
    """``chat:write`` must not satisfy ``chat`` or ``write`` or ``chat:writer``.
    A substring check would silently widen every key's authority."""
    from fastapi import HTTPException

    key = _key_with_scopes("chat:write")
    for over_broad in ("chat", "write", "chat:writer", "chat:write:all"):
        with pytest.raises(HTTPException) as exc:
            require_scope(key, over_broad)
        assert exc.value.status_code == 403


def test_empty_scopes_grant_nothing() -> None:
    from fastapi import HTTPException

    key = _key_with_scopes("")
    with pytest.raises(HTTPException):
        require_scope(key, "chat:write")


# ===========================================================================
# Session/refresh fixtures
# ===========================================================================


@pytest.fixture()
def db() -> Session:
    """A sqlite session for the revocation paths that DON'T hit the tz compare.

    ``sessions.verify`` returns None at its ``revoked`` check before comparing
    ``expires_at``, so the revoked-token assertions run on sqlite everywhere.
    The unrevoked positive control and the full route go through the compare and
    use the PostgreSQL fixture below instead.
    """
    session = _sqlite_session()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture()
def pg_db() -> Session:
    """A real PostgreSQL session (CI only).

    The PG-availability probe runs HERE, at fixture-call time — never at import —
    so an unreachable ``DATABASE_URL`` cannot stall collection. Off-CI the two
    real-PG cases skip cleanly; CI provides the live server and runs them.
    """
    if not _pg_reachable():
        pytest.skip(_PG_SKIP_REASON)
    for model in (User, UserSession):
        model.__table__.create(app_engine, checkfirst=True)
    session = sessionmaker(bind=app_engine)()
    try:
        yield session
    finally:
        session.close()


def _seed_user(session: Session) -> str:
    account = f"user-{uuid.uuid4()}"
    session.add(
        User(
            id=account,
            org_id=ORG,
            username=f"{account}@example.com",
            email=f"{account}@example.com",
            hashed_password="x",
            role="viewer",
        )
    )
    session.commit()
    return account


@pytest.fixture()
def user_id(db) -> str:
    return _seed_user(db)


@pytest.fixture()
def pg_user_id(pg_db) -> str:
    return _seed_user(pg_db)


# ===========================================================================
# (b) A revoked refresh token no longer verifies
# ===========================================================================


def test_revoked_refresh_token_stops_verifying(db, user_id) -> None:
    """The engine behind ``/v1/auth/refresh``: once the session is revoked,
    ``sessions.verify`` returns None, so refresh has nothing to rotate.

    Runs on sqlite because ``verify`` short-circuits at the ``revoked`` check
    before the timezone comparison.
    """
    raw, row = sessions.issue(db, user_id=user_id, org_id=ORG)
    sessions.revoke(db, row, reason="user_logout")

    assert sessions.verify(db, raw) is None, "a revoked refresh token still verified"


def test_revoke_all_kills_every_session_for_the_user(db, user_id) -> None:
    """Password-change / force-logout: every refresh token dies at once."""
    raw1, _ = sessions.issue(db, user_id=user_id, org_id=ORG)
    raw2, _ = sessions.issue(db, user_id=user_id, org_id=ORG)

    revoked = sessions.revoke_all_for_user(db, user_id=user_id, reason="password_change")

    assert revoked == 2
    assert sessions.verify(db, raw1) is None
    assert sessions.verify(db, raw2) is None


def test_unrevoked_token_still_verifies(pg_db, pg_user_id) -> None:
    """Positive control (PG-only): the negative tests above would also pass if
    ``verify`` rejected everything. This proves it accepts a live token."""
    raw, _ = sessions.issue(pg_db, user_id=pg_user_id, org_id=ORG)
    assert sessions.verify(pg_db, raw) is not None


def test_refresh_route_rejects_a_revoked_token(pg_db, pg_user_id) -> None:
    """Full route (PG-only): POST /v1/auth/refresh with a revoked refresh token
    → 401 ``invalid_refresh_token``. The route opens its own ``SessionLocal``,
    so this needs the real database CI provides."""
    from app.auth import routes as auth_routes
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    raw, row = sessions.issue(pg_db, user_id=pg_user_id, org_id=ORG)
    sessions.revoke(pg_db, row, reason="user_logout")

    app = FastAPI()
    # The router carries no prefix of its own; main.py mounts it at /v1/auth,
    # so mirror that here or the POST 404s instead of reaching the handler.
    app.include_router(auth_routes.router, prefix="/v1/auth")
    client = TestClient(app)

    resp = client.post("/v1/auth/refresh", json={"refresh_token": raw})
    assert resp.status_code == 401
    assert resp.json()["detail"] == "invalid_refresh_token"


def test_expired_refresh_token_stops_verifying(pg_db, pg_user_id) -> None:
    """An EXPIRED (not revoked) refresh token must not verify. This goes through
    the timezone-aware ``expires_at`` comparison, so it is PostgreSQL-only."""
    from datetime import UTC, datetime, timedelta

    raw, row = sessions.issue(pg_db, user_id=pg_user_id, org_id=ORG)
    assert sessions.verify(pg_db, raw) is not None  # live before expiry
    row.expires_at = datetime.now(UTC) - timedelta(seconds=1)
    pg_db.add(row)
    pg_db.commit()
    assert sessions.verify(pg_db, raw) is None, "an expired refresh token still verified"


def test_malformed_refresh_token_verifies_to_none(db) -> None:
    """A garbage / malformed token is rejected (None) — the hash lookup misses
    before any tz comparison, so this runs on sqlite. It must not raise."""
    assert sessions.verify(db, "not-a-real-token-................") is None
    assert sessions.verify(db, "") is None


def test_refresh_route_rejects_a_malformed_token(pg_db, pg_user_id) -> None:
    """Full route (PG-only): a malformed refresh_token → 401 ``invalid_refresh_token``
    — an AUTHENTICATION failure (401), never a 404/500 that would distinguish a
    non-existent token from a rejected one (no oracle)."""
    from app.auth import routes as auth_routes
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()
    app.include_router(auth_routes.router, prefix="/v1/auth")
    client = TestClient(app)

    resp = client.post("/v1/auth/refresh", json={"refresh_token": "garbage-not-a-token"})
    assert resp.status_code == 401
    assert resp.json()["detail"] == "invalid_refresh_token"


# ===========================================================================
# (c) A revoked session's access token cannot mint a new token
# ===========================================================================


def test_access_token_is_stateless_but_cannot_be_renewed_after_revocation(db, user_id) -> None:
    """The design contract, asserted end to end on real code:

    * the access token is stateless — it still *decodes* after the session is
      revoked (revocation is by session, not by access token; the short access
      TTL is the accepted exposure window), BUT
    * the session behind it is the only thing that can mint the NEXT access
      token, and once revoked ``sessions.verify`` refuses it — so renewal stops.

    If someone "fixed" logout by making the access token itself long-lived and
    unrevocable, this test would still pass on the decode line and fail to prove
    anything — so it also asserts the renewal path is dead, which is the part
    that actually protects the user.
    """
    access, _exp = tokens.create_access_token(
        user_id=user_id, username="a@example.com", role="viewer", tenant_id=ORG
    )
    raw, row = sessions.issue(db, user_id=user_id, org_id=ORG)

    # Stateless: decodes fine while unrevoked, and identity is the real user.
    claims = tokens.decode_access_token(access)
    assert claims["sub"] == user_id
    assert claims["type"] == "access"

    sessions.revoke(db, row, reason="user_logout")

    # The access token is stateless, so it still decodes...
    assert tokens.decode_access_token(access)["sub"] == user_id
    # ...but the session that would mint the next one is gone.
    assert sessions.verify(db, raw) is None, "renewal path survived session revocation"


def test_a_refresh_token_is_not_accepted_as_an_access_token() -> None:
    """Confusion-deputy guard: the opaque refresh token is not a JWT and must
    never decode as an access token."""
    raw, _hash, _exp = tokens.generate_refresh_token()
    with pytest.raises(Exception):  # noqa: B017 - jose.JWTError or ValueError
        tokens.decode_access_token(raw)


# ===========================================================================
# (d) A cross-user token never reads another user's rows
# ===========================================================================


def _apikey(key_id: str, tenant_id: str, user_id: str) -> APIKey:
    return APIKey(
        id=key_id,
        org_id=tenant_id,
        user_id=user_id,
        name=key_id,
        hashed_key=f"hash-{key_id}",
        scopes="chat:write",
        rate_limit="100/min",
        usage_count=0,
        active=True,
    )


@pytest.fixture()
def apikey_db() -> Session:
    engine = create_engine("sqlite://")
    APIKey.__table__.create(engine)
    session = Session(engine)
    session.add_all(
        [
            _apikey("key-a", "org-a", "user-a"),
            _apikey("key-b-same-tenant", "org-a", "user-b"),
            _apikey("key-c-other-tenant", "org-b", "user-c"),
        ]
    )
    session.commit()
    try:
        yield session
    finally:
        session.close()


def _principal_from_access_token(*, user_id: str, tenant_id: str) -> dict:
    """Mint a real access token for this identity, decode it the way
    ``get_current_user`` does, and build the principal dict the handlers read.
    Ties the token's claims — not a hand-written dict — to the query scope."""
    access, _ = tokens.create_access_token(
        user_id=user_id, username=f"{user_id}@example.com", role="user", tenant_id=tenant_id
    )
    claims = tokens.decode_access_token(access)
    return {"user_id": claims["sub"], "tenant_id": claims["tenant_id"], "role": claims["role"]}


def test_As_token_lists_only_As_keys(apikey_db) -> None:
    """The identity carried by A's access token scopes the read to A's rows."""
    from app.apikeys.routes import list_keys

    principal_a = _principal_from_access_token(user_id="user-a", tenant_id="org-a")
    response = asyncio.run(list_keys(user=principal_a, database=apikey_db))

    assert [row["id"] for row in response["keys"]] == ["key-a"]


def test_As_token_cannot_revoke_a_same_tenant_siblings_key(apikey_db) -> None:
    """Same tenant, different user — the case a tenant-only filter would miss."""
    from app.apikeys.routes import revoke_key

    principal_a = _principal_from_access_token(user_id="user-a", tenant_id="org-a")
    result = asyncio.run(revoke_key("key-b-same-tenant", user=principal_a, database=apikey_db))

    assert result == {"success": False, "detail": "key_not_found"}
    assert apikey_db.get(APIKey, "key-b-same-tenant").active is True


def test_As_token_cannot_revoke_a_cross_tenant_key(apikey_db) -> None:
    from app.apikeys.routes import revoke_key

    principal_a = _principal_from_access_token(user_id="user-a", tenant_id="org-a")
    result = asyncio.run(revoke_key("key-c-other-tenant", user=principal_a, database=apikey_db))

    assert result == {"success": False, "detail": "key_not_found"}
    assert apikey_db.get(APIKey, "key-c-other-tenant").active is True
