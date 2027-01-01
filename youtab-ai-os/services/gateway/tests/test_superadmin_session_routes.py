from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from app.db.database import Base
from app.db.user_models import AuthAuditLog, UserSession
from app.superadmin import session_routes
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from starlette.requests import Request


@pytest.fixture()
def session_factory(monkeypatch: pytest.MonkeyPatch):
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine, tables=[UserSession.__table__, AuthAuditLog.__table__])
    factory = sessionmaker(bind=engine)
    monkeypatch.setattr(session_routes, "SessionLocal", factory)
    try:
        yield factory
    finally:
        engine.dispose()


def _session(session_id: str, user_id: str, *, revoked: bool = False) -> UserSession:
    now = datetime.now(UTC)
    return UserSession(
        id=session_id,
        user_id=user_id,
        org_id="platform",
        refresh_token_hash=f"hash-{session_id}",
        issued_at=now,
        expires_at=now + timedelta(days=1),
        revoked=revoked,
    )


@pytest.mark.asyncio
async def test_session_inventory_is_scoped_to_authenticated_owner(session_factory):
    with session_factory() as db:
        db.add_all([_session("mine", "owner"), _session("other", "someone-else")])
        db.commit()

    result = await session_routes.list_my_sessions(actor={"user_id": "owner"})
    assert [row["id"] for row in result["sessions"]] == ["mine"]
    assert "refresh_token_hash" not in result["sessions"][0]


@pytest.mark.asyncio
async def test_owner_can_revoke_only_own_session_with_audit(session_factory):
    with session_factory() as db:
        db.add_all([_session("mine", "owner"), _session("other", "someone-else")])
        db.commit()

    request = Request({"type": "http", "headers": [], "client": ("127.0.0.1", 1)})
    result = await session_routes.revoke_my_session(
        "mine", request, actor={"user_id": "owner", "tenant_id": "platform"}
    )
    assert result == {"ok": True, "session_id": "mine"}
    with session_factory() as db:
        assert db.get(UserSession, "mine").revoked is True
        assert db.get(UserSession, "other").revoked is False
        kinds = db.execute(select(AuthAuditLog.kind)).scalars().all()
        assert kinds == ["owner_session_revoked"]
