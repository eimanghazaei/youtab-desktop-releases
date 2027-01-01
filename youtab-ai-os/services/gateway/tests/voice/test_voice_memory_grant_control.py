"""Personal Voice Memory grants are explicit, isolated, retained, and audited."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from app.auth.dependencies import get_current_user
from app.db.user_models import AuthAuditLog, User
from app.voice import memory_grant_routes
from app.voice.memory_boundary import DatabaseVoiceMemoryGrantResolver
from app.voice.memory_grant_models import VoiceMemoryGrantLedger
from app.voice.memory_grant_service import (
    enable_personal_voice_memory,
    read_personal_voice_memory_grant,
    revoke_personal_voice_memory,
)
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


@pytest.fixture
def session_factory() -> sessionmaker:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _foreign_keys(connection, _record) -> None:
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    User.__table__.create(engine)
    AuthAuditLog.__table__.create(engine)
    VoiceMemoryGrantLedger.__table__.create(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory.begin() as db:
        db.add_all(
            [
                User(
                    id="user-a",
                    org_id="tenant-a",
                    username="alice",
                    hashed_password="unused",
                ),
                User(
                    id="user-b",
                    org_id="tenant-a",
                    username="bob",
                    hashed_password="unused",
                ),
            ]
        )
    return factory


def _context() -> dict[str, str]:
    return {
        "request_id": "request-1",
        "ip_address": "127.0.0.1",
        "user_agent": "wp12-test",
    }


def test_enable_reissue_revoke_are_monotonic_retained_and_audited(session_factory) -> None:
    now = datetime.now(UTC)
    with session_factory() as db:
        first = enable_personal_voice_memory(
            db,
            tenant_id="tenant-a",
            user_id="user-a",
            expires_at=now + timedelta(days=30),
            now=now,
            **_context(),
        )
        second = enable_personal_voice_memory(
            db,
            tenant_id="tenant-a",
            user_id="user-a",
            expires_at=None,
            now=now + timedelta(seconds=1),
            **_context(),
        )
        revoked = revoke_personal_voice_memory(
            db,
            tenant_id="tenant-a",
            user_id="user-a",
            now=now + timedelta(seconds=2),
            **_context(),
        )

        assert first.enabled is True and first.grant_epoch == 1
        assert second.enabled is True and second.grant_epoch == 2
        assert revoked.enabled is False and revoked.changed is True
        rows = db.scalars(
            select(VoiceMemoryGrantLedger).order_by(VoiceMemoryGrantLedger.grant_epoch)
        ).all()
        assert [row.grant_epoch for row in rows] == [1, 2]
        assert all(row.revoked_at is not None for row in rows)
        assert db.query(VoiceMemoryGrantLedger).count() == 2
        assert [row.kind for row in db.query(AuthAuditLog).order_by(AuthAuditLog.id)] == [
            "voice_memory_grant_issued",
            "voice_memory_grant_revoked",
            "voice_memory_grant_issued",
            "voice_memory_grant_revoked",
        ]


def test_exact_principal_isolation_and_expiry_fail_closed(session_factory) -> None:
    now = datetime.now(UTC)
    with session_factory() as db:
        enable_personal_voice_memory(
            db,
            tenant_id="tenant-a",
            user_id="user-a",
            expires_at=now + timedelta(seconds=1),
            now=now,
            **_context(),
        )
        assert (
            read_personal_voice_memory_grant(
                db, tenant_id="tenant-a", user_id="user-b", now=now
            ).enabled
            is False
        )
        assert (
            read_personal_voice_memory_grant(
                db, tenant_id="tenant-a", user_id="user-a", now=now + timedelta(seconds=2)
            ).enabled
            is False
        )

    resolver = DatabaseVoiceMemoryGrantResolver(session_factory)
    assert resolver.resolve_current(tenant_id="tenant-a", user_id="user-b", now=now) is None
    assert (
        resolver.resolve_current(
            tenant_id="tenant-a", user_id="user-a", now=now + timedelta(seconds=2)
        )
        is None
    )


def test_audit_failure_rolls_back_issuance(session_factory, monkeypatch) -> None:
    def refuse_audit(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("audit unavailable")

    monkeypatch.setattr(
        "app.voice.memory_grant_service.record_auth_audit",
        refuse_audit,
    )
    with session_factory() as db:
        with pytest.raises(RuntimeError, match="audit unavailable"):
            enable_personal_voice_memory(
                db,
                tenant_id="tenant-a",
                user_id="user-a",
                expires_at=None,
                **_context(),
            )
        db.rollback()
        assert db.query(VoiceMemoryGrantLedger).count() == 0


def test_authenticated_surface_controls_memory_without_recording_preferences(
    session_factory,
) -> None:
    app = FastAPI()
    app.include_router(memory_grant_routes.router)
    app.dependency_overrides[get_current_user] = lambda: {
        "tenant_id": "tenant-a",
        "user_id": "user-a",
    }
    app.dependency_overrides[memory_grant_routes.db] = lambda: session_factory()

    with TestClient(app) as client:
        initial = client.get("/v1/voice/memory-grant")
        enabled = client.put("/v1/voice/memory-grant", json={})
        disabled = client.delete("/v1/voice/memory-grant")

    assert initial.status_code == 200 and initial.json()["enabled"] is False
    assert enabled.status_code == 200 and enabled.json()["enabled"] is True
    assert enabled.json()["grant_epoch"] == 1
    assert disabled.status_code == 200 and disabled.json()["enabled"] is False
    with session_factory() as db:
        # This surface has no dependency on, read of, or mutation of recording
        # preferences; its only durable writes are grant history and audit.
        assert db.query(VoiceMemoryGrantLedger).count() == 1
        assert db.query(AuthAuditLog).count() == 2


def test_surface_requires_authentication(session_factory) -> None:
    app = FastAPI()
    app.include_router(memory_grant_routes.router)
    app.dependency_overrides[memory_grant_routes.db] = lambda: session_factory()
    with TestClient(app) as client:
        assert client.get("/v1/voice/memory-grant").status_code == 401
        assert client.put("/v1/voice/memory-grant", json={}).status_code == 401
        assert client.delete("/v1/voice/memory-grant").status_code == 401
