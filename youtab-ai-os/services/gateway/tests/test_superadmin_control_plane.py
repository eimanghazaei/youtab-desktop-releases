from __future__ import annotations

from datetime import UTC, datetime

import pytest
from app.db.database import Base
from app.db.superadmin_control_models import SuperadminControlRecord
from app.db.user_models import AuthAuditLog
from app.superadmin import control_plane_routes
from fastapi import HTTPException
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from starlette.requests import Request


@pytest.fixture()
def session_factory(monkeypatch: pytest.MonkeyPatch):
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(
        engine, tables=[SuperadminControlRecord.__table__, AuthAuditLog.__table__]
    )
    factory = sessionmaker(bind=engine)
    monkeypatch.setattr(control_plane_routes, "SessionLocal", factory)
    try:
        yield factory
    finally:
        engine.dispose()


def _request() -> Request:
    return Request({"type": "http", "headers": [], "client": ("127.0.0.1", 1)})


def _actor(user_id: str = "owner") -> dict:
    return {"user_id": user_id, "tenant_id": "platform"}


@pytest.mark.asyncio
async def test_create_list_update_is_versioned_and_audited(session_factory):
    created = await control_plane_routes.create_record(
        "marketplace_partners",
        control_plane_routes.RecordBody(
            name="partner-a",
            kind="publisher",
            status="pending",
            config={"legal_name": "Partner A", "revenue_share_bps": 7000},
            reason="initial onboarding",
        ),
        _request(),
        actor=_actor(),
    )
    assert created["version"] == 1
    listed = await control_plane_routes.list_records("marketplace_partners", actor=_actor())
    assert [row["name"] for row in listed["records"]] == ["partner-a"]

    updated = await control_plane_routes.update_record(
        "marketplace_partners",
        created["id"],
        control_plane_routes.RecordUpdateBody(
            status="approved", expected_version=1, reason="contract verified"
        ),
        _request(),
        actor=_actor(),
    )
    assert updated["status"] == "approved"
    assert updated["version"] == 2
    with session_factory() as db:
        kinds = db.execute(select(AuthAuditLog.kind).order_by(AuthAuditLog.id)).scalars().all()
        assert kinds == [
            "superadmin_control_record_created",
            "superadmin_control_record_updated",
        ]


@pytest.mark.asyncio
async def test_version_conflict_refuses_lost_update(session_factory):
    with session_factory() as db:
        db.add(
            SuperadminControlRecord(
                id="record",
                domain="integrations",
                name="mail",
                kind="provider",
                status="active",
                version=2,
                config={},
                created_by="owner",
                updated_by="owner",
                created_at=datetime.now(UTC),
                updated_at=datetime.now(UTC),
            )
        )
        db.commit()
    with pytest.raises(HTTPException) as error:
        await control_plane_routes.update_record(
            "integrations",
            "record",
            control_plane_routes.RecordUpdateBody(
                status="suspended", expected_version=1, reason="stale request"
            ),
            _request(),
            actor=_actor(),
        )
    assert error.value.status_code == 409


@pytest.mark.asyncio
async def test_preferences_are_private_to_the_authenticated_owner(session_factory):
    for owner in ("owner-a", "owner-b"):
        await control_plane_routes.create_record(
            "notification_preferences",
            control_plane_routes.RecordBody(
                name="ignored-client-value",
                kind="channels",
                status="active",
                config={"email": owner == "owner-a"},
                reason="set channels",
            ),
            _request(),
            actor=_actor(owner),
        )
    result = await control_plane_routes.list_records(
        "notification_preferences", actor=_actor("owner-a")
    )
    assert len(result["records"]) == 1
    assert result["records"][0]["name"] == "owner-a"


def test_domain_status_and_payload_are_bounded():
    with pytest.raises(HTTPException):
        control_plane_routes._domain("secrets")
    with pytest.raises(ValueError):
        control_plane_routes.RecordBody(
            name="x", kind="record", status="unknown", config={}, reason="invalid status"
        )
    with pytest.raises(ValueError):
        control_plane_routes.RecordBody(
            name="x",
            kind="record",
            status="active",
            config={"blob": "x" * 40_000},
            reason="oversized payload",
        )
