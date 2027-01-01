"""Executable transaction proofs for every authorized User creation path."""

from __future__ import annotations

import asyncio
import hashlib
import uuid
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import pytest
from app.admin import org_service
from app.auth import bootstrap, db_users, oauth_service, register_service
from app.auth.pending_registration_models import PendingRegistration
from app.db.cognitive_models import CognitiveLayerFlag  # noqa: F401 - register table metadata
from app.db.database import Base
from app.db.user_models import AuthAuditLog, User
from app.office.models import (
    WorkspaceAuthorityEventRecord,
    WorkspaceMembershipRecord,
    WorkspaceOutboxRecord,
    WorkspaceRecord,
)
from app.orgs import routes as org_routes
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.orm import Session
from starlette.requests import Request

PATHS = ("email", "oauth", "db_users", "org_route", "legacy_admin", "bootstrap")


@pytest.fixture()
def db() -> Session:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session


def _request(request_id: str = "integration-request") -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/",
            "headers": [(b"x-request-id", request_id.encode())],
            "client": ("127.0.0.1", 1234),
        }
    )


def _invoker(path: str, db: Session, monkeypatch: pytest.MonkeyPatch) -> Callable[[], str]:
    suffix = uuid.uuid4().hex
    tenant_id = f"tenant-{suffix}"
    email = f"user-{suffix}@example.test"

    if path == "email":
        pending_id, code = f"pending-{suffix}", "123456"

        class NaiveDateTime(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime.now(UTC).replace(tzinfo=None)

        monkeypatch.setattr(register_service, "datetime", NaiveDateTime)
        monkeypatch.setattr(register_service.sessions, "issue", lambda *_a, **_k: ("refresh", None))
        monkeypatch.setattr(
            register_service, "create_access_token", lambda **_k: ("access", datetime.now(UTC))
        )

        def invoke() -> str:
            if db.get(PendingRegistration, pending_id) is None:
                db.add(
                    PendingRegistration(
                        id=pending_id,
                        org_id=f"holding-{suffix}",
                        email=email,
                        password_hash="already-hashed",
                        first_name="Test",
                        last_name="User",
                        birth_date=date(1990, 1, 1),
                        code_hash=hashlib.sha256(code.encode()).hexdigest(),
                        code_generated_at=datetime.now(UTC).replace(tzinfo=None),
                        expires_at=datetime.now(UTC).replace(tzinfo=None) + timedelta(minutes=5),
                        attempts=0,
                        status="pending",
                    )
                )
                db.flush()
            result = register_service.verify_registration(db, pending_id=pending_id, code=code)
            return result["user"]["id"]

        return invoke

    if path == "oauth":

        def invoke() -> str:
            user, created = oauth_service._link_or_create_user(
                db,
                provider_user_id=f"google-{suffix}",
                email=email,
                display_name="Test User",
                avatar="",
                locale="en",
                ip_address=None,
                user_agent=None,
                request_id="oauth-integration",
            )
            assert created
            return user.id

        return invoke

    if path == "db_users":

        def invoke() -> str:
            return db_users.create_user(
                db,
                tenant_id=tenant_id,
                username=email,
                email=email,
                password="StrongPassword123!",
                role="operator",
                audit_ctx={"request_id": "admin-integration"},
            ).id

        return invoke

    if path == "org_route":
        actor = User(
            id=f"actor-{suffix}",
            org_id=tenant_id,
            username=f"actor-{suffix}",
            hashed_password="not-a-secret",
            role="tenant_admin",
            active=True,
        )
        db.add(actor)
        db.commit()
        req = org_routes.CreateUserRequest(org_id=tenant_id, username=email, role="viewer")

        def invoke() -> str:
            response = asyncio.run(
                org_routes.create_user(
                    req,
                    _request("x" * 20_000),
                    actor={"user_id": actor.id, "role": actor.role, "tenant_id": tenant_id},
                    database=db,
                )
            )
            return response["user_id"]

        return invoke

    if path == "legacy_admin":
        monkeypatch.setattr(org_service, "SessionLocal", lambda: db)
        user_id = f"legacy-{suffix}"
        req = SimpleNamespace(
            id=user_id,
            org_id=tenant_id,
            username=email,
            hashed_password="not-a-secret",
            role="viewer",
        )

        def invoke() -> str:
            org_service.create_user(req)
            return user_id

        return invoke

    if path == "bootstrap":
        monkeypatch.setattr(bootstrap, "SessionLocal", lambda: db)
        monkeypatch.setenv("ADMIN_USERNAME", f"bootstrap-{suffix}")
        monkeypatch.setenv("ADMIN_PASSWORD", "BootstrapPassword123!")

        def invoke() -> str:
            bootstrap.ensure_bootstrap_admin()
            user_id = db.scalar(select(User.id).where(User.username == f"bootstrap-{suffix}"))
            return user_id or ""

        return invoke

    raise AssertionError(path)


def _assert_complete(db: Session, user_id: str) -> None:
    workspace = db.scalar(
        select(WorkspaceRecord).where(WorkspaceRecord.private_owner_user_id == user_id)
    )
    assert workspace is not None and workspace.kind == "private"
    membership = db.scalar(
        select(WorkspaceMembershipRecord).where(
            WorkspaceMembershipRecord.workspace_id == workspace.id
        )
    )
    assert membership is not None and membership.user_id == user_id and membership.role == "owner"
    authority_event = db.scalar(
        select(WorkspaceAuthorityEventRecord).where(
            WorkspaceAuthorityEventRecord.workspace_id == workspace.id
        )
    )
    assert authority_event is not None and authority_event.membership_id == membership.id
    assert (
        db.scalar(
            select(func.count())
            .select_from(WorkspaceOutboxRecord)
            .where(WorkspaceOutboxRecord.event_id == authority_event.id)
        )
        == 1
    )
    assert (
        db.scalar(
            select(func.count())
            .select_from(AuthAuditLog)
            .where(
                AuthAuditLog.user_id == user_id,
                AuthAuditLog.kind == "private_workspace_provisioned",
            )
        )
        == 1
    )


@pytest.mark.parametrize("path", PATHS)
def test_each_user_creation_path_commits_one_complete_authority(
    path: str, db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_id = _invoker(path, db, monkeypatch)()
    _assert_complete(db, user_id)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("failure_model", [WorkspaceOutboxRecord, AuthAuditLog])
def test_each_user_creation_path_rolls_back_failed_authority_and_retries_completely(
    path: str, failure_model, db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    invoke = _invoker(path, db, monkeypatch)

    def fail_outbox(*_args) -> None:
        raise RuntimeError("injected authority failure")

    event.listen(failure_model, "before_insert", fail_outbox, once=True)
    try:
        invoke()
    except RuntimeError as exc:
        assert "injected authority failure" in str(exc)
        db.rollback()
    finally:
        event.remove(failure_model, "before_insert", fail_outbox)

    assert db.scalar(select(func.count()).select_from(WorkspaceRecord)) == 0
    user_id = invoke()
    _assert_complete(db, user_id)
