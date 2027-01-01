"""Proofs for transactional private-workspace provisioning (C02-WP05)."""

from __future__ import annotations

import inspect
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from app.admin import org_service
from app.auth import bootstrap, db_users, oauth_service, register_service
from app.db.database import Base
from app.db.user_models import AuthAuditLog, User
from app.office.models import (
    WorkspaceAuthorityEventRecord,
    WorkspaceMembershipRecord,
    WorkspaceOutboxRecord,
    WorkspaceRecord,
)
from app.office.provisioning_service import provision_private_workspace
from app.orgs import routes as org_routes
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.orm import Session


@pytest.fixture()
def db() -> Session:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session


def _user(user_id: str = "user-a", tenant_id: str = "tenant-a") -> User:
    return User(
        id=user_id,
        org_id=tenant_id,
        username=user_id,
        hashed_password="not-a-real-secret",
        role="viewer",
        active=True,
    )


def test_provisions_exact_private_owner_authority_and_outbox_without_committing(
    db: Session,
) -> None:
    user = _user()
    db.add(user)
    commits = 0

    def count_commit(_session: Session) -> None:
        nonlocal commits
        commits += 1

    event.listen(db, "after_commit", count_commit)
    result = provision_private_workspace(db, user=user, source="test")

    assert commits == 0
    assert result.created is True
    assert result.workspace.kind == "private"
    assert result.workspace.private_owner_user_id == user.id
    assert result.workspace.organization_id is None
    assert result.membership.user_id == user.id
    assert result.membership.role == "owner"
    assert result.membership.accepted_invitation_id is None
    assert db.scalar(select(func.count()).select_from(WorkspaceAuthorityEventRecord)) == 1
    assert db.scalar(select(func.count()).select_from(WorkspaceOutboxRecord)) == 1
    audit = db.scalar(
        select(AuthAuditLog).where(AuthAuditLog.kind == "private_workspace_provisioned")
    )
    assert audit is not None and audit.user_id == user.id


@pytest.mark.parametrize(
    "untrusted",
    ["x" * 50_000, "request\r\nforged: header\x00", 42, {"not": "a string"}],
)
def test_correlation_is_bounded_deterministic_and_never_contains_untrusted_input(
    db: Session, untrusted: object
) -> None:
    user = _user()
    db.add(user)
    provision_private_workspace(
        db,
        user=user,
        source="org-route",
        correlation_ref=untrusted,  # type: ignore[arg-type]
    )
    authority_event = db.scalar(select(WorkspaceAuthorityEventRecord))
    assert authority_event is not None
    assert authority_event.correlation_ref.startswith("correlation:provision:")
    assert len(authority_event.correlation_ref) == 86
    assert "forged" not in authority_event.correlation_ref
    first = authority_event.correlation_ref
    db.rollback()
    retry_user = _user()
    db.add(retry_user)
    provision_private_workspace(
        db,
        user=retry_user,
        source="org-route",
        correlation_ref=untrusted,  # type: ignore[arg-type]
    )
    assert db.scalar(select(WorkspaceAuthorityEventRecord)).correlation_ref == first


def test_authority_event_records_distinct_creator_actor(db: Session) -> None:
    actor = _user("admin-a")
    user = _user()
    db.add_all([actor, user])
    provision_private_workspace(db, user=user, source="admin", actor_user_id=actor.id)
    authority_event = db.scalar(select(WorkspaceAuthorityEventRecord))
    assert authority_event is not None
    assert authority_event.actor_user_id == actor.id
    assert authority_event.subject_user_id == user.id


def test_is_idempotent_and_never_adds_an_organization_membership(db: Session) -> None:
    user = _user()
    db.add(user)
    first = provision_private_workspace(db, user=user, source="test")
    second = provision_private_workspace(db, user=user, source="retry")

    assert second.created is False
    assert second.workspace.id == first.workspace.id
    assert second.membership.id == first.membership.id
    assert db.scalar(select(func.count()).select_from(WorkspaceRecord)) == 1
    assert db.scalar(select(func.count()).select_from(WorkspaceMembershipRecord)) == 1
    assert db.scalar(select(func.count()).select_from(WorkspaceAuthorityEventRecord)) == 1
    assert db.scalar(select(func.count()).select_from(WorkspaceOutboxRecord)) == 1


def test_failure_after_provisioning_rolls_back_user_and_every_authority_row(db: Session) -> None:
    user = _user()
    db.add(user)

    def fail_outbox(*_args) -> None:
        raise RuntimeError("injected outbox failure")

    event.listen(WorkspaceOutboxRecord, "before_insert", fail_outbox, once=True)
    with pytest.raises(RuntimeError, match="injected outbox failure"):
        provision_private_workspace(db, user=user, source="failure-injection")
    db.rollback()

    for model in (
        User,
        WorkspaceRecord,
        WorkspaceMembershipRecord,
        WorkspaceAuthorityEventRecord,
        WorkspaceOutboxRecord,
        AuthAuditLog,
    ):
        assert db.scalar(select(func.count()).select_from(model)) == 0


@pytest.mark.skipif(
    not os.environ.get("OFFICE_TEST_DATABASE_URL", "").startswith("postgresql"),
    reason="concurrent authority proof requires PostgreSQL",
)
def test_concurrent_retries_converge_on_one_private_workspace() -> None:
    engine = create_engine(os.environ["OFFICE_TEST_DATABASE_URL"], pool_size=20, max_overflow=0)
    suffix = uuid.uuid4().hex
    user_id, tenant_id = f"wp05-user-{suffix}", f"wp05-tenant-{suffix}"
    with Session(engine) as setup:
        setup.add(_user(user_id, tenant_id))
        setup.commit()

    ready = Barrier(20)

    def provision() -> tuple[str, str]:
        with Session(engine) as session:
            user = session.get(User, user_id)
            assert user is not None
            ready.wait(timeout=30)
            result = provision_private_workspace(session, user=user, source="concurrent-retry")
            session.commit()
            return result.workspace.id, result.membership.id

    with ThreadPoolExecutor(max_workers=20) as pool:
        results = list(pool.map(lambda _: provision(), range(20)))
    assert len(set(results)) == 1
    with Session(engine) as verify:
        assert (
            verify.scalar(
                select(func.count())
                .select_from(WorkspaceRecord)
                .where(WorkspaceRecord.private_owner_user_id == user_id)
            )
            == 1
        )
        assert (
            verify.scalar(
                select(func.count())
                .select_from(WorkspaceAuthorityEventRecord)
                .where(WorkspaceAuthorityEventRecord.subject_user_id == user_id)
            )
            == 1
        )
        assert (
            verify.scalar(
                select(func.count())
                .select_from(WorkspaceOutboxRecord)
                .where(
                    WorkspaceOutboxRecord.workspace_id.in_(
                        select(WorkspaceRecord.id).where(
                            WorkspaceRecord.private_owner_user_id == user_id
                        )
                    )
                )
            )
            == 1
        )
        assert (
            verify.scalar(
                select(func.count())
                .select_from(AuthAuditLog)
                .where(
                    AuthAuditLog.user_id == user_id,
                    AuthAuditLog.kind == "private_workspace_provisioned",
                )
            )
            == 1
        )
        assert (
            verify.scalar(
                select(func.count())
                .select_from(WorkspaceMembershipRecord)
                .where(
                    WorkspaceMembershipRecord.user_id == user_id,
                    WorkspaceMembershipRecord.state == "active",
                )
            )
            == 1
        )


@pytest.mark.parametrize(
    "module, function_name",
    [
        (register_service, "verify_registration"),
        (oauth_service, "_link_or_create_user"),
        (db_users, "create_user"),
        (org_routes, "create_user"),
        (org_service, "create_user"),
        (bootstrap, "ensure_bootstrap_admin"),
    ],
)
def test_every_active_user_creation_path_calls_the_provisioner(module, function_name: str) -> None:
    source = inspect.getsource(getattr(module, function_name))
    assert "provision_private_workspace(" in source
