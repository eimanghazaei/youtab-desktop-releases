"""Current private-workspace authority for personal Memory."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from app.db.database import Base
from app.db.org_models import Organization  # noqa: F401 - registers FK metadata
from app.db.user_models import User
from app.memory.workspace_authority import (
    MemoryWorkspaceAuthorityDeniedError,
    MemoryWorkspaceAuthorityUnavailableError,
    resolve_private_memory_workspace,
    revalidate_private_memory_workspace,
)
from app.office.enums import WorkspaceCapability
from app.office.models import WorkspaceMembershipRecord, WorkspaceRecord
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker


@pytest.fixture()
def session_factory():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


def _private_authority(factory, *, user_id: str = "user-a", tenant_id: str = "tenant-a"):
    with factory() as db:
        db.add(
            User(
                id=user_id,
                org_id=tenant_id,
                username=user_id,
                hashed_password="not-a-secret",
                active=True,
                locked=False,
            )
        )
        db.add(
            WorkspaceRecord(
                id=f"workspace-{user_id}",
                tenant_id=tenant_id,
                kind="private",
                state="active",
                display_name="Private",
                private_owner_user_id=user_id,
                version=1,
                authority_epoch=3,
                created_by_user_id=user_id,
            )
        )
        db.add(
            WorkspaceMembershipRecord(
                id=f"membership-{user_id}",
                tenant_id=tenant_id,
                workspace_id=f"workspace-{user_id}",
                user_id=user_id,
                generation=2,
                role="owner",
                state="active",
                authorization_version=4,
                granted_by_user_id=user_id,
                activated_at=datetime.now(UTC),
            )
        )
        db.commit()


def test_resolver_derives_complete_private_workspace_and_revalidates(session_factory) -> None:
    _private_authority(session_factory)

    scope = resolve_private_memory_workspace(
        principal_user_id="user-a",
        required_capabilities={
            WorkspaceCapability.READ_CONTENT,
            WorkspaceCapability.WRITE_CONTENT,
        },
        session_factory=session_factory,
    )

    assert scope.tenant_id == "tenant-a"
    assert scope.workspace_id == "workspace-user-a"
    assert scope.membership_id == "membership-user-a"
    assert scope.membership_generation == 2
    assert scope.authorization_version == 4
    assert scope.workspace_epoch == 3
    with session_factory() as db:
        revalidate_private_memory_workspace(
            db,
            snapshot=scope,
            required_capabilities={WorkspaceCapability.WRITE_CONTENT},
        )


def test_stale_membership_snapshot_is_refused_in_effect_transaction(session_factory) -> None:
    _private_authority(session_factory)
    scope = resolve_private_memory_workspace(
        principal_user_id="user-a",
        required_capabilities={WorkspaceCapability.WRITE_CONTENT},
        session_factory=session_factory,
    )
    with session_factory() as db:
        membership = db.get(WorkspaceMembershipRecord, scope.membership_id)
        assert membership is not None
        membership.authorization_version += 1
        db.commit()
    with session_factory() as db:
        with pytest.raises(MemoryWorkspaceAuthorityDeniedError, match="not_current"):
            revalidate_private_memory_workspace(
                db,
                snapshot=scope,
                required_capabilities={WorkspaceCapability.WRITE_CONTENT},
            )


@pytest.mark.parametrize(
    ("target", "field", "value"),
    [
        ("membership", "generation", 3),
        ("membership", "authorization_version", 5),
        ("workspace", "authority_epoch", 4),
        ("membership", "state", "revoked"),
        ("workspace", "state", "archived"),
    ],
)
def test_every_revocable_workspace_coordinate_is_revalidated(
    session_factory,
    target,
    field,
    value,
) -> None:
    _private_authority(session_factory)
    scope = resolve_private_memory_workspace(
        principal_user_id="user-a",
        required_capabilities={WorkspaceCapability.WRITE_CONTENT},
        session_factory=session_factory,
    )
    with session_factory() as db:
        row = (
            db.get(WorkspaceMembershipRecord, scope.membership_id)
            if target == "membership"
            else db.get(WorkspaceRecord, scope.workspace_id)
        )
        assert row is not None
        setattr(row, field, value)
        if target == "membership" and field == "state" and value == "revoked":
            row.revoked_at = datetime.now(UTC)
            row.revoked_by_user_id = "user-a"
            row.revoked_reason = "security regression test"
        db.commit()

    with session_factory() as db:
        with pytest.raises(MemoryWorkspaceAuthorityDeniedError):
            revalidate_private_memory_workspace(
                db,
                snapshot=scope,
                required_capabilities={WorkspaceCapability.WRITE_CONTENT},
            )


@pytest.mark.parametrize(("field", "value"), [("active", False), ("locked", True)])
def test_inactive_or_locked_principal_is_refused_at_admission(
    session_factory,
    field,
    value,
) -> None:
    _private_authority(session_factory)
    with session_factory() as db:
        user = db.get(User, "user-a")
        setattr(user, field, value)
        db.commit()

    with pytest.raises(MemoryWorkspaceAuthorityDeniedError):
        resolve_private_memory_workspace(
            principal_user_id="user-a",
            required_capabilities={WorkspaceCapability.READ_CONTENT},
            session_factory=session_factory,
        )


def test_forged_cross_tenant_snapshot_is_refused(session_factory) -> None:
    _private_authority(session_factory)
    scope = resolve_private_memory_workspace(
        principal_user_id="user-a",
        required_capabilities={WorkspaceCapability.READ_CONTENT},
        session_factory=session_factory,
    ).model_copy(update={"tenant_id": "tenant-forged"})

    with session_factory() as db:
        with pytest.raises(MemoryWorkspaceAuthorityDeniedError):
            revalidate_private_memory_workspace(
                db,
                snapshot=scope,
                required_capabilities={WorkspaceCapability.READ_CONTENT},
            )


def test_missing_workspace_is_refused_without_fallback(session_factory) -> None:
    with session_factory() as db:
        db.add(
            User(
                id="user-without-workspace",
                org_id="tenant-a",
                username="user-without-workspace",
                hashed_password="not-a-secret",
                active=True,
                locked=False,
            )
        )
        db.commit()

    with pytest.raises(MemoryWorkspaceAuthorityDeniedError):
        resolve_private_memory_workspace(
            principal_user_id="user-without-workspace",
            required_capabilities={WorkspaceCapability.READ_CONTENT},
            session_factory=session_factory,
        )


def test_same_tenant_non_owner_and_database_outage_fail_closed(session_factory) -> None:
    _private_authority(session_factory, user_id="owner")
    with session_factory() as db:
        db.add(
            User(
                id="sibling",
                org_id="tenant-a",
                username="sibling",
                hashed_password="not-a-secret",
                active=True,
            )
        )
        db.commit()

    with pytest.raises(MemoryWorkspaceAuthorityDeniedError):
        resolve_private_memory_workspace(
            principal_user_id="sibling",
            required_capabilities={WorkspaceCapability.READ_CONTENT},
            session_factory=session_factory,
        )

    def broken_factory() -> Session:
        raise RuntimeError("database unavailable")

    with pytest.raises(MemoryWorkspaceAuthorityUnavailableError):
        resolve_private_memory_workspace(
            principal_user_id="owner",
            required_capabilities={WorkspaceCapability.READ_CONTENT},
            session_factory=broken_factory,
        )
