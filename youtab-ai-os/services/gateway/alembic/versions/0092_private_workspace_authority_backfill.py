"""Backfill canonical private Workspace Authority for every existing user.

Revision ID: 0092_private_ws_backfill
Revises: 0091_memory_delete_authority

The runtime began provisioning private authority after the workspace schema was
introduced, so users predating that rollout have no workspace grant to bind to.
This migration deliberately performs a complete read-only preflight before it
inserts anything: an entirely absent authority set is safe to create, and an
exact runtime-shaped set is safe to retain, but partial or contradictory
evidence requires operator reconciliation rather than silent repair.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from collections.abc import Iterator
from typing import NamedTuple

import sqlalchemy as sa
from alembic import op
from sqlalchemy.engine import Connection, CursorResult, RowMapping

revision = "0092_private_ws_backfill"
down_revision = "0091_memory_delete_authority"
branch_labels = None
depends_on = None

_BATCH_SIZE = 500
_LOCK_TIMEOUT = "5s"
_TRANSACTION_BUDGET_SECONDS = 30.0
_ID_NAMESPACE = uuid.UUID("c101a1f6-612d-4d82-a48c-f8cb109bef13")
_SOURCE = "migration_0092_legacy_backfill"


class PrivateWorkspaceBackfillError(RuntimeError):
    """Existing authority is neither wholly absent nor canonically complete."""


class _ExpectedAuthority(NamedTuple):
    user_id: str
    tenant_id: str
    workspace_id: str
    membership_id: str
    event_id: str
    outbox_id: str


class _MigrationDeadline:
    """Apply one monotonic budget across every statement in the migration body."""

    def __init__(self, bind: Connection, *, expires_at: float) -> None:
        self._bind = bind
        self._expires_at = expires_at

    def execute(
        self,
        statement: sa.Executable,
        parameters: dict[str, object] | None = None,
    ) -> CursorResult:
        remaining_ms = int((self._expires_at - time.monotonic()) * 1_000)
        if remaining_ms <= 0:
            raise PrivateWorkspaceBackfillError(
                "0092 backfill refused: transaction-wide migration deadline exceeded"
            )
        if self._bind.dialect.name == "postgresql":
            # SET LOCAL alone would be per statement, not per transaction.
            # Recompute it from one monotonic deadline before every operation;
            # a slow statement is cancelled by PostgreSQL and many fast
            # statements cannot cumulatively run past the same budget.
            self._bind.execute(
                sa.text("SELECT set_config('statement_timeout', :timeout, true)"),
                {"timeout": f"{remaining_ms}ms"},
            )
        return self._bind.execute(statement, parameters or {})


def _stable_id(kind: str, user_id: str) -> str:
    """Remain byte-for-byte compatible with the runtime provisioner."""

    return f"{kind}_{uuid.uuid5(_ID_NAMESPACE, f'{kind}:{user_id}').hex}"


def _expected(user_id: str, tenant_id: str) -> _ExpectedAuthority:
    return _ExpectedAuthority(
        user_id=user_id,
        tenant_id=tenant_id,
        workspace_id=_stable_id("private-workspace", user_id),
        membership_id=_stable_id("private-membership", user_id),
        event_id=_stable_id("private-workspace-event", user_id),
        outbox_id=_stable_id("private-workspace-outbox", user_id),
    )


def _correlation_ref(user_id: str) -> str:
    # This is the runtime's ``supplied is None`` derivation. Keeping the same
    # format makes migration evidence indistinguishable in shape while the
    # source value truthfully identifies the historical backfill.
    material = f"default\0{_SOURCE}\0{user_id}".encode()
    return f"correlation:provision:{hashlib.sha256(material).hexdigest()}"


def _users(deadline: _MigrationDeadline) -> Iterator[_ExpectedAuthority]:
    """Page by primary key so fleet size does not become migration memory use."""

    last_user_id: str | None = None
    while True:
        if last_user_id is None:
            statement = sa.text("SELECT id, org_id FROM users ORDER BY id LIMIT :batch_size")
            parameters = {"batch_size": _BATCH_SIZE}
        else:
            statement = sa.text(
                "SELECT id, org_id FROM users WHERE id > :last_user_id "
                "ORDER BY id LIMIT :batch_size"
            )
            parameters = {"last_user_id": last_user_id, "batch_size": _BATCH_SIZE}
        rows = deadline.execute(statement, parameters).mappings().all()
        if not rows:
            return
        for row in rows:
            yield _expected(str(row["id"]), str(row["org_id"]))
        last_user_id = str(rows[-1]["id"])


def _rows(
    deadline: _MigrationDeadline, statement: str, expected: _ExpectedAuthority
) -> list[RowMapping]:
    return deadline.execute(sa.text(statement), expected._asdict()).mappings().all()


def _audit_is_canonical(audit: RowMapping, expected: _ExpectedAuthority) -> bool:
    try:
        payload = json.loads(audit["payload"])
    except (TypeError, ValueError):
        return False
    return (
        audit["org_id"] == expected.tenant_id
        and audit["actor_user_id"] in {None, expected.user_id}
        and isinstance(payload, dict)
        and payload.get("workspace_id") == expected.workspace_id
        and payload.get("membership_id") == expected.membership_id
        and isinstance(payload.get("source"), str)
        and bool(payload["source"])
    )


def _state(deadline: _MigrationDeadline, expected: _ExpectedAuthority) -> str:
    workspaces = _rows(
        deadline,
        "SELECT id, tenant_id, kind, state, display_name, private_owner_user_id, "
        "organization_id, version, authority_epoch, created_by_user_id "
        "FROM workspaces WHERE id = :workspace_id OR private_owner_user_id = :user_id",
        expected,
    )
    memberships = _rows(
        deadline,
        "SELECT id, tenant_id, workspace_id, user_id, generation, role, state, "
        "authorization_version, granted_by_user_id, accepted_invitation_id, "
        "revoked_at, revoked_by_user_id, revoked_reason "
        "FROM workspace_memberships WHERE id = :membership_id OR workspace_id = :workspace_id",
        expected,
    )
    events = _rows(
        deadline,
        "SELECT id, event_kind, tenant_id, workspace_id, actor_user_id, subject_user_id, "
        "membership_id, invitation_id, authorization_version, workspace_epoch, correlation_ref "
        "FROM workspace_authority_events WHERE id = :event_id OR "
        "(workspace_id = :workspace_id AND event_kind = 'workspace.created')",
        expected,
    )
    outboxes = _rows(
        deadline,
        "SELECT id, event_id, topic, tenant_id, workspace_id, attempt_count, published_at "
        "FROM workspace_outbox WHERE id = :outbox_id OR event_id = :event_id",
        expected,
    )
    audits = _rows(
        deadline,
        "SELECT org_id, user_id, actor_user_id, kind, payload FROM auth_audit_log "
        "WHERE user_id = :user_id AND kind = 'private_workspace_provisioned'",
        expected,
    )

    if not workspaces and not memberships and not events and not outboxes and not audits:
        return "missing"

    canonical = (
        len(workspaces) == 1
        and dict(workspaces[0])
        == {
            "id": expected.workspace_id,
            "tenant_id": expected.tenant_id,
            "kind": "private",
            "state": "active",
            "display_name": "Private workspace",
            "private_owner_user_id": expected.user_id,
            "organization_id": None,
            "version": 1,
            "authority_epoch": 1,
            "created_by_user_id": expected.user_id,
        }
        and len(memberships) == 1
        and dict(memberships[0])
        == {
            "id": expected.membership_id,
            "tenant_id": expected.tenant_id,
            "workspace_id": expected.workspace_id,
            "user_id": expected.user_id,
            "generation": 1,
            "role": "owner",
            "state": "active",
            "authorization_version": 1,
            "granted_by_user_id": expected.user_id,
            "accepted_invitation_id": None,
            "revoked_at": None,
            "revoked_by_user_id": None,
            "revoked_reason": None,
        }
        and len(events) == 1
        and events[0]["id"] == expected.event_id
        and events[0]["event_kind"] == "workspace.created"
        and events[0]["tenant_id"] == expected.tenant_id
        and events[0]["workspace_id"] == expected.workspace_id
        and events[0]["actor_user_id"] in {None, expected.user_id}
        and events[0]["subject_user_id"] == expected.user_id
        and events[0]["membership_id"] == expected.membership_id
        and events[0]["invitation_id"] is None
        and events[0]["authorization_version"] == 1
        and events[0]["workspace_epoch"] == 1
        and isinstance(events[0]["correlation_ref"], str)
        and events[0]["correlation_ref"].startswith("correlation:provision:")
        and len(events[0]["correlation_ref"]) == 86
        and len(outboxes) == 1
        and outboxes[0]["id"] == expected.outbox_id
        and outboxes[0]["event_id"] == expected.event_id
        and outboxes[0]["topic"] == "workspace.authority.v1"
        and outboxes[0]["tenant_id"] == expected.tenant_id
        and outboxes[0]["workspace_id"] == expected.workspace_id
        and outboxes[0]["attempt_count"] >= 0
        and len(audits) == 1
        and _audit_is_canonical(audits[0], expected)
    )
    return "complete" if canonical else "contradictory"


def _insert(deadline: _MigrationDeadline, expected: _ExpectedAuthority) -> None:
    values = expected._asdict()
    deadline.execute(
        sa.text(
            "INSERT INTO workspaces (id, tenant_id, kind, state, display_name, "
            "private_owner_user_id, organization_id, version, authority_epoch, "
            "created_by_user_id) VALUES (:workspace_id, :tenant_id, 'private', 'active', "
            "'Private workspace', :user_id, NULL, 1, 1, :user_id)"
        ),
        values,
    )
    deadline.execute(
        sa.text(
            "INSERT INTO workspace_memberships (id, tenant_id, workspace_id, user_id, "
            "generation, role, state, authorization_version, granted_by_user_id, "
            "accepted_invitation_id, activated_at) VALUES (:membership_id, :tenant_id, "
            ":workspace_id, :user_id, 1, 'owner', 'active', 1, :user_id, NULL, CURRENT_TIMESTAMP)"
        ),
        values,
    )
    deadline.execute(
        sa.text(
            "INSERT INTO workspace_authority_events (id, event_kind, tenant_id, workspace_id, "
            "actor_user_id, subject_user_id, membership_id, invitation_id, "
            "authorization_version, workspace_epoch, correlation_ref) VALUES "
            "(:event_id, 'workspace.created', :tenant_id, :workspace_id, NULL, :user_id, "
            ":membership_id, NULL, 1, 1, :correlation_ref)"
        ),
        {**values, "correlation_ref": _correlation_ref(expected.user_id)},
    )
    deadline.execute(
        sa.text(
            "INSERT INTO workspace_outbox (id, event_id, topic, tenant_id, workspace_id, "
            "attempt_count, published_at) VALUES (:outbox_id, :event_id, "
            "'workspace.authority.v1', :tenant_id, :workspace_id, 0, NULL)"
        ),
        values,
    )
    deadline.execute(
        sa.text(
            "INSERT INTO auth_audit_log (org_id, user_id, actor_user_id, kind, payload) "
            "VALUES (:tenant_id, :user_id, NULL, 'private_workspace_provisioned', :payload)"
        ),
        {
            **values,
            "payload": json.dumps(
                {
                    "source": _SOURCE,
                    "workspace_id": expected.workspace_id,
                    "membership_id": expected.membership_id,
                }
            ),
        },
    )


def upgrade() -> None:
    bind = op.get_bind()
    expires_at = time.monotonic() + _TRANSACTION_BUDGET_SECONDS
    deadline = _MigrationDeadline(bind, expires_at=expires_at)
    if bind.dialect.name == "postgresql":
        # Bound both lock acquisition and total migration work. A large or
        # busy installation must fail before traffic activation and use a
        # separately operated online backfill; it may not turn this revision
        # into an unbounded authentication/write outage.
        deadline.execute(
            sa.text("SELECT set_config('lock_timeout', :timeout, true)"),
            {"timeout": _LOCK_TIMEOUT},
        )

        # Acquire the users lock first. ACCESS EXCLUSIVE conflicts with the
        # SELECT ... FOR UPDATE used by runtime provisioning as well as user
        # creation, so an in-flight provisioner finishes before this snapshot
        # or starts after the canonical graph has committed. Ordinary runtime
        # writes to the evidence tables are then held behind the second lock.
        # The statement timeout above is the hard upper bound on this stall.
        deadline.execute(sa.text("LOCK TABLE users IN ACCESS EXCLUSIVE MODE"))
        deadline.execute(
            sa.text(
                "LOCK TABLE workspaces, workspace_memberships, "
                "workspace_authority_events, workspace_outbox, auth_audit_log "
                "IN SHARE ROW EXCLUSIVE MODE"
            )
        )

    for expected in _users(deadline):
        if _state(deadline, expected) == "contradictory":
            raise PrivateWorkspaceBackfillError(
                "0092 backfill refused: partial or contradictory private Workspace Authority "
                f"for user {expected.user_id!r}"
            )

    for expected in _users(deadline):
        if _state(deadline, expected) == "missing":
            _insert(deadline, expected)

    # Re-read every principal so the revision cannot be stamped over an
    # incomplete insert caused by unexpected database behavior.
    for expected in _users(deadline):
        if _state(deadline, expected) != "complete":
            raise PrivateWorkspaceBackfillError(
                "0092 backfill verification failed for " f"user {expected.user_id!r}"
            )


def downgrade() -> None:
    # Authority events are append-only evidence and 0091 already understands
    # every retained row. A data-destructive downgrade would be less safe than
    # leaving canonical authority in place, so only the Alembic revision moves.
    pass
