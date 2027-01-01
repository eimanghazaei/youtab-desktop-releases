"""Real-PostgreSQL proofs for cross-scope and private/owner invariants."""

from __future__ import annotations

import importlib.util
import os
import uuid
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from app.db.database import engine
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.skipif(
    engine.dialect.name != "postgresql" or os.environ.get("CI", "").lower() != "true",
    reason="CI runs Workspace Authority DB proofs on PostgreSQL",
)


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def _user(connection, user_id: str, tenant_id: str) -> None:
    connection.execute(
        sa.text(
            "INSERT INTO users "
            "(id,org_id,username,hashed_password,role,permissions,active,must_change_password,"
            "email_verified,locked,failed_login_count,mfa_enabled,webauthn_policy) "
            "VALUES (:id,:tenant,:username,'not-a-real-secret','viewer','[]',true,false,true,false,0,false,"
            "'webauthn_optional')"
        ),
        {"id": user_id, "tenant": tenant_id, "username": user_id},
    )


def _install_migration_guards_if_metadata_created_the_schema(connection) -> None:
    """Keep create-all CI equivalent to a migrated database for trigger proofs."""
    installed = connection.scalar(
        sa.text(
            "SELECT count(*) FROM pg_trigger "
            "WHERE tgname = 'trg_workspace_membership_invariants' AND NOT tgisinternal"
        )
    )
    if installed:
        return

    migration_path = (
        Path(__file__).parents[2] / "alembic" / "versions" / "0068_workspace_authority.py"
    )
    spec = importlib.util.spec_from_file_location("workspace_authority_migration", migration_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load Workspace Authority migration")
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    operations = Operations(MigrationContext.configure(connection))
    migration._install_postgresql_guards(operations)


@pytest.fixture()
def connection():
    with engine.connect() as conn:
        transaction = conn.begin()
        try:
            _install_migration_guards_if_metadata_created_the_schema(conn)
            yield conn
        finally:
            transaction.rollback()


def test_private_workspace_rejects_an_extra_member_and_any_invitation(connection) -> None:
    tenant = _id("org")
    owner, other, workspace = _id("usr"), _id("usr"), _id("ws")
    _user(connection, owner, tenant)
    _user(connection, other, tenant)
    connection.execute(
        sa.text(
            "INSERT INTO workspaces "
            "(id,tenant_id,kind,state,display_name,private_owner_user_id,version,authority_epoch,created_by_user_id) "
            "VALUES (:w,:t,'private','active','Private',:owner,1,1,:owner)"
        ),
        {"w": workspace, "t": tenant, "owner": owner},
    )
    owner_membership = _id("mem")
    connection.execute(
        sa.text(
            "INSERT INTO workspace_memberships "
            "(id,tenant_id,workspace_id,user_id,generation,role,state,authorization_version,"
            "granted_by_user_id,activated_at) "
            "VALUES (:m,:t,:w,:u,1,'owner','active',1,:u,now())"
        ),
        {"m": owner_membership, "t": tenant, "w": workspace, "u": owner},
    )

    with pytest.raises(DBAPIError), connection.begin_nested():
        connection.execute(
            sa.text(
                "INSERT INTO workspace_memberships "
                "(id,tenant_id,workspace_id,user_id,generation,role,state,authorization_version,"
                "granted_by_user_id,activated_at) VALUES (:m,:t,:w,:u,1,'member','active',1,:owner,now())"
            ),
            {"m": _id("mem"), "t": tenant, "w": workspace, "u": other, "owner": owner},
        )

    with pytest.raises(DBAPIError), connection.begin_nested():
        connection.execute(
            sa.text(
                "INSERT INTO workspace_invitations "
                "(id,tenant_id,workspace_id,target_user_id,target_identity_ref,target_email_normalized,"
                "offered_role,inviter_user_id,inviter_membership_id,inviter_authorization_version,"
                "policy_version,verifier_digest,nonce_id,provenance_ref,state,expires_at) "
                "VALUES (:i,:t,:w,:target,'identity:test','target@example.test','member',:owner,:m,1,1,"
                ":digest,:nonce,'verification:test','pending',now()+interval '1 hour')"
            ),
            {
                "i": _id("inv"),
                "t": tenant,
                "w": workspace,
                "target": other,
                "owner": owner,
                "m": owner_membership,
                "digest": uuid.uuid4().hex * 2,
                "nonce": _id("nonce"),
            },
        )


def test_cross_tenant_membership_is_physically_rejected(connection) -> None:
    tenant_a, tenant_b = _id("org"), _id("org")
    owner_a, user_b, workspace = _id("usr"), _id("usr"), _id("ws")
    connection.execute(
        sa.text("INSERT INTO organizations (id,name,plan,active) VALUES (:id,:n,'free',true)"),
        {"id": tenant_a, "n": tenant_a},
    )
    _user(connection, owner_a, tenant_a)
    _user(connection, user_b, tenant_b)
    connection.execute(
        sa.text(
            "INSERT INTO organization_workspace_authorities "
            "(id,tenant_id,organization_id,state,verification_provenance_ref,policy_version,"
            "entitlement_version,security_posture_satisfied,verification_valid_until,authority_epoch,"
            "reconciliation_state,verified_by_user_id) "
            "VALUES (:a,:t,:t,'verified_active','verification:test',1,1,true,now()+interval '1 day',1,"
            "'satisfied',:owner)"
        ),
        {"a": _id("auth"), "t": tenant_a, "owner": owner_a},
    )
    connection.execute(
        sa.text(
            "INSERT INTO workspaces "
            "(id,tenant_id,kind,state,display_name,organization_id,version,authority_epoch,created_by_user_id) "
            "VALUES (:w,:t,'organization','active','Team',:t,1,1,:owner)"
        ),
        {"w": workspace, "t": tenant_a, "owner": owner_a},
    )
    with pytest.raises(DBAPIError), connection.begin_nested():
        connection.execute(
            sa.text(
                "INSERT INTO workspace_memberships "
                "(id,tenant_id,workspace_id,user_id,generation,role,state,authorization_version,"
                "granted_by_user_id,activated_at) VALUES (:m,:t,:w,:u,1,'member','active',1,:owner,now())"
            ),
            {"m": _id("mem"), "t": tenant_a, "w": workspace, "u": user_b, "owner": owner_a},
        )


def test_last_organization_owner_cannot_be_revoked(connection) -> None:
    tenant, owner, workspace = _id("org"), _id("usr"), _id("ws")
    connection.execute(
        sa.text("INSERT INTO organizations (id,name,plan,active) VALUES (:id,:n,'free',true)"),
        {"id": tenant, "n": tenant},
    )
    _user(connection, owner, tenant)
    connection.execute(
        sa.text(
            "INSERT INTO organization_workspace_authorities "
            "(id,tenant_id,organization_id,state,verification_provenance_ref,policy_version,"
            "entitlement_version,security_posture_satisfied,verification_valid_until,authority_epoch,"
            "reconciliation_state,verified_by_user_id) VALUES (:a,:t,:t,'verified_active',"
            "'verification:test',1,1,true,now()+interval '1 day',1,'satisfied',:owner)"
        ),
        {"a": _id("auth"), "t": tenant, "owner": owner},
    )
    connection.execute(
        sa.text(
            "INSERT INTO workspaces (id,tenant_id,kind,state,display_name,organization_id,version,"
            "authority_epoch,created_by_user_id) VALUES (:w,:t,'organization','active','Team',:t,1,1,:o)"
        ),
        {"w": workspace, "t": tenant, "o": owner},
    )
    membership = _id("mem")
    connection.execute(
        sa.text(
            "INSERT INTO workspace_memberships (id,tenant_id,workspace_id,user_id,generation,role,state,"
            "authorization_version,granted_by_user_id,activated_at) "
            "VALUES (:m,:t,:w,:o,1,'owner','active',1,:o,now())"
        ),
        {"m": membership, "t": tenant, "w": workspace, "o": owner},
    )
    with pytest.raises(DBAPIError), connection.begin_nested():
        connection.execute(
            sa.text(
                "UPDATE workspace_memberships SET state='revoked', revoked_at=now(), "
                "revoked_by_user_id=:o, authorization_version=2 WHERE id=:m"
            ),
            {"o": owner, "m": membership},
        )
