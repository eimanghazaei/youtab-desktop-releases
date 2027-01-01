"""Workspace and Membership Authority persistence foundation.

Revision ID: 0068_workspace_authority
Revises: 0067_shared_tenant_is_empty
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from alembic.operations import Operations

revision = "0068_workspace_authority"
down_revision = "0067_shared_tenant_is_empty"
branch_labels = None
depends_on = None


def _timestamps() -> list[sa.Column]:
    return [
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    ]


def upgrade() -> None:
    with op.batch_alter_table("users") as batch:
        batch.create_unique_constraint("uq_users_id_org_id", ["id", "org_id"])

    op.create_table(
        "organization_workspace_authorities",
        sa.Column("id", sa.String(128), primary_key=True),
        sa.Column("tenant_id", sa.String(128), nullable=False),
        sa.Column("organization_id", sa.String(128), nullable=False),
        sa.Column("state", sa.String(32), nullable=False),
        sa.Column("verification_provenance_ref", sa.String(128)),
        sa.Column("policy_version", sa.Integer(), nullable=False),
        sa.Column("entitlement_version", sa.Integer(), nullable=False),
        sa.Column("security_posture_satisfied", sa.Boolean(), nullable=False),
        sa.Column("verification_valid_until", sa.DateTime(timezone=True)),
        sa.Column("authority_epoch", sa.Integer(), nullable=False),
        sa.Column("reconciliation_state", sa.String(32), nullable=False),
        sa.Column("verified_by_user_id", sa.String(128)),
        *_timestamps(),
        sa.ForeignKeyConstraint(["organization_id"], ["organizations.id"]),
        sa.ForeignKeyConstraint(["verified_by_user_id", "tenant_id"], ["users.id", "users.org_id"]),
        sa.UniqueConstraint(
            "tenant_id", "organization_id", name="uq_org_workspace_authority_scope"
        ),
        sa.CheckConstraint("tenant_id = organization_id", name="ck_org_workspace_authority_tenant"),
        sa.CheckConstraint(
            "state IN ('pending','verified_active','suspended','revoked')",
            name="ck_org_workspace_authority_state",
        ),
        sa.CheckConstraint(
            "reconciliation_state IN ('pending','satisfied','failed')",
            name="ck_org_workspace_authority_reconciliation",
        ),
        sa.CheckConstraint("policy_version >= 1", name="ck_org_workspace_authority_policy_version"),
        sa.CheckConstraint(
            "entitlement_version >= 1", name="ck_org_workspace_authority_entitlement_version"
        ),
        sa.CheckConstraint("authority_epoch >= 1", name="ck_org_workspace_authority_epoch"),
        sa.CheckConstraint(
            "state <> 'verified_active' OR "
            "(verification_provenance_ref IS NOT NULL AND verification_valid_until IS NOT NULL "
            "AND verified_by_user_id IS NOT NULL AND security_posture_satisfied = true "
            "AND reconciliation_state = 'satisfied')",
            name="ck_org_workspace_authority_verified_evidence",
        ),
    )
    op.create_index(
        "ix_org_workspace_authority_state",
        "organization_workspace_authorities",
        ["tenant_id", "state"],
    )

    op.create_table(
        "workspaces",
        sa.Column("id", sa.String(128), primary_key=True),
        sa.Column("tenant_id", sa.String(128), nullable=False),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("state", sa.String(32), nullable=False),
        sa.Column("display_name", sa.String(160), nullable=False),
        sa.Column("private_owner_user_id", sa.String(128)),
        sa.Column("organization_id", sa.String(128)),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("authority_epoch", sa.Integer(), nullable=False),
        sa.Column("created_by_user_id", sa.String(128), nullable=False),
        *_timestamps(),
        sa.UniqueConstraint("id", "tenant_id", name="uq_workspaces_id_tenant"),
        sa.UniqueConstraint("private_owner_user_id", name="uq_workspaces_private_owner"),
        sa.ForeignKeyConstraint(
            ["private_owner_user_id", "tenant_id"], ["users.id", "users.org_id"]
        ),
        sa.ForeignKeyConstraint(["created_by_user_id", "tenant_id"], ["users.id", "users.org_id"]),
        sa.ForeignKeyConstraint(
            ["tenant_id", "organization_id"],
            [
                "organization_workspace_authorities.tenant_id",
                "organization_workspace_authorities.organization_id",
            ],
        ),
        sa.CheckConstraint("kind IN ('private','organization')", name="ck_workspaces_kind"),
        sa.CheckConstraint(
            "state IN ('active','suspended','archived')", name="ck_workspaces_state"
        ),
        sa.CheckConstraint("version >= 1", name="ck_workspaces_version"),
        sa.CheckConstraint("authority_epoch >= 1", name="ck_workspaces_authority_epoch"),
        sa.CheckConstraint(
            "(kind = 'private' AND private_owner_user_id IS NOT NULL AND organization_id IS NULL) "
            "OR (kind = 'organization' AND private_owner_user_id IS NULL AND organization_id IS NOT NULL)",
            name="ck_workspaces_binding",
        ),
    )
    op.create_index("ix_workspaces_tenant_state", "workspaces", ["tenant_id", "state"])

    op.create_table(
        "workspace_memberships",
        sa.Column("id", sa.String(128), primary_key=True),
        sa.Column("tenant_id", sa.String(128), nullable=False),
        sa.Column("workspace_id", sa.String(128), nullable=False),
        sa.Column("user_id", sa.String(128), nullable=False),
        sa.Column("generation", sa.Integer(), nullable=False),
        sa.Column("role", sa.String(32), nullable=False),
        sa.Column("state", sa.String(32), nullable=False),
        sa.Column("authorization_version", sa.Integer(), nullable=False),
        sa.Column("granted_by_user_id", sa.String(128), nullable=False),
        sa.Column("accepted_invitation_id", sa.String(128)),
        sa.Column("activated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True)),
        sa.Column("revoked_by_user_id", sa.String(128)),
        sa.Column("revoked_reason", sa.String(256)),
        *_timestamps(),
        sa.ForeignKeyConstraint(
            ["workspace_id", "tenant_id"], ["workspaces.id", "workspaces.tenant_id"]
        ),
        sa.ForeignKeyConstraint(["user_id", "tenant_id"], ["users.id", "users.org_id"]),
        sa.ForeignKeyConstraint(["granted_by_user_id", "tenant_id"], ["users.id", "users.org_id"]),
        sa.ForeignKeyConstraint(["revoked_by_user_id", "tenant_id"], ["users.id", "users.org_id"]),
        sa.UniqueConstraint(
            "workspace_id", "user_id", "generation", name="uq_workspace_membership_generation"
        ),
        sa.UniqueConstraint(
            "id", "tenant_id", "workspace_id", name="uq_workspace_memberships_id_scope"
        ),
        sa.CheckConstraint("generation >= 1", name="ck_workspace_memberships_generation"),
        sa.CheckConstraint(
            "authorization_version >= 1", name="ck_workspace_memberships_authorization_version"
        ),
        sa.CheckConstraint(
            "role IN ('owner','admin','member','auditor')", name="ck_workspace_memberships_role"
        ),
        sa.CheckConstraint("state IN ('active','revoked')", name="ck_workspace_memberships_state"),
        sa.CheckConstraint(
            "(state = 'active' AND revoked_at IS NULL AND revoked_by_user_id IS NULL) OR "
            "(state = 'revoked' AND revoked_at IS NOT NULL AND revoked_by_user_id IS NOT NULL)",
            name="ck_workspace_memberships_revocation",
        ),
    )
    op.create_index(
        "ix_workspace_memberships_scope",
        "workspace_memberships",
        ["tenant_id", "workspace_id", "user_id"],
    )
    op.create_index(
        "uq_workspace_memberships_active_user",
        "workspace_memberships",
        ["workspace_id", "user_id"],
        unique=True,
        postgresql_where=sa.text("state = 'active'"),
        sqlite_where=sa.text("state = 'active'"),
    )

    op.create_table(
        "workspace_invitations",
        sa.Column("id", sa.String(128), primary_key=True),
        sa.Column("tenant_id", sa.String(128), nullable=False),
        sa.Column("workspace_id", sa.String(128), nullable=False),
        sa.Column("target_user_id", sa.String(128), nullable=False),
        sa.Column("target_identity_ref", sa.String(128), nullable=False),
        sa.Column("target_email_normalized", sa.String(320), nullable=False),
        sa.Column("offered_role", sa.String(32), nullable=False),
        sa.Column("inviter_user_id", sa.String(128), nullable=False),
        sa.Column("inviter_membership_id", sa.String(128), nullable=False),
        sa.Column("inviter_authorization_version", sa.Integer(), nullable=False),
        sa.Column("policy_version", sa.Integer(), nullable=False),
        sa.Column("verifier_algorithm", sa.String(16), nullable=False, server_default="sha256"),
        sa.Column("verifier_algorithm_version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("verifier_digest", sa.String(64), nullable=False, unique=True),
        sa.Column("nonce_id", sa.String(128), nullable=False, unique=True),
        sa.Column("provenance_ref", sa.String(128), nullable=False),
        sa.Column("state", sa.String(32), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("consumed_at", sa.DateTime(timezone=True)),
        sa.Column("revoked_at", sa.DateTime(timezone=True)),
        sa.ForeignKeyConstraint(
            ["workspace_id", "tenant_id"], ["workspaces.id", "workspaces.tenant_id"]
        ),
        sa.ForeignKeyConstraint(["target_user_id", "tenant_id"], ["users.id", "users.org_id"]),
        sa.ForeignKeyConstraint(["inviter_user_id", "tenant_id"], ["users.id", "users.org_id"]),
        sa.ForeignKeyConstraint(["inviter_membership_id"], ["workspace_memberships.id"]),
        sa.UniqueConstraint(
            "id", "tenant_id", "workspace_id", name="uq_workspace_invitations_id_scope"
        ),
        sa.CheckConstraint(
            "offered_role IN ('owner','admin','member','auditor')",
            name="ck_workspace_invitations_role",
        ),
        sa.CheckConstraint(
            "state IN ('pending','accepted','revoked','expired')",
            name="ck_workspace_invitations_state",
        ),
        sa.CheckConstraint(
            "inviter_authorization_version >= 1", name="ck_workspace_invitations_inviter_version"
        ),
        sa.CheckConstraint("policy_version >= 1", name="ck_workspace_invitations_policy_version"),
        sa.CheckConstraint(
            "verifier_algorithm = 'sha256' AND verifier_algorithm_version = 1 "
            "AND length(verifier_digest) = 64",
            name="ck_workspace_invitations_verifier",
        ),
        sa.CheckConstraint(
            "expires_at > created_at", name="ck_workspace_invitations_positive_expiry"
        ),
        sa.CheckConstraint(
            "(state = 'accepted' AND consumed_at IS NOT NULL AND consumed_at >= created_at "
            "AND consumed_at < expires_at) OR (state <> 'accepted' AND consumed_at IS NULL)",
            name="ck_workspace_invitations_consumption",
        ),
    )
    op.create_index(
        "ix_workspace_invitations_scope",
        "workspace_invitations",
        ["tenant_id", "workspace_id", "state"],
    )

    op.create_table(
        "workspace_authority_events",
        sa.Column("id", sa.String(128), primary_key=True),
        sa.Column("event_kind", sa.String(64), nullable=False),
        sa.Column(
            "occurred_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("tenant_id", sa.String(128), nullable=False),
        sa.Column("workspace_id", sa.String(128), nullable=False),
        sa.Column("actor_user_id", sa.String(128)),
        sa.Column("subject_user_id", sa.String(128)),
        sa.Column("membership_id", sa.String(128)),
        sa.Column("invitation_id", sa.String(128)),
        sa.Column("authorization_version", sa.Integer(), nullable=False),
        sa.Column("workspace_epoch", sa.Integer(), nullable=False),
        sa.Column("correlation_ref", sa.String(128), nullable=False),
        sa.ForeignKeyConstraint(
            ["workspace_id", "tenant_id"], ["workspaces.id", "workspaces.tenant_id"]
        ),
        sa.ForeignKeyConstraint(["actor_user_id", "tenant_id"], ["users.id", "users.org_id"]),
        sa.ForeignKeyConstraint(["subject_user_id", "tenant_id"], ["users.id", "users.org_id"]),
        sa.ForeignKeyConstraint(
            ["membership_id", "tenant_id", "workspace_id"],
            [
                "workspace_memberships.id",
                "workspace_memberships.tenant_id",
                "workspace_memberships.workspace_id",
            ],
        ),
        sa.ForeignKeyConstraint(
            ["invitation_id", "tenant_id", "workspace_id"],
            [
                "workspace_invitations.id",
                "workspace_invitations.tenant_id",
                "workspace_invitations.workspace_id",
            ],
        ),
        sa.UniqueConstraint(
            "id", "tenant_id", "workspace_id", name="uq_workspace_authority_events_id_scope"
        ),
        sa.CheckConstraint(
            "authorization_version >= 1", name="ck_workspace_authority_events_auth_version"
        ),
        sa.CheckConstraint("workspace_epoch >= 1", name="ck_workspace_authority_events_epoch"),
    )
    op.create_index(
        "ix_workspace_authority_events_scope_time",
        "workspace_authority_events",
        ["tenant_id", "workspace_id", "occurred_at"],
    )

    op.create_table(
        "workspace_outbox",
        sa.Column("id", sa.String(128), primary_key=True),
        sa.Column("event_id", sa.String(128), nullable=False, unique=True),
        sa.Column("topic", sa.String(64), nullable=False, server_default="workspace.authority.v1"),
        sa.Column("tenant_id", sa.String(128), nullable=False),
        sa.Column("workspace_id", sa.String(128), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("attempt_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("published_at", sa.DateTime(timezone=True)),
        sa.ForeignKeyConstraint(
            ["workspace_id", "tenant_id"], ["workspaces.id", "workspaces.tenant_id"]
        ),
        sa.ForeignKeyConstraint(
            ["event_id", "tenant_id", "workspace_id"],
            [
                "workspace_authority_events.id",
                "workspace_authority_events.tenant_id",
                "workspace_authority_events.workspace_id",
            ],
        ),
        sa.CheckConstraint("topic = 'workspace.authority.v1'", name="ck_workspace_outbox_topic"),
        sa.CheckConstraint("attempt_count >= 0", name="ck_workspace_outbox_attempt_count"),
    )
    op.create_index(
        "ix_workspace_outbox_unpublished", "workspace_outbox", ["published_at", "created_at"]
    )

    if op.get_bind().dialect.name == "postgresql":
        _install_postgresql_guards(op)


def _install_postgresql_guards(operations: Operations) -> None:
    operations.execute(
        """
        CREATE FUNCTION organization_workspace_eligibility_guard() RETURNS trigger
        LANGUAGE plpgsql SET search_path = pg_catalog AS $$
        DECLARE eligible integer;
        BEGIN
          IF NEW.kind <> 'organization' THEN RETURN NEW; END IF;
          SELECT count(*) INTO eligible
            FROM public.organization_workspace_authorities
           WHERE tenant_id = NEW.tenant_id AND organization_id = NEW.organization_id
             AND state = 'verified_active' AND security_posture_satisfied = true
             AND reconciliation_state = 'satisfied' AND verification_valid_until > CURRENT_TIMESTAMP;
          IF eligible <> 1 THEN
            RAISE EXCEPTION 'organization workspace authority is not currently eligible';
          END IF;
          RETURN NEW;
        END $$
        """
    )
    operations.execute(
        "CREATE TRIGGER trg_organization_workspace_eligibility BEFORE INSERT OR UPDATE "
        "ON workspaces FOR EACH ROW EXECUTE FUNCTION organization_workspace_eligibility_guard()"
    )
    operations.execute(
        """
        CREATE FUNCTION workspace_membership_invariant_guard() RETURNS trigger
        LANGUAGE plpgsql SET search_path = pg_catalog AS $$
        DECLARE w_kind text; w_owner text; w_creator text; remaining integer; grantor_role text;
        BEGIN
          IF TG_OP = 'DELETE' THEN
            RAISE EXCEPTION 'workspace membership history is retained';
          END IF;
          SELECT kind, private_owner_user_id, created_by_user_id INTO w_kind, w_owner, w_creator
            FROM public.workspaces WHERE id = NEW.workspace_id AND tenant_id = NEW.tenant_id
            FOR UPDATE;
          IF w_kind = 'private' AND
             (NEW.user_id <> w_owner OR NEW.role <> 'owner' OR NEW.state <> 'active') THEN
            RAISE EXCEPTION 'private workspace accepts only its active owner membership';
          END IF;
          IF TG_OP = 'INSERT' AND w_kind = 'organization' THEN
            SELECT role INTO grantor_role FROM public.workspace_memberships
             WHERE workspace_id = NEW.workspace_id AND tenant_id = NEW.tenant_id
               AND user_id = NEW.granted_by_user_id AND state = 'active';
            IF grantor_role IS NULL THEN
              IF NOT (NEW.role = 'owner' AND NEW.user_id = w_creator
                      AND NEW.granted_by_user_id = w_creator
                      AND NOT EXISTS (SELECT 1 FROM public.workspace_memberships
                                      WHERE workspace_id = NEW.workspace_id
                                        AND tenant_id = NEW.tenant_id)) THEN
                RAISE EXCEPTION 'organization membership requires an active grantor';
              END IF;
            ELSIF grantor_role NOT IN ('owner','admin') OR
                  (grantor_role = 'admin' AND NEW.role = 'owner') THEN
              RAISE EXCEPTION 'organization membership grant exceeds grantor authority';
            END IF;
          END IF;
          IF TG_OP = 'UPDATE' AND w_kind = 'organization' AND
             OLD.state = 'active' AND OLD.role = 'owner' AND
             (NEW.state <> 'active' OR NEW.role <> 'owner') THEN
            SELECT count(*) INTO remaining FROM public.workspace_memberships
             WHERE workspace_id = OLD.workspace_id AND tenant_id = OLD.tenant_id
               AND state = 'active' AND role = 'owner' AND id <> OLD.id;
            IF remaining = 0 THEN RAISE EXCEPTION 'organization workspace must retain an owner'; END IF;
          END IF;
          RETURN NEW;
        END $$
        """
    )
    operations.execute(
        "CREATE TRIGGER trg_workspace_membership_invariants BEFORE INSERT OR UPDATE OR DELETE "
        "ON workspace_memberships FOR EACH ROW EXECUTE FUNCTION workspace_membership_invariant_guard()"
    )
    operations.execute(
        """
        CREATE FUNCTION workspace_invitation_private_guard() RETURNS trigger
        LANGUAGE plpgsql SET search_path = pg_catalog AS $$
        DECLARE w_kind text; inviter_matches integer; inviter_role text;
        BEGIN
          SELECT kind INTO w_kind FROM public.workspaces
           WHERE id = NEW.workspace_id AND tenant_id = NEW.tenant_id;
          IF w_kind = 'private' THEN RAISE EXCEPTION 'private workspace cannot be invited into'; END IF;
          IF NEW.expires_at > NEW.created_at + interval '72 hours' THEN
            RAISE EXCEPTION 'workspace invitation exceeds 72 hour maximum';
          END IF;
          IF NEW.verifier_digest !~ '^[0-9a-f]{64}$' THEN
            RAISE EXCEPTION 'workspace invitation verifier digest is invalid';
          END IF;
          SELECT count(*), min(role) INTO inviter_matches, inviter_role
           FROM public.workspace_memberships
           WHERE id = NEW.inviter_membership_id AND tenant_id = NEW.tenant_id
             AND workspace_id = NEW.workspace_id AND user_id = NEW.inviter_user_id
             AND state = 'active' AND authorization_version = NEW.inviter_authorization_version;
          IF inviter_matches <> 1 THEN
            RAISE EXCEPTION 'workspace invitation inviter authority is stale or mismatched';
          END IF;
          IF inviter_role NOT IN ('owner','admin') OR
             (inviter_role = 'admin' AND NEW.offered_role = 'owner') THEN
            RAISE EXCEPTION 'workspace invitation exceeds inviter authority';
          END IF;
          RETURN NEW;
        END $$
        """
    )
    operations.execute(
        "CREATE TRIGGER trg_workspace_invitation_private BEFORE INSERT OR UPDATE "
        "ON workspace_invitations FOR EACH ROW EXECUTE FUNCTION workspace_invitation_private_guard()"
    )
    operations.execute(
        """
        CREATE FUNCTION workspace_authority_event_immutable() RETURNS trigger
        LANGUAGE plpgsql SET search_path = pg_catalog AS $$
        BEGIN RAISE EXCEPTION 'workspace authority events are append-only'; END $$
        """
    )
    operations.execute(
        "CREATE TRIGGER trg_workspace_authority_event_immutable BEFORE UPDATE OR DELETE "
        "ON workspace_authority_events FOR EACH ROW EXECUTE FUNCTION workspace_authority_event_immutable()"
    )


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.execute(
            "DROP TRIGGER IF EXISTS trg_workspace_authority_event_immutable ON workspace_authority_events"
        )
        op.execute("DROP FUNCTION IF EXISTS workspace_authority_event_immutable()")
        op.execute(
            "DROP TRIGGER IF EXISTS trg_workspace_invitation_private ON workspace_invitations"
        )
        op.execute("DROP FUNCTION IF EXISTS workspace_invitation_private_guard()")
        op.execute("DROP TRIGGER IF EXISTS trg_organization_workspace_eligibility ON workspaces")
        op.execute("DROP FUNCTION IF EXISTS organization_workspace_eligibility_guard()")
        op.execute(
            "DROP TRIGGER IF EXISTS trg_workspace_membership_invariants ON workspace_memberships"
        )
        op.execute("DROP FUNCTION IF EXISTS workspace_membership_invariant_guard()")
    op.drop_table("workspace_outbox")
    op.drop_table("workspace_authority_events")
    op.drop_table("workspace_invitations")
    op.drop_table("workspace_memberships")
    op.drop_table("workspaces")
    op.drop_table("organization_workspace_authorities")
    with op.batch_alter_table("users") as batch:
        batch.drop_constraint("uq_users_id_org_id", type_="unique")
