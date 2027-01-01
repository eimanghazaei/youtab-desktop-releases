"""Install canonical effect-intent admission and one-time approval evidence.

Revision ID: 0080_effect_intent_admission
Revises: 0079_effect_dispatch_fencing
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0080_effect_intent_admission"
down_revision = "0079_effect_dispatch_fencing"
branch_labels = None
depends_on = None

_SHA256 = r"^[0-9a-f]{64}$"


def _immutable(table: str) -> None:
    op.execute(
        sa.text(f"""
        CREATE FUNCTION reject_{table}_mutation() RETURNS trigger AS $$
        BEGIN
            RAISE EXCEPTION '{table} is retained immutable evidence';
        END;
        $$ LANGUAGE plpgsql;
        CREATE TRIGGER trg_{table}_immutable
        BEFORE UPDATE OR DELETE ON {table}
        FOR EACH ROW EXECUTE FUNCTION reject_{table}_mutation();
        """)
    )


def upgrade() -> None:
    retained = int(
        op.get_bind().execute(sa.text("SELECT count(*) FROM effect_intents")).scalar_one()
    )
    if retained:
        raise RuntimeError(
            "0080 upgrade refused: legacy effect intents cannot be backfilled as canonical authority"
        )

    op.create_table(
        "effect_authority_fences",
        sa.Column("tenant_id", sa.String(64), primary_key=True),
        sa.Column("authority_kind", sa.String(32), primary_key=True),
        sa.Column("authority_key", sa.String(128), primary_key=True),
        sa.Column("current_epoch", sa.String(128), nullable=False),
        sa.Column("record_digest", sa.String(64), nullable=False),
        sa.Column("fence_version", sa.Integer(), nullable=False),
        sa.Column("revoked", sa.Boolean(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "authority_kind IN ('proposal','operation','resource','credential',"
            "'delegation','policy','reviewer','machine')",
            name="ck_effect_authority_fence_kind",
        ),
        sa.CheckConstraint("fence_version >= 1", name="ck_effect_authority_fence_version"),
        sa.CheckConstraint(
            "current_epoch <> 'legacy-unversioned'",
            name="ck_effect_authority_fence_epoch",
        ),
        sa.CheckConstraint(f"record_digest ~ '{_SHA256}'", name="ck_effect_authority_fence_digest"),
    )
    op.create_index(
        "ix_effect_authority_fence_tenant_revoked",
        "effect_authority_fences",
        ["tenant_id", "revoked", "authority_kind"],
    )
    op.execute(
        sa.text("""
        CREATE FUNCTION guard_effect_authority_fence_mutation() RETURNS trigger AS $$
        BEGIN
            IF TG_OP = 'DELETE' THEN
                RAISE EXCEPTION 'effect authority fences are retained';
            END IF;
            IF (NEW.tenant_id, NEW.authority_kind, NEW.authority_key)
               IS DISTINCT FROM (OLD.tenant_id, OLD.authority_kind, OLD.authority_key)
            THEN
                RAISE EXCEPTION 'effect authority fence identity is immutable';
            END IF;
            IF NEW.fence_version <> OLD.fence_version + 1
               OR NEW.updated_at <= OLD.updated_at
            THEN
                RAISE EXCEPTION 'effect authority fence updates must advance monotonically';
            END IF;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
        CREATE TRIGGER trg_effect_authority_fence_guard
        BEFORE UPDATE OR DELETE ON effect_authority_fences
        FOR EACH ROW EXECUTE FUNCTION guard_effect_authority_fence_mutation();
        """)
    )

    op.create_table(
        "effect_approval_requests",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("principal_user_id", sa.String(64), nullable=False),
        sa.Column("proposal_id", sa.String(128), nullable=False),
        sa.Column("intent_id", sa.String(64), nullable=False),
        sa.Column("authorization_kind", sa.String(32), nullable=False),
        sa.Column("intent_digest", sa.String(64), nullable=False),
        sa.Column("policy_epoch", sa.String(128), nullable=False),
        sa.Column("delegation_authority_epoch", sa.String(128), nullable=False),
        sa.Column("reviewer_authority_epoch", sa.String(128), nullable=False),
        sa.Column("machine_authority_id", sa.String(128), nullable=False),
        sa.Column("machine_authority_version", sa.String(64), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("reviewer_role_ids", sa.JSON(), nullable=False),
        sa.Column("reviewer_user_ids", sa.JSON(), nullable=False),
        sa.Column("draft_payload", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("id", "tenant_id", name="uq_effect_approval_request_tenant"),
        sa.UniqueConstraint("tenant_id", "proposal_id", name="uq_effect_approval_request_proposal"),
        sa.UniqueConstraint(
            "id",
            "tenant_id",
            "intent_id",
            "authorization_kind",
            "intent_digest",
            "policy_epoch",
            "delegation_authority_epoch",
            "reviewer_authority_epoch",
            "machine_authority_id",
            "machine_authority_version",
            "expires_at",
            name="uq_effect_approval_request_authority",
        ),
        sa.ForeignKeyConstraint(
            ["principal_user_id", "tenant_id"],
            ["users.id", "users.org_id"],
            name="fk_effect_approval_request_principal_tenant",
            ondelete="RESTRICT",
        ),
        sa.CheckConstraint(
            "policy_epoch <> 'legacy-unversioned'", name="ck_effect_approval_request_policy_epoch"
        ),
        sa.CheckConstraint(
            "delegation_authority_epoch <> 'legacy-unversioned'",
            name="ck_effect_approval_request_authority_epoch",
        ),
        sa.CheckConstraint(
            "(authorization_kind = 'human_review' "
            "AND reviewer_authority_epoch <> 'not-applicable' "
            "AND machine_authority_id = 'not-applicable' "
            "AND machine_authority_version = 'not-applicable') OR "
            "(authorization_kind = 'machine_policy' "
            "AND reviewer_authority_epoch = 'not-applicable' "
            "AND machine_authority_id <> 'not-applicable' "
            "AND machine_authority_version <> 'not-applicable')",
            name="ck_effect_approval_request_authorization_shape",
        ),
        sa.CheckConstraint(
            f"intent_digest ~ '{_SHA256}'", name="ck_effect_approval_request_digest"
        ),
    )
    op.create_index(
        "ix_effect_approval_request_tenant_created",
        "effect_approval_requests",
        ["tenant_id", "created_at"],
    )

    op.create_table(
        "effect_approval_consumptions",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("approval_request_id", sa.String(64), nullable=False),
        sa.Column("intent_id", sa.String(64), nullable=False),
        sa.Column("authorization_kind", sa.String(32), nullable=False),
        sa.Column("authorization_actor_id", sa.String(128), nullable=False),
        sa.Column("reviewer_user_id", sa.String(64), nullable=True),
        sa.Column("reviewer_role_id", sa.String(64), nullable=True),
        sa.Column("decision", sa.String(24), nullable=False),
        sa.Column("intent_digest", sa.String(64), nullable=False),
        sa.Column("policy_epoch", sa.String(128), nullable=False),
        sa.Column("delegation_authority_epoch", sa.String(128), nullable=False),
        sa.Column("reviewer_authority_epoch", sa.String(128), nullable=False),
        sa.Column("machine_authority_id", sa.String(128), nullable=False),
        sa.Column("machine_authority_version", sa.String(64), nullable=False),
        sa.Column("approval_expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("consumed_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("approval_request_id", name="uq_effect_approval_consumption_once"),
        sa.UniqueConstraint(
            "id",
            "tenant_id",
            "approval_request_id",
            "intent_id",
            "authorization_kind",
            "authorization_actor_id",
            "intent_digest",
            "policy_epoch",
            "delegation_authority_epoch",
            "reviewer_authority_epoch",
            "machine_authority_id",
            "machine_authority_version",
            "approval_expires_at",
            name="uq_effect_approval_consumption_authority",
        ),
        sa.ForeignKeyConstraint(
            [
                "approval_request_id",
                "tenant_id",
                "intent_id",
                "authorization_kind",
                "intent_digest",
                "policy_epoch",
                "delegation_authority_epoch",
                "reviewer_authority_epoch",
                "machine_authority_id",
                "machine_authority_version",
                "approval_expires_at",
            ],
            [
                "effect_approval_requests.id",
                "effect_approval_requests.tenant_id",
                "effect_approval_requests.intent_id",
                "effect_approval_requests.authorization_kind",
                "effect_approval_requests.intent_digest",
                "effect_approval_requests.policy_epoch",
                "effect_approval_requests.delegation_authority_epoch",
                "effect_approval_requests.reviewer_authority_epoch",
                "effect_approval_requests.machine_authority_id",
                "effect_approval_requests.machine_authority_version",
                "effect_approval_requests.expires_at",
            ],
            name="fk_effect_approval_consumption_exact_request",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["reviewer_user_id", "tenant_id"],
            ["users.id", "users.org_id"],
            name="fk_effect_approval_consumption_reviewer_tenant",
            ondelete="RESTRICT",
        ),
        sa.CheckConstraint(
            "(authorization_kind = 'human_review' AND decision = 'approved' "
            "AND reviewer_user_id IS NOT NULL AND reviewer_role_id IS NOT NULL "
            "AND authorization_actor_id = reviewer_user_id "
            "AND reviewer_authority_epoch <> 'not-applicable' "
            "AND machine_authority_id = 'not-applicable' "
            "AND machine_authority_version = 'not-applicable') OR "
            "(authorization_kind = 'machine_policy' AND decision = 'machine_authorized' "
            "AND reviewer_user_id IS NULL AND reviewer_role_id IS NULL "
            "AND authorization_actor_id = machine_authority_id "
            "AND reviewer_authority_epoch = 'not-applicable' "
            "AND machine_authority_id <> 'not-applicable' "
            "AND machine_authority_version <> 'not-applicable')",
            name="ck_effect_approval_consumption_authorization_shape",
        ),
        sa.CheckConstraint(
            "policy_epoch <> 'legacy-unversioned'",
            name="ck_effect_approval_consumption_policy_epoch",
        ),
        sa.CheckConstraint(
            "delegation_authority_epoch <> 'legacy-unversioned'",
            name="ck_effect_approval_consumption_authority_epoch",
        ),
        sa.CheckConstraint(
            f"intent_digest ~ '{_SHA256}'", name="ck_effect_approval_consumption_digest"
        ),
    )

    op.add_column("effect_intents", sa.Column("operation_key", sa.String(128), nullable=False))
    op.add_column("effect_intents", sa.Column("operation_version", sa.String(64), nullable=False))
    op.add_column("effect_intents", sa.Column("resource_version", sa.String(64), nullable=False))
    op.add_column("effect_intents", sa.Column("credential_version", sa.String(64), nullable=False))
    op.alter_column(
        "effect_intents", "authority_epoch", new_column_name="delegation_authority_epoch"
    )
    op.alter_column(
        "effect_intents",
        "approval_authority_epoch",
        new_column_name="approval_delegation_authority_epoch",
    )
    op.add_column(
        "effect_intents",
        sa.Column("approval_reviewer_authority_epoch", sa.String(128), nullable=True),
    )
    op.add_column("effect_intents", sa.Column("authorization_kind", sa.String(32), nullable=True))
    op.add_column(
        "effect_intents", sa.Column("authorization_actor_id", sa.String(128), nullable=True)
    )
    op.add_column(
        "effect_intents", sa.Column("machine_authority_id", sa.String(128), nullable=True)
    )
    op.add_column(
        "effect_intents", sa.Column("machine_authority_version", sa.String(64), nullable=True)
    )
    op.add_column("effect_intents", sa.Column("approval_request_id", sa.String(64), nullable=True))
    op.add_column(
        "effect_intents", sa.Column("approval_consumption_id", sa.String(64), nullable=True)
    )
    op.drop_constraint("fk_effect_intent_exact_approval", "effect_intents", type_="foreignkey")
    op.drop_index("ux_effect_intent_approval_once", table_name="effect_intents")
    op.create_unique_constraint(
        "uq_effect_intent_consumption_once", "effect_intents", ["approval_consumption_id"]
    )
    op.drop_constraint("ck_effect_intent_approval_shape", "effect_intents", type_="check")
    op.create_check_constraint(
        "ck_effect_intent_approval_shape",
        "effect_intents",
        "approval_required = true AND approval_checkpoint_id IS NULL "
        "AND approval_decision_id IS NULL AND approval_decision_kind IS NULL "
        "AND approval_request_id IS NOT NULL AND approval_consumption_id IS NOT NULL "
        "AND approval_effect_digest = intent_digest "
        "AND approval_policy_epoch = policy_epoch "
        "AND approval_delegation_authority_epoch = delegation_authority_epoch "
        "AND approval_reviewer_authority_epoch IS NOT NULL "
        "AND authorization_kind IN ('human_review','machine_policy') "
        "AND authorization_actor_id IS NOT NULL "
        "AND machine_authority_id IS NOT NULL AND machine_authority_version IS NOT NULL "
        "AND approval_expires_at IS NOT NULL AND approval_expires_at > created_at "
        "AND ((authorization_kind = 'human_review' "
        "AND approval_reviewer_user_id IS NOT NULL "
        "AND approval_reviewer_user_id <> principal_user_id "
        "AND authorization_actor_id = approval_reviewer_user_id "
        "AND approval_reviewer_authority_epoch <> 'not-applicable' "
        "AND machine_authority_id = 'not-applicable' "
        "AND machine_authority_version = 'not-applicable') OR "
        "(authorization_kind = 'machine_policy' "
        "AND approval_reviewer_user_id IS NULL "
        "AND authorization_actor_id = machine_authority_id "
        "AND approval_reviewer_authority_epoch = 'not-applicable' "
        "AND machine_authority_id <> 'not-applicable' "
        "AND machine_authority_version <> 'not-applicable'))",
    )
    op.drop_constraint("ck_effect_intent_high_risk_approval", "effect_intents", type_="check")
    op.drop_constraint("ck_effect_intent_irreversible_approval", "effect_intents", type_="check")
    op.create_check_constraint(
        "ck_effect_intent_high_risk_approval",
        "effect_intents",
        "risk NOT IN ('high','critical') OR authorization_kind = 'human_review'",
    )
    op.create_check_constraint(
        "ck_effect_intent_irreversible_approval",
        "effect_intents",
        "reversibility <> 'irreversible' OR authorization_kind = 'human_review'",
    )
    op.create_foreign_key(
        "fk_effect_intent_canonical_approval",
        "effect_intents",
        "effect_approval_consumptions",
        [
            "approval_consumption_id",
            "tenant_id",
            "approval_request_id",
            "id",
            "approval_effect_digest",
            "approval_policy_epoch",
            "approval_delegation_authority_epoch",
            "approval_reviewer_authority_epoch",
            "authorization_kind",
            "authorization_actor_id",
            "machine_authority_id",
            "machine_authority_version",
            "approval_expires_at",
        ],
        [
            "id",
            "tenant_id",
            "approval_request_id",
            "intent_id",
            "intent_digest",
            "policy_epoch",
            "delegation_authority_epoch",
            "reviewer_authority_epoch",
            "authorization_kind",
            "authorization_actor_id",
            "machine_authority_id",
            "machine_authority_version",
            "approval_expires_at",
        ],
        ondelete="RESTRICT",
    )
    _immutable("effect_approval_requests")
    _immutable("effect_approval_consumptions")


def downgrade() -> None:
    retained = int(
        op.get_bind()
        .execute(
            sa.text(
                "SELECT (SELECT count(*) FROM effect_approval_requests) + "
                "(SELECT count(*) FROM effect_approval_consumptions) + "
                "(SELECT count(*) FROM effect_intents) + "
                "(SELECT count(*) FROM effect_authority_fences)"
            )
        )
        .scalar_one()
    )
    if retained:
        raise RuntimeError(
            "0080 downgrade refused: canonical approval or intent evidence must be retained"
        )
    op.execute(
        sa.text(
            "DROP TRIGGER IF EXISTS trg_effect_approval_consumptions_immutable ON effect_approval_consumptions; "
            "DROP FUNCTION IF EXISTS reject_effect_approval_consumptions_mutation(); "
            "DROP TRIGGER IF EXISTS trg_effect_approval_requests_immutable ON effect_approval_requests; "
            "DROP FUNCTION IF EXISTS reject_effect_approval_requests_mutation(); "
            "DROP TRIGGER IF EXISTS trg_effect_authority_fence_guard ON effect_authority_fences; "
            "DROP FUNCTION IF EXISTS guard_effect_authority_fence_mutation();"
        )
    )
    op.drop_constraint("fk_effect_intent_canonical_approval", "effect_intents", type_="foreignkey")
    op.drop_constraint("uq_effect_intent_consumption_once", "effect_intents", type_="unique")
    op.drop_constraint("ck_effect_intent_approval_shape", "effect_intents", type_="check")
    op.drop_constraint("ck_effect_intent_high_risk_approval", "effect_intents", type_="check")
    op.drop_constraint("ck_effect_intent_irreversible_approval", "effect_intents", type_="check")
    op.alter_column(
        "effect_intents",
        "approval_delegation_authority_epoch",
        new_column_name="approval_authority_epoch",
    )
    op.alter_column(
        "effect_intents", "delegation_authority_epoch", new_column_name="authority_epoch"
    )
    op.create_check_constraint(
        "ck_effect_intent_approval_shape",
        "effect_intents",
        "(approval_required = false AND approval_checkpoint_id IS NULL "
        "AND approval_decision_id IS NULL AND approval_decision_kind IS NULL "
        "AND approval_reviewer_user_id IS NULL AND approval_effect_digest IS NULL "
        "AND approval_policy_epoch IS NULL AND approval_authority_epoch IS NULL "
        "AND approval_expires_at IS NULL) OR "
        "(approval_required = true AND approval_checkpoint_id IS NOT NULL "
        "AND approval_decision_id IS NOT NULL AND approval_decision_kind = 'approved' "
        "AND approval_reviewer_user_id IS NOT NULL "
        "AND approval_reviewer_user_id <> principal_user_id "
        "AND approval_effect_digest = intent_digest "
        "AND approval_policy_epoch = policy_epoch "
        "AND approval_authority_epoch = authority_epoch "
        "AND approval_expires_at IS NOT NULL AND approval_expires_at > created_at)",
    )
    op.create_foreign_key(
        "fk_effect_intent_exact_approval",
        "effect_intents",
        "approval_decision",
        [
            "approval_decision_id",
            "tenant_id",
            "approval_checkpoint_id",
            "approval_decision_kind",
            "approval_reviewer_user_id",
            "approval_effect_digest",
            "approval_policy_epoch",
            "approval_authority_epoch",
            "approval_expires_at",
        ],
        [
            "decision_id",
            "tenant_id",
            "checkpoint_id",
            "decision",
            "decided_by_user_id",
            "effect_digest",
            "policy_epoch",
            "authority_epoch",
            "approval_expires_at",
        ],
        ondelete="RESTRICT",
    )
    op.create_index(
        "ux_effect_intent_approval_once",
        "effect_intents",
        ["approval_decision_id"],
        unique=True,
        postgresql_where=sa.text("approval_decision_id IS NOT NULL"),
    )
    op.create_check_constraint(
        "ck_effect_intent_high_risk_approval",
        "effect_intents",
        "risk NOT IN ('high','critical') OR approval_required = true",
    )
    op.create_check_constraint(
        "ck_effect_intent_irreversible_approval",
        "effect_intents",
        "reversibility <> 'irreversible' OR approval_required = true",
    )
    op.drop_column("effect_intents", "approval_consumption_id")
    op.drop_column("effect_intents", "approval_request_id")
    op.drop_column("effect_intents", "machine_authority_version")
    op.drop_column("effect_intents", "machine_authority_id")
    op.drop_column("effect_intents", "authorization_actor_id")
    op.drop_column("effect_intents", "authorization_kind")
    op.drop_column("effect_intents", "approval_reviewer_authority_epoch")
    op.drop_column("effect_intents", "credential_version")
    op.drop_column("effect_intents", "resource_version")
    op.drop_column("effect_intents", "operation_version")
    op.drop_column("effect_intents", "operation_key")
    op.drop_table("effect_approval_consumptions")
    op.drop_table("effect_approval_requests")
    op.drop_index("ix_effect_authority_fence_tenant_revoked", table_name="effect_authority_fences")
    op.drop_table("effect_authority_fences")
