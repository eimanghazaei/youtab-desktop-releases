"""Persist immutable authority evidence for every governed Memory write.

Revision ID: 0090_memory_authority
Revises: 0089_conserved_grants
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0090_memory_authority"
down_revision = "0089_conserved_grants"
branch_labels = None
depends_on = None

_DURABLE_TABLES = ("memory_episodic", "memory_reflective", "memory_short_term")
_OPTIONAL_LINK_TABLES = ("memory_audit", "memory_outbox")


def upgrade() -> None:
    # Voice Memory authority is deliberately independent from call and
    # recording preferences. Rows are retained across revoke/expiry, and the
    # authenticated principal's user row serializes monotonic epoch issuance.
    op.create_table(
        "voice_memory_grants",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("capability", sa.String(32), nullable=False),
        sa.Column("grant_epoch", sa.Integer(), nullable=False),
        sa.Column(
            "issued_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("issued_by_user_id", sa.String(), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_by_user_id", sa.String(), nullable=True),
        sa.ForeignKeyConstraint(
            ["user_id", "tenant_id"],
            ["users.id", "users.org_id"],
            name="fk_voice_memory_grant_principal",
            ondelete="RESTRICT",
        ),
        sa.CheckConstraint(
            "capability = 'long_term_memory'",
            name="ck_voice_memory_grant_capability",
        ),
        sa.CheckConstraint("grant_epoch >= 1", name="ck_voice_memory_grant_epoch"),
        sa.CheckConstraint(
            "issued_by_user_id = user_id",
            name="ck_voice_memory_grant_self_issued",
        ),
        sa.CheckConstraint(
            "expires_at IS NULL OR expires_at > issued_at",
            name="ck_voice_memory_grant_expiry",
        ),
        sa.CheckConstraint(
            "(revoked_at IS NULL AND revoked_by_user_id IS NULL) OR "
            "(revoked_at IS NOT NULL AND revoked_by_user_id = user_id)",
            name="ck_voice_memory_grant_revocation_shape",
        ),
        sa.UniqueConstraint(
            "tenant_id",
            "user_id",
            "capability",
            "grant_epoch",
            name="uq_voice_memory_grant_epoch",
        ),
    )
    op.create_index(
        "ix_voice_memory_grants_tenant_id",
        "voice_memory_grants",
        ["tenant_id"],
    )
    op.create_index(
        "ix_voice_memory_grants_user_id",
        "voice_memory_grants",
        ["user_id"],
    )
    op.create_index(
        "ix_voice_memory_grant_principal_epoch",
        "voice_memory_grants",
        ["tenant_id", "user_id", "capability", "grant_epoch"],
    )
    op.create_index(
        "uq_voice_memory_grant_active",
        "voice_memory_grants",
        ["tenant_id", "user_id", "capability"],
        unique=True,
        postgresql_where=sa.text("revoked_at IS NULL"),
    )
    # Grant history is immutable except for its one legal state transition:
    # the exact owner may close an active row once. Runtime keeps UPDATE solely
    # for that transition; raw SQL cannot rewrite, un-revoke, or erase evidence.
    op.execute(
        """
        CREATE FUNCTION enforce_voice_memory_grant_immutability()
        RETURNS trigger
        LANGUAGE plpgsql
        AS $$
        BEGIN
            IF TG_OP = 'DELETE' THEN
                RAISE EXCEPTION 'Voice Memory grants cannot be deleted'
                    USING ERRCODE = '55000';
            END IF;

            IF OLD.revoked_at IS NULL
               AND OLD.revoked_by_user_id IS NULL
               AND NEW.revoked_at IS NOT NULL
               AND NEW.revoked_by_user_id = OLD.user_id
               AND NEW.id IS NOT DISTINCT FROM OLD.id
               AND NEW.tenant_id IS NOT DISTINCT FROM OLD.tenant_id
               AND NEW.user_id IS NOT DISTINCT FROM OLD.user_id
               AND NEW.capability IS NOT DISTINCT FROM OLD.capability
               AND NEW.grant_epoch IS NOT DISTINCT FROM OLD.grant_epoch
               AND NEW.issued_at IS NOT DISTINCT FROM OLD.issued_at
               AND NEW.expires_at IS NOT DISTINCT FROM OLD.expires_at
               AND NEW.issued_by_user_id IS NOT DISTINCT FROM OLD.issued_by_user_id THEN
                RETURN NEW;
            END IF;

            RAISE EXCEPTION 'Voice Memory grant history is immutable'
                USING ERRCODE = '55000';
        END;
        $$
        """
    )
    op.execute(
        """
        CREATE TRIGGER voice_memory_grants_immutable
        BEFORE UPDATE OR DELETE ON voice_memory_grants
        FOR EACH ROW EXECUTE FUNCTION enforce_voice_memory_grant_immutability()
        """
    )

    op.create_table(
        "memory_authority_decisions",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=True),
        sa.Column("agent_id", sa.String(), nullable=True),
        sa.Column("workspace_id", sa.String(128), nullable=True),
        sa.Column("membership_id", sa.String(128), nullable=True),
        sa.Column("membership_generation", sa.Integer(), nullable=True),
        sa.Column("workspace_authorization_version", sa.Integer(), nullable=True),
        sa.Column("workspace_epoch", sa.Integer(), nullable=True),
        sa.Column("operation", sa.String(32), nullable=False),
        sa.Column("purpose", sa.String(64), nullable=False),
        sa.Column("consent_basis", sa.String(64), nullable=False),
        sa.Column("retention_class", sa.String(64), nullable=False),
        sa.Column("retention_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("source_surface", sa.String(64), nullable=False),
        sa.Column("grant_reference", sa.String(192), nullable=True),
        sa.Column("actor_id", sa.String(128), nullable=False),
        sa.Column("correlation_id", sa.String(128), nullable=False),
        sa.Column("policy_epoch", sa.String(128), nullable=False),
        sa.Column("consent_epoch", sa.Integer(), nullable=False),
        sa.Column("decision", sa.String(32), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "decision IN ('allow','legacy_unresolved')",
            name="ck_memory_authority_decision_kind",
        ),
        sa.CheckConstraint(
            "(decision = 'allow' AND consent_epoch >= 1) OR "
            "(decision = 'legacy_unresolved' AND consent_epoch = 0)",
            name="ck_memory_authority_decision_epoch",
        ),
        sa.CheckConstraint(
            "(decision = 'allow' AND grant_reference IS NOT NULL) OR "
            "(decision = 'legacy_unresolved' AND grant_reference IS NULL)",
            name="ck_memory_authority_grant_reference",
        ),
        sa.CheckConstraint(
            "(decision = 'allow' AND purpose <> 'legacy_unresolved' "
            "AND consent_basis <> 'legacy_unresolved' "
            "AND retention_class <> 'legacy_unresolved' "
            "AND policy_epoch <> 'legacy-unresolved') OR "
            "(decision = 'legacy_unresolved' AND purpose = 'legacy_unresolved' "
            "AND consent_basis = 'legacy_unresolved' "
            "AND retention_class = 'legacy_unresolved' "
            "AND policy_epoch = 'legacy-unresolved')",
            name="ck_memory_authority_decision_domains",
        ),
        sa.CheckConstraint(
            "operation IN ('write','reflect')",
            name="ck_memory_authority_operation",
        ),
        sa.CheckConstraint(
            "purpose IN ('personal_continuity','conversation_continuity',"
            "'call_continuity','reflection','consolidation','legacy_unresolved')",
            name="ck_memory_authority_purpose",
        ),
        sa.CheckConstraint(
            "consent_basis IN ('explicit_user_action','explicit_voice_memory_grant',"
            "'authenticated_interaction','verified_call_session','inherited_source_grant',"
            "'governed_maintenance',"
            "'legacy_unresolved')",
            name="ck_memory_authority_consent_basis",
        ),
        sa.CheckConstraint(
            "retention_class IN ('user_managed','standard','session','source_bounded',"
            "'legacy_unresolved')",
            name="ck_memory_authority_retention_class",
        ),
        sa.CheckConstraint(
            "(workspace_id IS NULL AND membership_id IS NULL "
            "AND membership_generation IS NULL "
            "AND workspace_authorization_version IS NULL AND workspace_epoch IS NULL) OR "
            "(workspace_id IS NOT NULL AND membership_id IS NOT NULL "
            "AND membership_generation >= 1 "
            "AND workspace_authorization_version >= 1 AND workspace_epoch >= 1)",
            name="ck_memory_authority_workspace_shape",
        ),
        sa.UniqueConstraint("id", "tenant_id", name="uq_memory_authority_decision_scope"),
    )
    op.create_index(
        "ix_memory_authority_decisions_tenant_id",
        "memory_authority_decisions",
        ["tenant_id"],
    )
    # Keep Alembic in exact parity with the model's index=True declarations;
    # otherwise create_all and a genuinely migrated database expose different
    # query plans and ``alembic check`` correctly refuses the schema.
    for column in ("user_id", "agent_id", "workspace_id"):
        op.create_index(
            f"ix_memory_authority_decisions_{column}",
            "memory_authority_decisions",
            [column],
        )
    op.create_index(
        "ix_memory_authority_principal_purpose",
        "memory_authority_decisions",
        ["tenant_id", "user_id", "purpose", "created_at"],
    )

    # Short-term Memory predates principal columns.  Add them before authority
    # backfill so it participates in the same exact tenant/user/agent binding
    # as episodic and reflective Memory.  Existing rows are deliberately NULL,
    # preserving their unowned legacy meaning without dropping any content.
    op.add_column("memory_short_term", sa.Column("user_id", sa.String(), nullable=True))
    op.add_column("memory_short_term", sa.Column("agent_id", sa.String(), nullable=True))
    op.create_index("ix_memory_short_term_user_id", "memory_short_term", ["user_id"])
    op.create_index("ix_memory_short_term_agent_id", "memory_short_term", ["agent_id"])

    for table in (*_DURABLE_TABLES, *_OPTIONAL_LINK_TABLES):
        op.add_column(table, sa.Column("authority_decision_id", sa.String(64), nullable=True))

    _backfill_legacy_decisions()

    for table in _DURABLE_TABLES:
        op.alter_column(table, "authority_decision_id", nullable=False)

    for table in (*_DURABLE_TABLES, *_OPTIONAL_LINK_TABLES):
        op.create_index(
            f"ix_{table}_authority_decision_id",
            table,
            ["authority_decision_id"],
        )
        op.create_foreign_key(
            f"fk_{table}_authority_scope",
            table,
            "memory_authority_decisions",
            ["authority_decision_id", "tenant_id"],
            ["id", "tenant_id"],
            ondelete="RESTRICT",
        )

    # Authority evidence is an append-only admission record, not mutable
    # application state. Enforce that statement in PostgreSQL itself so raw
    # runtime DML cannot rewrite why an existing Memory row was admitted.
    op.execute(
        """
        CREATE FUNCTION refuse_memory_authority_mutation()
        RETURNS trigger
        LANGUAGE plpgsql
        AS $$
        BEGIN
            RAISE EXCEPTION 'memory authority decisions are append-only'
                USING ERRCODE = '55000';
        END;
        $$
        """
    )
    op.execute(
        """
        CREATE TRIGGER memory_authority_decisions_append_only
        BEFORE UPDATE OR DELETE ON memory_authority_decisions
        FOR EACH ROW EXECUTE FUNCTION refuse_memory_authority_mutation()
        """
    )

    # A normal composite FK does not compare nullable principal columns:
    # PostgreSQL considers a FK satisfied when any referencing column is NULL.
    # This trigger uses NULL-safe equality so a durable row can only cite the
    # exact tenant/user/agent decision admitted for it.  It also makes the
    # linkage immutable; even rebinding to another valid decision for the same
    # principal would rewrite the durable reason for admission.
    op.execute(
        """
        CREATE FUNCTION enforce_memory_authority_principal()
        RETURNS trigger
        LANGUAGE plpgsql
        AS $$
        BEGIN
            IF TG_OP = 'UPDATE'
               AND NEW.authority_decision_id IS DISTINCT FROM OLD.authority_decision_id THEN
                RAISE EXCEPTION 'durable Memory authority cannot be rebound'
                    USING ERRCODE = '55000';
            END IF;

            -- Preserve the column's native not-null contract and SQLSTATE for
            -- inserts with no decision.  Updates to NULL were already refused
            -- above as rebinding.
            IF NEW.authority_decision_id IS NULL THEN
                RETURN NEW;
            END IF;

            PERFORM 1
            FROM memory_authority_decisions AS authority
            WHERE authority.id = NEW.authority_decision_id
              AND authority.tenant_id = NEW.tenant_id
              AND authority.user_id IS NOT DISTINCT FROM NEW.user_id
              AND authority.agent_id IS NOT DISTINCT FROM NEW.agent_id;
            IF NOT FOUND THEN
                RAISE EXCEPTION 'durable Memory principal does not match authority decision'
                    USING ERRCODE = '23503';
            END IF;
            RETURN NEW;
        END;
        $$
        """
    )
    for table in _DURABLE_TABLES:
        op.execute(
            f"""
            CREATE TRIGGER {table}_authority_principal
            BEFORE INSERT OR UPDATE ON {table}
            FOR EACH ROW EXECUTE FUNCTION enforce_memory_authority_principal()
            """
        )


def _backfill_legacy_decisions() -> None:
    bind = op.get_bind()
    # 0086 deliberately left pre-existing vectors without a fabricated
    # embedding-space identity by installing these checks NOT VALID.  A later
    # UPDATE still re-checks the complete row, however, so the authority-only
    # backfill below would reject exactly those conserved legacy rows.  Remove
    # and restore the NOT VALID guards transactionally around the metadata-only
    # update.  PostgreSQL keeps the DDL and backfill in one transaction: other
    # sessions continue to see the old guards until commit, while the restored
    # guards still reject every new invalid vector afterward.
    vector_tables = ("memory_episodic", "memory_reflective")
    for table in vector_tables:
        op.execute(f"ALTER TABLE {table} DROP CONSTRAINT ck_{table}_vector_has_space")

    specs = (
        ("memory_episodic", "legacy-e-", "write", "run_id"),
        ("memory_reflective", "legacy-r-", "reflect", "id"),
        ("memory_short_term", "legacy-s-", "write", "run_id"),
    )
    for table, prefix, operation, correlation_column in specs:
        user_expr = "user_id"
        agent_expr = "agent_id"
        actor_expr = f"LEFT(COALESCE({user_expr}, {agent_expr}, 'legacy-system'), 128)"
        decision_expr = ":prefix || md5(tenant_id || ':' || id)"
        bind.execute(
            sa.text(
                f"INSERT INTO memory_authority_decisions ("
                "id, tenant_id, user_id, agent_id, operation, purpose, consent_basis, "
                "retention_class, source_surface, actor_id, correlation_id, policy_epoch, "
                "consent_epoch, decision) "
                f"SELECT {decision_expr}, tenant_id, {user_expr}, {agent_expr}, :operation, "
                "'legacy_unresolved', 'legacy_unresolved', 'legacy_unresolved', "
                f"'legacy_backfill', {actor_expr}, "
                f"LEFT(COALESCE({correlation_column}, id), 128), "
                "'legacy-unresolved', 0, 'legacy_unresolved' "
                f"FROM {table}"
            ),
            {"prefix": prefix, "operation": operation},
        )
        bind.execute(
            sa.text(
                f"UPDATE {table} SET authority_decision_id = {decision_expr} "
                "WHERE authority_decision_id IS NULL"
            ),
            {"prefix": prefix},
        )

    for table in vector_tables:
        op.execute(
            f"ALTER TABLE {table} "
            f"ADD CONSTRAINT ck_{table}_vector_has_space "
            "CHECK (embedding IS NULL OR embedding_space_id IS NOT NULL) NOT VALID"
        )

    bind.execute(
        sa.text(
            "UPDATE memory_audit AS audit SET authority_decision_id = episodic.authority_decision_id "
            "FROM memory_episodic AS episodic "
            "WHERE audit.target_kind = 'episodic' AND audit.target_id = episodic.id "
            "AND audit.tenant_id = episodic.tenant_id AND audit.authority_decision_id IS NULL"
        )
    )
    bind.execute(
        sa.text(
            "UPDATE memory_audit AS audit SET authority_decision_id = reflective.authority_decision_id "
            "FROM memory_reflective AS reflective "
            "WHERE audit.target_kind = 'reflective' AND audit.target_id = reflective.id "
            "AND audit.tenant_id = reflective.tenant_id AND audit.authority_decision_id IS NULL"
        )
    )
    bind.execute(
        sa.text(
            "UPDATE memory_outbox AS outbox SET authority_decision_id = episodic.authority_decision_id "
            "FROM memory_episodic AS episodic "
            "WHERE outbox.kind = 'episodic' AND outbox.target_id = episodic.id "
            "AND outbox.tenant_id = episodic.tenant_id AND outbox.authority_decision_id IS NULL"
        )
    )


def downgrade() -> None:
    bind = op.get_bind()
    governed = int(
        bind.execute(
            sa.text("SELECT count(*) FROM memory_authority_decisions WHERE decision = 'allow'")
        ).scalar_one()
    )
    if governed:
        raise RuntimeError("0090 downgrade refused: governed Memory authority evidence exists")
    voice_grants = int(
        bind.execute(sa.text("SELECT count(*) FROM voice_memory_grants")).scalar_one()
    )
    if voice_grants:
        raise RuntimeError("0090 downgrade refused: Voice Memory grant evidence exists")

    op.execute("DROP TRIGGER IF EXISTS voice_memory_grants_immutable ON voice_memory_grants")
    op.execute("DROP FUNCTION IF EXISTS enforce_voice_memory_grant_immutability()")
    op.drop_index("uq_voice_memory_grant_active", table_name="voice_memory_grants")
    op.drop_index(
        "ix_voice_memory_grant_principal_epoch",
        table_name="voice_memory_grants",
    )
    op.drop_index("ix_voice_memory_grants_user_id", table_name="voice_memory_grants")
    op.drop_index("ix_voice_memory_grants_tenant_id", table_name="voice_memory_grants")
    op.drop_table("voice_memory_grants")

    for table in reversed(_DURABLE_TABLES):
        # create_all + stamp builds columns but not migration-owned triggers;
        # IF EXISTS keeps that compatibility bootstrap reversible while a real
        # migrated schema still drops every trigger before its function.
        op.execute(f"DROP TRIGGER IF EXISTS {table}_authority_principal ON {table}")
    op.execute("DROP FUNCTION IF EXISTS enforce_memory_authority_principal()")

    for table in reversed((*_DURABLE_TABLES, *_OPTIONAL_LINK_TABLES)):
        op.drop_constraint(f"fk_{table}_authority_scope", table, type_="foreignkey")
        op.drop_index(f"ix_{table}_authority_decision_id", table_name=table)
        op.drop_column(table, "authority_decision_id")

    op.drop_index("ix_memory_short_term_agent_id", table_name="memory_short_term")
    op.drop_index("ix_memory_short_term_user_id", table_name="memory_short_term")
    op.drop_column("memory_short_term", "agent_id")
    op.drop_column("memory_short_term", "user_id")

    op.drop_index(
        "ix_memory_authority_principal_purpose",
        table_name="memory_authority_decisions",
    )
    op.drop_index(
        "ix_memory_authority_decisions_tenant_id",
        table_name="memory_authority_decisions",
    )
    for column in ("workspace_id", "agent_id", "user_id"):
        op.drop_index(
            f"ix_memory_authority_decisions_{column}",
            table_name="memory_authority_decisions",
        )
    op.drop_table("memory_authority_decisions")
    # ``IF EXISTS`` keeps the repository's create_all + stamp test topology
    # downgradeable: stamping records a revision without executing its body.
    op.execute("DROP FUNCTION IF EXISTS refuse_memory_authority_mutation()")
