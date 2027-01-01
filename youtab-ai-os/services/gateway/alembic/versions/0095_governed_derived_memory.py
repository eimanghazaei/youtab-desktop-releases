"""Expand semantic/procedural Memory for governed recall and resumable backfill.

Revision ID: 0095_governed_derived_memory
Revises: 0094_reflection_grant_consumption
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0095_governed_derived_memory"
down_revision = "0094_reflection_grant_consumption"
branch_labels = None
depends_on = None

_KINDS = ("semantic", "procedural")


def _expand(table: str) -> None:
    op.add_column(table, sa.Column("user_id", sa.String(), nullable=True))
    op.add_column(table, sa.Column("agent_id", sa.String(), nullable=True))
    op.add_column(table, sa.Column("workspace_id", sa.String(128), nullable=True))
    op.add_column(table, sa.Column("authority_decision_id", sa.String(64), nullable=True))
    op.add_column(
        table,
        sa.Column("governance_state", sa.String(24), nullable=False, server_default="unresolved"),
    )
    op.add_column(
        table,
        sa.Column("memory_lifecycle_state", sa.String(16), nullable=False, server_default="active"),
    )
    op.add_column(table, sa.Column("forgotten_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column(table, sa.Column("tombstone_id", sa.String(), nullable=True))
    op.add_column(table, sa.Column("content_erased_at", sa.DateTime(timezone=True), nullable=True))
    op.create_check_constraint(
        f"ck_{table}_governance_state",
        table,
        "governance_state IN ('unresolved', 'admitted', 'quarantined')",
    )
    op.create_check_constraint(
        f"ck_{table}_lifecycle_state",
        table,
        "memory_lifecycle_state IN ('active', 'archived', 'forgotten')",
    )
    op.create_check_constraint(
        f"ck_{table}_tombstone_shape",
        table,
        "(memory_lifecycle_state = 'forgotten' AND forgotten_at IS NOT NULL "
        "AND tombstone_id IS NOT NULL AND content_erased_at IS NOT NULL) OR "
        "(memory_lifecycle_state <> 'forgotten' AND forgotten_at IS NULL "
        "AND tombstone_id IS NULL AND content_erased_at IS NULL)",
    )
    op.create_index(
        f"ix_{table}_governed_recall",
        table,
        ["tenant_id", "user_id", "governance_state", "created_at"],
    )
    for column in ("user_id", "agent_id", "workspace_id", "authority_decision_id"):
        op.create_index(f"ix_{table}_{column}", table, [column])


def upgrade() -> None:
    for kind in _KINDS:
        _expand(f"memory_{kind}")
    op.add_column(
        "memory_procedural", sa.Column("sources", sa.JSON(), nullable=False, server_default="[]")
    )
    op.add_column("memory_procedural", sa.Column("superseded_by", sa.String(), nullable=True))
    op.drop_index("ix_memory_procedural_tenant_name", table_name="memory_procedural")
    op.create_index(
        "ix_memory_procedural_tenant_name",
        "memory_procedural",
        ["tenant_id", "user_id", "agent_id", "workspace_id", "name", "version"],
        unique=True,
        postgresql_nulls_not_distinct=True,
    )
    op.drop_constraint("uq_consolidation_cursor_job", "memory_consolidation_cursor", type_="unique")
    for column, length in (("user_id", None), ("workspace_id", 128), ("authority_decision_id", 64)):
        op.add_column(
            "memory_consolidation_cursor",
            sa.Column(column, sa.String(length), nullable=False, server_default=""),
        )
    op.create_unique_constraint(
        "uq_consolidation_cursor_job",
        "memory_consolidation_cursor",
        ["tenant_id", "user_id", "workspace_id", "authority_decision_id", "job_name"],
    )
    op.create_table(
        "memory_graph_projection",
        sa.Column("tenant_id", sa.String(), primary_key=True),
        sa.Column("user_id", sa.String(), primary_key=True),
        sa.Column("workspace_id", sa.String(128), primary_key=True),
        sa.Column("authority_decision_id", sa.String(64), nullable=False),
        sa.Column("memory_kind", sa.String(24), primary_key=True),
        sa.Column("memory_id", sa.String(), primary_key=True),
        sa.Column("lifecycle_state", sa.String(16), nullable=False),
        sa.Column("tombstone_id", sa.String(), nullable=True),
        sa.Column("provenance_source_ids", sa.JSON(), nullable=False, server_default="[]"),
        sa.Column(
            "projected_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_table(
        "memory_legacy_backfill_state",
        sa.Column("job_name", sa.String(96), primary_key=True),
        sa.Column("memory_kind", sa.String(24), nullable=False),
        sa.Column("last_id", sa.String(), nullable=True),
        sa.Column("scanned", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("admitted", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("unresolved", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint(
            "memory_kind IN ('semantic', 'procedural')", name="ck_memory_backfill_kind"
        ),
    )
    op.create_table(
        "memory_legacy_ownership_quarantine",
        sa.Column("memory_kind", sa.String(24), primary_key=True),
        sa.Column("memory_id", sa.String(), primary_key=True),
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("reason", sa.String(64), nullable=False),
        sa.Column("source_ids", sa.JSON(), nullable=False, server_default="[]"),
        sa.Column(
            "observed_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    def has_rows(table: str, predicate: str = "TRUE", *, columns: set[str] | None = None) -> bool:
        if not inspector.has_table(table):
            return False
        if columns is not None:
            present = {column["name"] for column in inspector.get_columns(table)}
            if not columns <= present:
                return False
        # Every identifier and predicate is a migration-owned constant. Keeping
        # each probe separate makes a schema stamped at head from current ORM
        # metadata safe to downgrade even when migration-only tables are absent,
        # while a genuinely applied 0095 still refuses any populated evidence.
        return bool(
            bind.execute(
                # Static migration-owned SQL fragments; no request or database
                # value can enter either interpolation point.
                sa.text(  # noqa: S608
                    f"SELECT EXISTS (SELECT 1 FROM {table} WHERE {predicate})"
                )
            ).scalar_one()
        )

    lifecycle_columns = {
        "governance_state",
        "memory_lifecycle_state",
        "forgotten_at",
        "tombstone_id",
        "content_erased_at",
        "user_id",
        "agent_id",
        "workspace_id",
        "authority_decision_id",
    }
    lifecycle_truth = (
        "governance_state <> 'unresolved' OR memory_lifecycle_state <> 'active' "
        "OR forgotten_at IS NOT NULL OR tombstone_id IS NOT NULL "
        "OR content_erased_at IS NOT NULL OR user_id IS NOT NULL OR agent_id IS NOT NULL "
        "OR workspace_id IS NOT NULL OR authority_decision_id IS NOT NULL"
    )
    used = any(
        (
            has_rows("memory_legacy_backfill_state"),
            has_rows("memory_legacy_ownership_quarantine"),
            has_rows("memory_graph_projection"),
            has_rows("memory_semantic", lifecycle_truth, columns=lifecycle_columns),
            has_rows(
                "memory_procedural",
                lifecycle_truth + " OR superseded_by IS NOT NULL OR CAST(sources AS TEXT) <> '[]'",
                columns=lifecycle_columns | {"superseded_by", "sources"},
            ),
            has_rows(
                "memory_consolidation_cursor",
                "user_id <> '' OR workspace_id <> '' OR authority_decision_id <> ''",
                columns={"user_id", "workspace_id", "authority_decision_id"},
            ),
        )
    )
    if used:
        raise RuntimeError(
            "0095 downgrade refused: lifecycle, tombstone, quarantine, scope, "
            "procedural, supersession, graph, or backfill truth would be lost"
        )
    op.drop_table("memory_graph_projection")
    op.drop_table("memory_legacy_ownership_quarantine")
    op.drop_table("memory_legacy_backfill_state")
    op.drop_column("memory_procedural", "superseded_by")
    op.drop_column("memory_procedural", "sources")
    op.drop_index("ix_memory_procedural_tenant_name", table_name="memory_procedural")
    op.create_index(
        "ix_memory_procedural_tenant_name",
        "memory_procedural",
        ["tenant_id", "name", "version"],
        unique=True,
    )
    op.drop_constraint("uq_consolidation_cursor_job", "memory_consolidation_cursor", type_="unique")
    for column in ("authority_decision_id", "workspace_id", "user_id"):
        op.drop_column("memory_consolidation_cursor", column)
    op.create_unique_constraint(
        "uq_consolidation_cursor_job", "memory_consolidation_cursor", ["tenant_id", "job_name"]
    )
    for kind in reversed(_KINDS):
        table = f"memory_{kind}"
        for column in reversed(("user_id", "agent_id", "workspace_id", "authority_decision_id")):
            op.drop_index(f"ix_{table}_{column}", table_name=table)
        op.drop_index(f"ix_{table}_governed_recall", table_name=table)
        op.drop_constraint(f"ck_{table}_lifecycle_state", table_name=table, type_="check")
        op.drop_constraint(f"ck_{table}_tombstone_shape", table_name=table, type_="check")
        op.drop_constraint(f"ck_{table}_governance_state", table_name=table, type_="check")
        for column in (
            "content_erased_at",
            "tombstone_id",
            "forgotten_at",
            "memory_lifecycle_state",
            "governance_state",
            "authority_decision_id",
            "workspace_id",
            "agent_id",
            "user_id",
        ):
            op.drop_column(table, column)
