"""ADR-0049 consolidation provenance, learning lifecycle, and lexical index.

Expand-only. Adds three tables and one index and rewrites nothing:

- ``memory_consolidation_provenance`` — one durable edge per (consolidated
  claim, source memory), so every promoted semantic fact or procedure can be
  explained and reversed. Unique on the edge, which makes a re-run idempotent.
- ``memory_consolidation_cursor`` — the durable resume point per job per tenant.
- ``memory_learning_stage`` — the append-only learning-lifecycle stage trail.
- a GIN ``to_tsvector`` index on ``memory_episodic.content`` for the hybrid
  retrieval lexical channel. PostgreSQL only; the channel is correct without it,
  so it is purely a performance addition.

Downgrade drops exactly these and leaves every memory row intact (ADR-0049
ND-12: the migration is expand-only and reversible).

Stacked chain: this revision is stacked directly on #362's erasure migration
``0078_a_forgotten_memory_is_gone`` (the single alembic head of the base tree),
so the stacked tree keeps exactly one head. When #362 and this branch integrate
onto main the numeric prefix and down-revision re-linearise to the canonical head.

Revision ID: 0085_consolidation_provenance
Revises: 0084_memory_supersession
Create Date: 2026-08-18
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = "0085_consolidation_provenance"
down_revision = "0084_memory_supersession"
branch_labels = None
depends_on = None


_LEXICAL_INDEX = "ix_memory_episodic_content_tsv"


def upgrade() -> None:
    op.create_table(
        "memory_consolidation_provenance",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("target_kind", sa.String(), nullable=False),
        sa.Column("target_id", sa.String(), nullable=False),
        sa.Column("source_kind", sa.String(), nullable=False),
        sa.Column("source_id", sa.String(), nullable=False),
        sa.Column("method", sa.String(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("contract_version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "tenant_id",
            "target_kind",
            "target_id",
            "source_kind",
            "source_id",
            name="uq_consolidation_provenance_edge",
        ),
    )
    op.create_index(
        "ix_consolidation_provenance_target",
        "memory_consolidation_provenance",
        ["tenant_id", "target_kind", "target_id"],
    )
    op.create_index(
        "ix_consolidation_provenance_source",
        "memory_consolidation_provenance",
        ["tenant_id", "source_kind", "source_id"],
    )

    op.create_table(
        "memory_consolidation_cursor",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("job_name", sa.String(), nullable=False),
        sa.Column("window_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("contract_version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("tenant_id", "job_name", name="uq_consolidation_cursor_job"),
    )

    op.create_table(
        "memory_learning_stage",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("memory_kind", sa.String(), nullable=False),
        sa.Column("memory_id", sa.String(), nullable=False),
        sa.Column("stage", sa.String(), nullable=False),
        sa.Column("previous_stage", sa.String(), nullable=True),
        sa.Column("reason", sa.String(), nullable=True),
        sa.Column("contract_version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column(
            "occurred_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_learning_stage_memory",
        "memory_learning_stage",
        ["tenant_id", "memory_kind", "memory_id", "occurred_at"],
    )

    # Lexical retrieval index for the hybrid recall lexical channel. PostgreSQL
    # only; the channel's query is correct without it, so this is an optimisation
    # rather than a correctness dependency, and it is created out of band so a
    # non-PostgreSQL backend (the SQLite unit harness) simply skips it.
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute(
            f"CREATE INDEX IF NOT EXISTS {_LEXICAL_INDEX} "
            "ON memory_episodic USING gin (to_tsvector('simple', content))"
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute(f"DROP INDEX IF EXISTS {_LEXICAL_INDEX}")

    op.drop_index("ix_learning_stage_memory", table_name="memory_learning_stage")
    op.drop_table("memory_learning_stage")

    op.drop_table("memory_consolidation_cursor")

    op.drop_index(
        "ix_consolidation_provenance_source", table_name="memory_consolidation_provenance"
    )
    op.drop_index(
        "ix_consolidation_provenance_target", table_name="memory_consolidation_provenance"
    )
    op.drop_table("memory_consolidation_provenance")
