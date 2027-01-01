"""memory: first-class hierarchical memory schema (Phase 1)

Adds the seven-layer memory tables defined in
``docs/architecture/memory.md``. The change is **additive** — the legacy
``memory_records`` table is left intact during the deprecation window so
the existing chat path keeps working through the migration.

Revision ID: 0002_memory_first_class
Revises: 0001_baseline
Create Date: 2026-05-10
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision = "0002_memory_first_class"
down_revision = "0001_baseline"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Try to enable pgvector. If the extension isn't available (e.g. on a
    # vanilla Postgres image), the JSON-array fallback in ``embedding``
    # columns still works, just slower and without HNSW.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "memory_episodic",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("tenant_id", sa.String(), nullable=False, index=True),
        sa.Column("user_id", sa.String(), nullable=True, index=True),
        sa.Column("agent_id", sa.String(), nullable=True, index=True),
        sa.Column("run_id", sa.String(), nullable=True, index=True),
        sa.Column("parent_id", sa.String(), nullable=True, index=True),
        sa.Column("source", sa.String(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_raw_ref", sa.String(), nullable=True),
        sa.Column("embedding", sa.JSON(), nullable=True),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("last_accessed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("access_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("importance", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="1.0"),
        sa.Column("tags", sa.JSON(), nullable=False),
        sa.Column("entities", sa.JSON(), nullable=False),
        sa.Column("pii_flags", sa.JSON(), nullable=False),
        sa.Column("redaction_state", sa.String(), nullable=False, server_default="none"),
        sa.Column("decay_floor", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("pinned", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("provenance", sa.JSON(), nullable=False),
        sa.Column("reflected_into", sa.JSON(), nullable=False),
    )
    op.create_index("ix_memory_episodic_tenant_time", "memory_episodic", ["tenant_id", "occurred_at"])
    op.create_index("ix_memory_episodic_agent_run", "memory_episodic", ["agent_id", "run_id"])

    op.create_table(
        "memory_entities",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("tenant_id", sa.String(), nullable=False, index=True),
        sa.Column("name", sa.String(), nullable=False, index=True),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("embedding", sa.JSON(), nullable=True),
        sa.Column("aliases", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_memory_entities_tenant_kind_name",
        "memory_entities",
        ["tenant_id", "kind", "name"],
        unique=True,
    )

    op.create_table(
        "memory_semantic",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("tenant_id", sa.String(), nullable=False, index=True),
        sa.Column("subject_id", sa.String(), sa.ForeignKey("memory_entities.id"), nullable=False, index=True),
        sa.Column("predicate", sa.String(), nullable=False, index=True),
        sa.Column("object_id", sa.String(), sa.ForeignKey("memory_entities.id"), nullable=True, index=True),
        sa.Column("object_literal", sa.Text(), nullable=True),
        sa.Column("embedding", sa.JSON(), nullable=True),
        sa.Column("valid_from", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("valid_to", sa.DateTime(timezone=True), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="1.0"),
        sa.Column("importance", sa.Float(), nullable=False, server_default="0.5"),
        sa.Column("superseded_by", sa.String(), nullable=True),
        sa.Column("sources", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("last_accessed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("access_count", sa.Integer(), nullable=False, server_default="0"),
    )

    op.create_table(
        "memory_procedural",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("tenant_id", sa.String(), nullable=False, index=True),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("version", sa.SmallInteger(), nullable=False, server_default="1"),
        sa.Column("steps", sa.JSON(), nullable=False),
        sa.Column("embedding", sa.JSON(), nullable=True),
        sa.Column("success_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("failure_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("importance", sa.Float(), nullable=False, server_default="0.5"),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index(
        "ix_memory_procedural_tenant_name",
        "memory_procedural",
        ["tenant_id", "name", "version"],
        unique=True,
    )

    op.create_table(
        "memory_reflective",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("tenant_id", sa.String(), nullable=False, index=True),
        sa.Column("user_id", sa.String(), nullable=True, index=True),
        sa.Column("agent_id", sa.String(), nullable=True, index=True),
        sa.Column("question", sa.Text(), nullable=True),
        sa.Column("insight", sa.Text(), nullable=False),
        sa.Column("embedding", sa.JSON(), nullable=True),
        sa.Column("source_ids", sa.JSON(), nullable=False),
        sa.Column("parent_reflection_id", sa.String(), nullable=True, index=True),
        sa.Column("importance", sa.Float(), nullable=False, server_default="0.7"),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="0.7"),
        sa.Column("horizon_hours", sa.Integer(), nullable=False, server_default="168"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("last_accessed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("access_count", sa.Integer(), nullable=False, server_default="0"),
    )

    op.create_table(
        "memory_short_term",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("tenant_id", sa.String(), nullable=False, index=True),
        sa.Column("run_id", sa.String(), nullable=False, index=True),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("role", sa.String(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("promoted_to_episodic_id", sa.String(), nullable=True, index=True),
    )

    op.create_table(
        "memory_audit",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("tenant_id", sa.String(), nullable=False, index=True),
        sa.Column("actor", sa.String(), nullable=False),
        sa.Column("action", sa.String(), nullable=False),
        sa.Column("target_kind", sa.String(), nullable=True),
        sa.Column("target_id", sa.String(), nullable=True, index=True),
        sa.Column("occurred_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("details", sa.JSON(), nullable=False),
        sa.Column("prev_hash", sa.String(), nullable=True),
        sa.Column("hash", sa.String(), nullable=True),
    )

    op.create_table(
        "memory_outbox",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("tenant_id", sa.String(), nullable=False, index=True),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("target_id", sa.String(), nullable=False, index=True),
        sa.Column("operation", sa.String(), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("processed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_error", sa.Text(), nullable=True),
    )


def downgrade() -> None:
    op.drop_table("memory_outbox")
    op.drop_table("memory_audit")
    op.drop_table("memory_short_term")
    op.drop_table("memory_reflective")
    op.drop_index("ix_memory_procedural_tenant_name", table_name="memory_procedural")
    op.drop_table("memory_procedural")
    op.drop_table("memory_semantic")
    op.drop_index("ix_memory_entities_tenant_kind_name", table_name="memory_entities")
    op.drop_table("memory_entities")
    op.drop_index("ix_memory_episodic_agent_run", table_name="memory_episodic")
    op.drop_index("ix_memory_episodic_tenant_time", table_name="memory_episodic")
    op.drop_table("memory_episodic")
    # Note: we deliberately do not drop the pgvector extension on downgrade.
