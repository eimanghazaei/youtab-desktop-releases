"""Phase 6.3 Commit 6.3.1 — Human Concept Understanding schema.

Lands 3 new tables per PHASE_06_3_DESIGN.md §4:

* ``concept_goal``             — persistent goal stack
* ``concept_trust_score``      — per (tenant, user, action_class) trust
* ``concept_decision_pattern`` — per (tenant, user, dimension) pattern

Anti-collapse note: ``IntentSignal`` + ``StressSignal`` do NOT get
their own tables. Per ADR 0011 decision #1, transient signals
persist via the existing ``memory_episodic`` table with
``metadata.signal_kind`` discriminator. No new engineering_kind
enum value added to Phase 6.1.3 overlay.

**SQL safety:** uses only ``op.create_table()`` + ``op.create_index()``
+ ``sa.CheckConstraint`` + ``sa.UniqueConstraint`` objects. NO raw
``op.execute()``. Literal values in CHECK constraints come from
hand-coded constants in this module; never user input.

**Tenancy ironclad:** every index path includes ``tenant_id``.
Composite indexes cover the typical query paths per design doc §4.

**Reversibility:** ``downgrade()`` drops all 3 tables in reverse
order. No data migration; production tenants land on the new schema
with all 3 tables empty (the ``cognitive_concepts_enabled`` flag
remains default-false per Phase 6.0.1).

Per Commit 0.1 ratchet note (2026-05-14), this migration MUST be
exercised locally via ``scripts/ops/dry_run_0026_on_vps.sh`` against
a production-schema sandbox before push.

Revision ID: 0026_human_concept_understanding
Revises: 0025_cognitive_loop_substrate
Create Date: 2026-05-16
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = "0026_human_concept_understanding"
down_revision = "0025_cognitive_loop_substrate"
branch_labels = None
depends_on = None


# ---------------------------------------------------------------------------
# Canonical enum sets — mirrored to ORM + Pydantic shapes.
# Three-way lockstep enforced by tests/cognitive/test_concept_schema.py.
# ---------------------------------------------------------------------------

_GOAL_STATUSES: tuple[str, ...] = (
    "active",
    "blocked",
    "completed",
    "abandoned",
    "deferred",
)

_GOAL_PROVENANCES: tuple[str, ...] = (
    "user_asserted",
    "inferred",
    "decomposed",
)


def _quoted_in(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{v}'" for v in sorted(values))


def upgrade() -> None:
    # -----------------------------------------------------------------
    # 1. concept_goal — persistent goal stack.
    # -----------------------------------------------------------------
    op.create_table(
        "concept_goal",
        sa.Column("goal_id", sa.String(length=64), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("user_id", sa.String(length=64), nullable=True),
        sa.Column("statement", sa.String(length=1024), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("provenance", sa.String(length=16), nullable=False),
        sa.Column("parent_goal_id", sa.String(length=64), nullable=True),
        sa.Column(
            "priority",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("50"),
        ),
        sa.Column("declared_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "last_touched_at", sa.DateTime(timezone=True), nullable=False
        ),
        sa.Column("deadline_id", sa.String(length=64), nullable=True),
        sa.Column(
            "metadata",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'{}'"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            f"status IN ({_quoted_in(_GOAL_STATUSES)})",
            name="ck_concept_goal_status",
        ),
        sa.CheckConstraint(
            f"provenance IN ({_quoted_in(_GOAL_PROVENANCES)})",
            name="ck_concept_goal_provenance",
        ),
        sa.CheckConstraint(
            "priority >= 0 AND priority <= 100",
            name="ck_concept_goal_priority_range",
        ),
    )
    op.create_index(
        "ix_concept_goal_tenant_status_priority",
        "concept_goal",
        ["tenant_id", "status", "priority"],
    )
    op.create_index(
        "ix_concept_goal_tenant_user_status",
        "concept_goal",
        ["tenant_id", "user_id", "status"],
    )
    op.create_index(
        "ix_concept_goal_tenant_deadline",
        "concept_goal",
        ["tenant_id", "deadline_id"],
    )

    # -----------------------------------------------------------------
    # 2. concept_trust_score — composite PK (tenant, user, action_class).
    # -----------------------------------------------------------------
    op.create_table(
        "concept_trust_score",
        sa.Column("tenant_id", sa.String(length=64), primary_key=True),
        sa.Column("user_id", sa.String(length=64), primary_key=True),
        sa.Column("action_class", sa.String(length=64), primary_key=True),
        sa.Column("score", sa.Float(), nullable=False),
        sa.Column(
            "sample_size",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "last_updated_at", sa.DateTime(timezone=True), nullable=False
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "score >= 0.0 AND score <= 1.0",
            name="ck_concept_trust_score_range",
        ),
        sa.CheckConstraint(
            "sample_size >= 0",
            name="ck_concept_trust_score_sample_size_nonneg",
        ),
    )
    # PK already covers (tenant_id, user_id, action_class); no
    # additional secondary index needed for v1.

    # -----------------------------------------------------------------
    # 3. concept_decision_pattern — unique on (tenant, user, dimension).
    # -----------------------------------------------------------------
    op.create_table(
        "concept_decision_pattern",
        sa.Column("pattern_id", sa.String(length=64), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("user_id", sa.String(length=64), nullable=False),
        sa.Column("dimension", sa.String(length=32), nullable=False),
        sa.Column("value", sa.String(length=64), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column(
            "sample_size",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "last_updated_at", sa.DateTime(timezone=True), nullable=False
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "confidence >= 0.0 AND confidence <= 1.0",
            name="ck_concept_decision_pattern_confidence_range",
        ),
        sa.CheckConstraint(
            "sample_size >= 0",
            name="ck_concept_decision_pattern_sample_size_nonneg",
        ),
    )
    op.create_index(
        "ux_concept_decision_pattern_tenant_user_dimension",
        "concept_decision_pattern",
        ["tenant_id", "user_id", "dimension"],
        unique=True,
    )
    op.create_index(
        "ix_concept_decision_pattern_tenant_user",
        "concept_decision_pattern",
        ["tenant_id", "user_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_concept_decision_pattern_tenant_user",
        table_name="concept_decision_pattern",
    )
    op.drop_index(
        "ux_concept_decision_pattern_tenant_user_dimension",
        table_name="concept_decision_pattern",
    )
    op.drop_table("concept_decision_pattern")
    op.drop_table("concept_trust_score")
    op.drop_index(
        "ix_concept_goal_tenant_deadline", table_name="concept_goal"
    )
    op.drop_index(
        "ix_concept_goal_tenant_user_status", table_name="concept_goal"
    )
    op.drop_index(
        "ix_concept_goal_tenant_status_priority", table_name="concept_goal"
    )
    op.drop_table("concept_goal")
