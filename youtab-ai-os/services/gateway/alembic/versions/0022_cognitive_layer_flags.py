"""Phase 6.0 Commit 6.0.1 — cognitive_layer_flags table.

Adds the single table that backs per-tenant cognitive feature flags.
13 flag names are CHECK-constrained at the DB layer (see
:data:`app.cognitive.flags_registry.KNOWN_FLAG_NAMES`).

**SQL safety (5.F migration 0018 / 0021 lesson):** uses only
``op.create_table()``, ``op.create_index()``, and
``sa.CheckConstraint`` objects. NO raw ``op.execute()`` anywhere.
Literal values in the CHECK come from a hand-coded constant in
:mod:`app.cognitive.flags_registry`, never user input.

The migration is **reversible**: ``downgrade()`` drops the table.
No data loss possible because the table is initially empty per
tenant — flag reads default to ``false`` when no row exists, so
missing rows = default behaviour.

Per Commit 0.1 ratchet note (2026-05-14), this migration MUST be
exercised locally via ``scripts/ops/migration_dry_run.sh`` and via
``scripts/ops/dry_run_0022_on_vps.sh`` against a production-schema
sandbox before push. The CI migration-dry-run gate is advisory-only
until task #58 lands.

Revision ID: 0022_cognitive_layer_flags
Revises: 0021_webauthn_credentials_and_challenges
Create Date: 2026-05-15
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = "0022_cognitive_layer_flags"
down_revision = "0021_webauthn_credentials_and_challenges"
branch_labels = None
depends_on = None


# Mirrored in app.cognitive.flags_registry. Update both in lockstep.
# Property test tests/cognitive/test_flags_registry.py asserts equality
# between the registry, the ORM, and this migration.
_KNOWN_FLAG_NAMES: tuple[str, ...] = (
    # Phase 6.0 design doc §3 — original 10.
    "cognitive_memory_adapter_enabled",
    "cognitive_timeline_enabled",
    "cognitive_concepts_enabled",
    "cognitive_loop_enabled",
    "cognitive_roles_enabled",
    "cognitive_learning_capture_enabled",
    "cognitive_reflection_enabled",
    "cognitive_planning_enabled",
    "sovereignty_only",
    "cognitive_code_indexing_enabled",
    # Addendum 6.0.0.2 — 3 new Tier-1 load-bearing siblings.
    "cognitive_semantic_build_graph_enabled",
    "cognitive_architecture_intent_enabled",
    "cognitive_constraint_aware_execution_enabled",
)


def _known_flag_check() -> sa.CheckConstraint:
    """Build ``flag_name IN ('a', 'b', ...)`` CHECK constraint.

    Values are hand-coded constants in this module; sorted so the SQL
    expression text is stable across re-runs.
    """
    quoted = ", ".join(f"'{v}'" for v in sorted(_KNOWN_FLAG_NAMES))
    return sa.CheckConstraint(
        f"flag_name IN ({quoted})",
        name="ck_cognitive_layer_flags_known_flag",
    )


def upgrade() -> None:
    op.create_table(
        "cognitive_layer_flags",
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("flag_name", sa.String(length=64), nullable=False),
        sa.Column(
            "enabled",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_by_user_id",
            sa.String(length=64),
            sa.ForeignKey("users.id"),
            nullable=True,
        ),
        sa.PrimaryKeyConstraint(
            "tenant_id",
            "flag_name",
            name="pk_cognitive_layer_flags",
        ),
        _known_flag_check(),
    )
    op.create_index(
        "ix_cognitive_layer_flags_tenant",
        "cognitive_layer_flags",
        ["tenant_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_cognitive_layer_flags_tenant",
        table_name="cognitive_layer_flags",
    )
    op.drop_table("cognitive_layer_flags")
