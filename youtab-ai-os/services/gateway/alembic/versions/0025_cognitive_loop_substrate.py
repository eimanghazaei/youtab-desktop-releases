"""Phase 6.4 Commit 6.4.1 — Cognitive Loop substrate schema.

Lands 1 new table per PHASE_06_4_DESIGN.md §4:

* ``loop_checkpoint`` — captured state of a loop iteration; consumed
  by approval-gate transitions (Phase 6.7) and by
  :meth:`CognitiveLoop.resume_from_checkpoint`.

The 9-step ``current_step`` value set is enforced by a CHECK
constraint mirroring :class:`app.cognitive.loop.models.LoopStepName`.
Three-way lockstep (migration / ORM / Pydantic) is property-tested in
``tests/cognitive/test_loop_schema.py``.

**SQL safety:** uses only ``op.create_table()`` + ``op.create_index()``
+ ``sa.CheckConstraint`` objects. NO raw ``op.execute()``. Literal
values in the CHECK come from a hand-coded constant in this module;
never user input.

**Tenancy ironclad:** every index path starts with ``tenant_id``.
``ix_loop_checkpoint_tenant_iteration`` covers the typical resume
path (``WHERE tenant_id = ? AND iteration_id = ?``).
``ix_loop_checkpoint_tenant_awaiting`` covers the approval-queue
sweep path (``WHERE tenant_id = ? AND awaiting_approval = TRUE``).

**Reversibility:** ``downgrade()`` drops the table.

Per Commit 0.1 ratchet note (2026-05-14), this migration MUST be
exercised locally via ``scripts/ops/dry_run_0025_on_vps.sh`` against
a production-schema sandbox before push.

Revision ID: 0025_cognitive_loop_substrate
Revises: 0024_timeline_intelligence_engine
Create Date: 2026-05-16
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = "0025_cognitive_loop_substrate"
down_revision = "0024_timeline_intelligence_engine"
branch_labels = None
depends_on = None


# ---------------------------------------------------------------------------
# Canonical 9-step value set — mirrored to ORM CHECK + Pydantic
# LoopStepName enum. Three-way lockstep enforced by
# tests/cognitive/test_loop_schema.py.
# ---------------------------------------------------------------------------

_LOOP_STEP_NAMES: tuple[str, ...] = (
    "prepare_context",
    "retrieve",
    "reason",
    "plan",
    "act",
    "observe",
    "update_memory",
    "reflect",
    "next_step",
)


def _quoted_in(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{v}'" for v in sorted(values))


def upgrade() -> None:
    # -----------------------------------------------------------------
    # 1. loop_checkpoint — captured loop state for replay / resume /
    #    approval gating.
    # -----------------------------------------------------------------
    op.create_table(
        "loop_checkpoint",
        sa.Column("checkpoint_id", sa.String(length=64), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("iteration_id", sa.String(length=64), nullable=False),
        sa.Column("current_step", sa.String(length=32), nullable=False),
        sa.Column(
            "completed_steps",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'[]'"),
        ),
        sa.Column(
            "awaiting_approval",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("FALSE"),
        ),
        sa.Column(
            "captured_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            f"current_step IN ({_quoted_in(_LOOP_STEP_NAMES)})",
            name="ck_loop_checkpoint_current_step",
        ),
    )
    op.create_index(
        "ix_loop_checkpoint_tenant_iteration",
        "loop_checkpoint",
        ["tenant_id", "iteration_id"],
    )
    op.create_index(
        "ix_loop_checkpoint_tenant_awaiting",
        "loop_checkpoint",
        ["tenant_id", "awaiting_approval"],
    )
    op.create_index(
        "ix_loop_checkpoint_tenant_captured",
        "loop_checkpoint",
        ["tenant_id", "captured_at"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_loop_checkpoint_tenant_captured", table_name="loop_checkpoint"
    )
    op.drop_index(
        "ix_loop_checkpoint_tenant_awaiting", table_name="loop_checkpoint"
    )
    op.drop_index(
        "ix_loop_checkpoint_tenant_iteration", table_name="loop_checkpoint"
    )
    op.drop_table("loop_checkpoint")
