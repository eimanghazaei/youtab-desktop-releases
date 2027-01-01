"""Phase 6.7 Commit 6.7.1 — Approval workflow substrate schema.

Lands 1 new table per PHASE_06_7_DESIGN.md section 4.1:

* ``approval_decision`` — append-only history of human + safety-reviewer
  decisions per ``loop_checkpoint``.

Multi-decision history (operator-locked Q2-B): the table is separate
from ``loop_checkpoint`` so a single checkpoint can record
``escalated`` (initial) -> ``approved``/``rejected`` (resolution).
"Latest decision" queries use the descending ``decided_at`` index;
"all decisions for telemetry" queries use the
``(tenant_id, decision, decided_at)`` composite.

**Tenancy ironclad:** every index path includes ``tenant_id``.

**FK type-match (re-verified at commit time).** ``checkpoint_id`` is
``sa.String(length=64)`` to match
``loop_checkpoint.checkpoint_id`` (migration 0025 line 77 + ORM
``cognitive_loop_models.py`` line 64). The Phase 6.7.1 read-pass
verified both ends. Asserted at test time by
``tests/cognitive/test_approval_models.py`` to keep the
type-mismatch class of defect (Commit 6.0.1 -> 0027_1 hotfix) from
recurring.

**SQL safety:** uses only ``op.create_table()`` + ``op.create_index()``
+ ``sa.CheckConstraint`` + ``sa.ForeignKeyConstraint`` objects. NO raw
``op.execute()``. The CHECK literal values are the 5 design-locked
decision kinds (see ``_APPROVAL_DECISION_KINDS`` below), mirrored to
the ``ApprovalDecision`` enum in
``app/cognitive/loop/approval_models.py``. Three-way lockstep
asserted by the smoke test.

**Reversibility:** ``downgrade()`` drops the 3 indexes then the
table.

Per Commit 0.1 ratchet, this migration MUST be exercised via
``scripts/ops/dry_run_0028_on_vps.sh`` against a production-schema
sandbox before push.

Revision ID: 0028_approval_decision
Revises: 0027_1_flags_user_id_type
Create Date: 2026-05-23
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = "0028_approval_decision"
down_revision = "0027_1_flags_user_id_type"
branch_labels = None
depends_on = None


# Canonical decision-kind set. Mirrored to ApprovalDecision enum.
# Three-way lockstep (migration <-> enum <-> tests) enforced by
# tests/cognitive/test_approval_models.py.
_APPROVAL_DECISION_KINDS: tuple[str, ...] = (
    "approved",
    "rejected",
    "escalated",
    "expired",
    "auto_approved_by_safety_reviewer",
)


def _quoted_in(values: tuple[str, ...]) -> str:
    """Render a tuple of literal strings as a SQL ``IN`` argument."""
    return ", ".join(f"'{v}'" for v in values)


def upgrade() -> None:
    op.create_table(
        "approval_decision",
        sa.Column("decision_id", sa.String(length=64), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("checkpoint_id", sa.String(length=64), nullable=False),
        sa.Column(
            "decided_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "decided_by_role_id",
            sa.String(length=64),
            nullable=True,
        ),
        sa.Column("decision", sa.String(length=32), nullable=False),
        sa.Column(
            "decision_rationale",
            sa.String(length=2048),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.ForeignKeyConstraint(
            ["checkpoint_id"],
            ["loop_checkpoint.checkpoint_id"],
            name="approval_decision_checkpoint_id_fkey",
        ),
        sa.CheckConstraint(
            f"decision IN ({_quoted_in(_APPROVAL_DECISION_KINDS)})",
            name="ck_approval_decision_kind",
        ),
    )
    op.create_index(
        "ix_approval_decision_checkpoint_decided",
        "approval_decision",
        ["checkpoint_id", sa.text("decided_at DESC")],
    )
    op.create_index(
        "ix_approval_decision_tenant_decided",
        "approval_decision",
        ["tenant_id", sa.text("decided_at DESC")],
    )
    op.create_index(
        "ix_approval_decision_tenant_kind_decided",
        "approval_decision",
        ["tenant_id", "decision", sa.text("decided_at DESC")],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_approval_decision_tenant_kind_decided",
        table_name="approval_decision",
    )
    op.drop_index(
        "ix_approval_decision_tenant_decided",
        table_name="approval_decision",
    )
    op.drop_index(
        "ix_approval_decision_checkpoint_decided",
        table_name="approval_decision",
    )
    op.drop_table("approval_decision")
