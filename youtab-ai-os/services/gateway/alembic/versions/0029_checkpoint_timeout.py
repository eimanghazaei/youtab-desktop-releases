"""Phase 6.7 Commit 6.7.2 — checkpoint timeout column + race-guard index.

Two DDL changes per PHASE_06_7_DESIGN.md §4 (Q4 substrate gap caught
during 6.7.2 read-pass) + §11 risk table (Q6 + Q6.b concurrency guards):

1. ``loop_checkpoint.approval_timeout_hours INTEGER NULL`` — persists
   the per-action approval timeout so ``ApprovalQueueReaderImpl``
   can compute ``captured_at + approval_timeout_hours < now`` for
   the on-read expiry rule (§3 Goals + §10 verification gate item 5).
   The value is populated at checkpoint-write time by
   ``write_approval_checkpoint`` (cognitive/loop/_checkpoint.py)
   from ``ConstraintEnvelope.approval_timeout_hours``.

2. ``ux_approval_decision_one_expired_per_checkpoint`` — partial
   unique index on ``approval_decision (checkpoint_id) WHERE
   decision = 'expired'``. Enforces the "at most one expired
   decision per checkpoint" invariant. Guards the expiry-vs-expiry
   race (two concurrent ``list_pending`` calls reaching the same
   timed-out checkpoint at near-same instant under READ COMMITTED
   isolation; both see "no decision yet" in their MVCC snapshot,
   both attempt INSERT). The race-losing INSERT silently no-ops
   via ``ON CONFLICT DO NOTHING`` in the application code
   (cognitive/loop/_approval.py).

**Type-match (re-verified at commit time).** The new column is
``sa.Integer()``; the ORM mirror in
``app/db/cognitive_loop_models.py`` is ``Column(Integer, nullable=True)``.
The Pydantic ``ConstraintEnvelope.approval_timeout_hours: int | None``
shape (shipped 6.7.1) bounds the value to ``[1, 720]`` —  the DB column
does not re-enforce these bounds at the schema level; the Pydantic
layer is the canonical bounds-check. Phase 8 may add a CHECK
constraint if production data shows out-of-bound values appearing.

**SQL safety:** uses only ``op.add_column`` + ``op.create_index`` with
``postgresql_where``. NO raw ``op.execute()``.

**Reversibility:** ``downgrade()`` drops the index then the column.

Per Commit 0.1 ratchet, exercise via
``scripts/ops/dry_run_0029_on_vps.sh`` before push.

Revision ID: 0029_checkpoint_timeout
Revises: 0028_approval_decision
Create Date: 2026-05-23
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = "0029_checkpoint_timeout"
down_revision = "0028_approval_decision"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # 1. Add the nullable INTEGER column on loop_checkpoint. Existing
    #    rows backfill to NULL (= no timeout = existing indefinite-
    #    pending behaviour); new rows populated by
    #    write_approval_checkpoint from the ConstraintEnvelope.
    op.add_column(
        "loop_checkpoint",
        sa.Column(
            "approval_timeout_hours",
            sa.Integer(),
            nullable=True,
        ),
    )

    # 2. Partial unique index — at most one 'expired' decision per
    #    checkpoint. Targets ON CONFLICT DO NOTHING in
    #    cognitive/loop/_approval.py's expiry path.
    op.create_index(
        "ux_approval_decision_one_expired_per_checkpoint",
        "approval_decision",
        ["checkpoint_id"],
        unique=True,
        postgresql_where=sa.text("decision = 'expired'"),
    )


def downgrade() -> None:
    op.drop_index(
        "ux_approval_decision_one_expired_per_checkpoint",
        table_name="approval_decision",
    )
    op.drop_column("loop_checkpoint", "approval_timeout_hours")
