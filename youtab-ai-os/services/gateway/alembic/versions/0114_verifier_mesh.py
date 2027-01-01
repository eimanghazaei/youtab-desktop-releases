"""Verifier Mesh verdict ledger (V2 primitive #5).

Revision ID: 0114_verifier_mesh
Revises: 0113_learning_continuation

Adds ``cognitive_verifier_verdict`` — the append-only store of fused verifier
verdicts (evidence-based termination substrate). Additive only; no existing table
is altered, so V1 and WP-13 contracts are untouched.

Rechained onto the current Alembic head (``0113_learning_continuation``) after
main advanced past #551's Agent Runtime migrations. This keeps a SINGLE linear
head: 0113_learning_continuation → 0114_verifier_mesh. The earlier provisional
``0105_verifier_mesh`` id (isolated-branch only) and the intermediate
``0113_verifier_mesh`` id (collided with mains 0113_learning_continuation) are
both retired.

Fail-closed downgrade: refuses to drop the table while verdicts exist — recorded
verification evidence is never silently destroyed by a rollback.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0114_verifier_mesh"
down_revision = "0113_learning_continuation"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "cognitive_verifier_verdict",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("verdict_id", sa.String(length=96), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("user_id", sa.String(length=64), nullable=True),
        sa.Column("agent_id", sa.String(length=64), nullable=True),
        sa.Column("run_id", sa.String(length=96), nullable=True),
        sa.Column("subject_ref", sa.String(length=256), nullable=False),
        sa.Column("verdict", sa.String(length=16), nullable=False),
        sa.Column("confidence", sa.String(length=8), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("signal_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("conflict_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("signals", sa.JSON(), nullable=False),
        sa.Column("conflicts", sa.JSON(), nullable=False),
        sa.Column("evidence_refs", sa.JSON(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index(
        "ux_verifier_verdict_id", "cognitive_verifier_verdict", ["verdict_id"], unique=True
    )
    op.create_index("ix_verifier_verdict_tenant", "cognitive_verifier_verdict", ["tenant_id"])
    op.create_index(
        "ix_verifier_verdict_run", "cognitive_verifier_verdict", ["tenant_id", "run_id"]
    )
    op.create_index(
        "ix_verifier_verdict_subject", "cognitive_verifier_verdict", ["tenant_id", "subject_ref"]
    )


def downgrade() -> None:
    bind = op.get_bind()
    if sa.inspect(bind).has_table("cognitive_verifier_verdict"):
        n = bind.execute(sa.text("SELECT COUNT(*) FROM cognitive_verifier_verdict")).scalar()
        if n:
            raise RuntimeError(
                f"refusing to downgrade 0114_verifier_mesh: {n} verdict row(s) present; dropping the table "
                "would destroy verification evidence. Remove them explicitly first."
            )
    op.drop_table("cognitive_verifier_verdict")
