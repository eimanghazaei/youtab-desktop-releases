"""VERIFY-phase durable fence (Simorgh V2 #5, PR #555).

Revision ID: 0115_verify_phase_fence
Revises: 0114_verifier_mesh

Adds ``verify_phase_fence`` — the typed, tenant/run/subject-scoped fencing
authority for the VERIFY phase. Replaces the previous, unsafe scheme that encoded
the lease inside free-form ``evidence_refs``. One row per ``(tenant_id, run_id,
subject_ref)`` holds the highest acquired lease generation and the authoritative
verdict at that generation; the stale-worker check + verdict persistence run in a
single transaction under ``SELECT ... FOR UPDATE`` on this row.

Additive only; no existing table is altered, so #553 (Verifier Mesh) and all V1
contracts are untouched. Single linear head: 0114_verifier_mesh ->
0115_verify_phase_fence.

Fail-closed downgrade: refuses to drop the table while fence rows exist —
destroying durable fence generations could let a stale worker complete after a
newer adverse verdict.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0115_verify_phase_fence"
down_revision = "0114_verifier_mesh"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "verify_phase_fence",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("run_id", sa.String(length=96), nullable=False),
        sa.Column("subject_ref", sa.String(length=256), nullable=False),
        sa.Column("fence_generation", sa.BigInteger(), nullable=False, server_default="-1"),
        sa.Column("verdict_id", sa.String(length=96), nullable=True),
        sa.Column("verdict", sa.String(length=16), nullable=True),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index(
        "ux_verify_fence_scope",
        "verify_phase_fence",
        ["tenant_id", "run_id", "subject_ref"],
        unique=True,
    )
    op.create_index("ix_verify_fence_tenant", "verify_phase_fence", ["tenant_id"])


def downgrade() -> None:
    bind = op.get_bind()
    if sa.inspect(bind).has_table("verify_phase_fence"):
        n = bind.execute(sa.text("SELECT COUNT(*) FROM verify_phase_fence")).scalar()
        if n:
            raise RuntimeError(
                f"refusing to downgrade 0115_verify_phase_fence: {n} fence row(s) present; "
                "dropping the table would destroy durable fence generations and could let a "
                "stale worker complete after a newer adverse verdict. Remove them explicitly first."
            )
    op.drop_index("ix_verify_fence_tenant", table_name="verify_phase_fence")
    op.drop_index("ux_verify_fence_scope", table_name="verify_phase_fence")
    op.drop_table("verify_phase_fence")
