"""Canonical VERIFY loop step — extend the loop_checkpoint step CHECK constraint.

Revision ID: 0116_verify_loop_step
Revises: 0115_verify_phase_fence

Adds ``verify`` to the ``ck_loop_checkpoint_current_step`` CHECK constraint so the
runner can checkpoint through the canonical VERIFY phase
(observe→plan→reason→act→verify→reflect). Additive only — the historical 9-value
set (migration 0025) is preserved and never shrunk; ``verify`` is appended.

Chained onto the live post-#553/#555 head so the single Alembic head stays linear:
``0113_learning_continuation → 0114_verifier_mesh → 0115_verify_phase_fence →
0116_verify_loop_step``. (The pre-reconciliation stack named this ``0114_verify_loop_step``
off a retired ``0113_verifier_mesh``; #553 renamed that revision to ``0114_verifier_mesh``
and #555 added ``0115_verify_phase_fence``, so this revision is rechained to 0116/0115.)

Fail-closed downgrade: refuses to remove ``verify`` from the constraint while any
``loop_checkpoint`` row is currently at ``current_step='verify'`` (that row would
become invalid). Remove/advance those checkpoints first.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0116_verify_loop_step"
down_revision = "0115_verify_phase_fence"
branch_labels = None
depends_on = None

_CONSTRAINT = "ck_loop_checkpoint_current_step"
_TABLE = "loop_checkpoint"

# The historical 9 (migration 0025) preserved, plus the appended canonical VERIFY.
_STEP_NAMES_10 = (
    "prepare_context",
    "retrieve",
    "reason",
    "plan",
    "act",
    "observe",
    "verify",
    "update_memory",
    "reflect",
    "next_step",
)
_STEP_NAMES_9 = tuple(n for n in _STEP_NAMES_10 if n != "verify")


def _quoted_in(names: tuple[str, ...]) -> str:
    return ", ".join(f"'{n}'" for n in names)


def _swap_constraint(new_names: tuple[str, ...]) -> None:
    op.drop_constraint(_CONSTRAINT, _TABLE, type_="check")
    op.create_check_constraint(_CONSTRAINT, _TABLE, f"current_step IN ({_quoted_in(new_names)})")


def upgrade() -> None:
    _swap_constraint(_STEP_NAMES_10)


def downgrade() -> None:
    bind = op.get_bind()
    if sa.inspect(bind).has_table(_TABLE):
        n = bind.execute(
            sa.text("SELECT COUNT(*) FROM loop_checkpoint WHERE current_step = 'verify'")
        ).scalar()
        if n:
            raise RuntimeError(
                f"refusing to downgrade 0116_verify_loop_step: {n} loop_checkpoint row(s) are at "
                "current_step='verify'; narrowing the constraint would invalidate them. "
                "Advance or remove those checkpoints first."
            )
    _swap_constraint(_STEP_NAMES_9)
