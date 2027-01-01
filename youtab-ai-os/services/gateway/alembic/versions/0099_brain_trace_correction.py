"""Cognitive Ledger: corrections as new immutable events.

Revision ID: 0099_brain_trace_correction
Revises: 0098_brain_trace_hash_chain

A correction never rewrites history. It is a new append-only row in
``brain_trace_correction`` that *references* the event it supersedes
(``brain_run_id`` + ``target_step_index`` + ``target_event_hash``) and carries
its own chained hash, reason, correcting principal, authority decision, and
schema/hash version. The original ``brain_trace_event`` row is preserved
byte-for-byte.

Database-enforced invariants installed here:

* append-only — a ``BEFORE UPDATE`` trigger refuses in-place edits (deletion is
  left to retention and detected by the correction chain, mirroring
  ``brain_trace_event``);
* deterministic ordering — ``UNIQUE(brain_run_id, target_step_index,
  correction_seq)``;
* idempotency — ``UNIQUE(correction_id)`` so a crash/retry with the same id
  cannot create a duplicate correction;
* fail-closed scope — a ``BEFORE INSERT`` trigger refuses a correction whose
  principal tenant/user does not match the target run's, so cross-tenant and
  cross-user corrections cannot be recorded at all.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0099_brain_trace_correction"
down_revision = "0098_brain_trace_hash_chain"
branch_labels = None
depends_on = None


def _pg_guards() -> tuple[str, ...]:
    return (
        # Append-only: no in-place edit of a recorded correction.
        """
        CREATE OR REPLACE FUNCTION brain_correction_is_immutable()
        RETURNS TRIGGER AS $$
        BEGIN
            RAISE EXCEPTION USING
                ERRCODE = 'raise_exception',
                MESSAGE = 'brain_trace_correction ' || OLD.correction_id
                    || ' is append-only; corrections are immutable';
        END;
        $$ LANGUAGE plpgsql;
        """,
        """
        CREATE TRIGGER trg_brain_correction_is_immutable
        BEFORE UPDATE ON brain_trace_correction
        FOR EACH ROW EXECUTE FUNCTION brain_correction_is_immutable();
        """,
        # Fail-closed scope: the correcting principal must own the target run.
        """
        CREATE OR REPLACE FUNCTION brain_correction_scope_guard()
        RETURNS TRIGGER AS $$
        DECLARE
            run_tenant TEXT;
            run_user TEXT;
        BEGIN
            SELECT tenant_id, user_id INTO run_tenant, run_user
            FROM brain_run WHERE brain_run_id = NEW.brain_run_id;
            IF run_tenant IS NULL THEN
                RAISE EXCEPTION USING ERRCODE='raise_exception',
                    MESSAGE='correction targets unknown run ' || NEW.brain_run_id;
            END IF;
            IF NEW.correcting_tenant_id IS DISTINCT FROM run_tenant
               OR NEW.correcting_user_id IS DISTINCT FROM run_user THEN
                RAISE EXCEPTION USING ERRCODE='raise_exception',
                    MESSAGE='cross-scope correction refused for run ' || NEW.brain_run_id;
            END IF;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
        """,
        """
        CREATE TRIGGER trg_brain_correction_scope_guard
        BEFORE INSERT ON brain_trace_correction
        FOR EACH ROW EXECUTE FUNCTION brain_correction_scope_guard();
        """,
    )


def _sqlite_guards() -> tuple[str, ...]:
    return (
        """
        CREATE TRIGGER trg_brain_correction_is_immutable
        BEFORE UPDATE ON brain_trace_correction
        FOR EACH ROW
        BEGIN
            SELECT RAISE(ABORT, 'brain_trace_correction is append-only; corrections are immutable');
        END;
        """,
        """
        CREATE TRIGGER trg_brain_correction_scope_guard
        BEFORE INSERT ON brain_trace_correction
        FOR EACH ROW WHEN (
            (SELECT tenant_id FROM brain_run WHERE brain_run_id = NEW.brain_run_id) IS NULL
            OR NEW.correcting_tenant_id IS NOT (SELECT tenant_id FROM brain_run WHERE brain_run_id = NEW.brain_run_id)
            OR NEW.correcting_user_id IS NOT (SELECT user_id FROM brain_run WHERE brain_run_id = NEW.brain_run_id)
        )
        BEGIN
            SELECT RAISE(ABORT, 'cross-scope correction refused');
        END;
        """,
    )


def _guards(dialect: str) -> tuple[str, ...]:
    return (
        _pg_guards() if dialect == "postgresql" else _sqlite_guards() if dialect == "sqlite" else ()
    )


def _drop_guards(dialect: str) -> tuple[str, ...]:
    if dialect == "postgresql":
        return (
            "DROP TRIGGER IF EXISTS trg_brain_correction_scope_guard ON brain_trace_correction",
            "DROP TRIGGER IF EXISTS trg_brain_correction_is_immutable ON brain_trace_correction",
            "DROP FUNCTION IF EXISTS brain_correction_scope_guard()",
            "DROP FUNCTION IF EXISTS brain_correction_is_immutable()",
        )
    if dialect == "sqlite":
        return (
            "DROP TRIGGER IF EXISTS trg_brain_correction_scope_guard",
            "DROP TRIGGER IF EXISTS trg_brain_correction_is_immutable",
        )
    return ()


def upgrade() -> None:
    op.create_table(
        "brain_trace_correction",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("correction_id", sa.String(64), nullable=False),
        sa.Column(
            "brain_run_id",
            sa.String(64),
            sa.ForeignKey("brain_run.brain_run_id", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("target_step_index", sa.Integer, nullable=False),
        sa.Column("target_event_hash", sa.String(64), nullable=False),
        sa.Column("corrected_detail", sa.JSON, nullable=False),
        sa.Column("reason", sa.Text, nullable=False),
        sa.Column("correcting_tenant_id", sa.String(64), nullable=False),
        sa.Column("correcting_user_id", sa.String(64), nullable=False),
        sa.Column("correcting_surface", sa.String(32), nullable=True),
        sa.Column("authority_decision_id", sa.String(64), nullable=False),
        sa.Column("correction_seq", sa.Integer, nullable=False),
        sa.Column("prev_correction_hash", sa.String(64), nullable=False),
        sa.Column("correction_hash", sa.String(64), nullable=False),
        sa.Column("hash_version", sa.SmallInteger, nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index(
        "ux_brain_correction_id", "brain_trace_correction", ["correction_id"], unique=True
    )
    op.create_index(
        "ux_brain_correction_seq",
        "brain_trace_correction",
        ["brain_run_id", "target_step_index", "correction_seq"],
        unique=True,
    )
    op.create_index("ix_brain_correction_run", "brain_trace_correction", ["brain_run_id"])
    bind = op.get_bind()
    for stmt in _guards(bind.dialect.name):
        op.execute(stmt)


def downgrade() -> None:
    bind = op.get_bind()
    # Fail closed rather than destroy evidence: once corrections exist, dropping
    # the table would erase append-only audit records. An operator who really
    # intends to discard them must do so explicitly first (DELETE), which the
    # correction chain then records as a gap — a destructive downgrade must never
    # be the silent default.
    existing = bind.execute(
        sa.text("SELECT COUNT(*) FROM brain_trace_correction")
    ).scalar()
    if existing:
        raise RuntimeError(
            f"refusing to downgrade 0099: {existing} correction(s) exist; dropping "
            "brain_trace_correction would destroy append-only audit evidence. "
            "Delete them explicitly first if this is truly intended."
        )
    for stmt in _drop_guards(bind.dialect.name):
        op.execute(stmt)
    op.drop_index("ix_brain_correction_run", table_name="brain_trace_correction")
    op.drop_index("ux_brain_correction_seq", table_name="brain_trace_correction")
    op.drop_index("ux_brain_correction_id", table_name="brain_trace_correction")
    op.drop_table("brain_trace_correction")
