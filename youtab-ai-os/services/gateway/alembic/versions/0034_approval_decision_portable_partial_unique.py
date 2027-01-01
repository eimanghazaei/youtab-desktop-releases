"""Issue #30 — make approval_decision partial-unique index portable to SQLite.

Companion to migration 0029. Migration 0029 declared
``ux_approval_decision_one_expired_per_checkpoint`` with
``postgresql_where=sa.text("decision = 'expired'")``. The
``postgresql_where=`` kwarg is a PostgreSQL-only dialect argument; on
SQLite (used by the cognitive unit-test in-memory engine) the WHERE
clause is silently dropped while ``unique=True`` is preserved, leaving
a FULL ``UNIQUE INDEX ON approval_decision (checkpoint_id)``. That
collapses the multi-decision history contract (operator-locked Q2-B;
``docs/progress/PHASE_06_7_DESIGN.md:158-160,198-202``; ADR 0015 lines
39-40) into a single-decision-per-checkpoint constraint, breaking
``test_decide_multi_decision_history_preserved`` and any user-facing
escalated -> approved/rejected sequence rendered against a SQLite
backend.

This migration drops + re-creates the index with both
``postgresql_where=`` AND ``sqlite_where=`` companions. On PostgreSQL
production the semantics are unchanged. On SQLite (test + local dev
backends) the partial-where now actually applies, matching the design
contract: at most ONE 'expired' decision per checkpoint, unlimited
non-'expired' decisions per checkpoint.

**Production behavior:** no semantic change. PostgreSQL already honors
the partial-where; this migration's PostgreSQL DDL is functionally
equivalent to migration 0029's.

**Test behavior:** the SQLite-backed cognitive test suite now mirrors
production semantics; the multi-decision history contract is enforceable
in unit tests without a Postgres testcontainer.

Phase F #19 (dialect-only-kwarg portability discipline) recorded in
``docs/progress/STANDING_RULES_AND_PHASE_F.md`` and in the companion
mini-doc ``docs/progress/PHASE_C_PR30_APPROVAL_DECISION_SQLITE_PARTIAL_INDEX_MINI.md``.

Revision ID: 0034_approval_dec_portable
Revises: 0033_flags_youtab_chat_enabled
Create Date: 2026-06-07
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op


# Alembic identifiers.
revision = "0034_approval_dec_portable"
down_revision = "0033_flags_youtab_chat_enabled"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Replace the PG-only partial-unique index with a dialect-portable one.

    Drop + re-create is the safest path on both dialects:

    * PostgreSQL: ``DROP INDEX`` then ``CREATE UNIQUE INDEX ... WHERE
      decision = 'expired'`` — semantically identical to migration 0029's
      result.
    * SQLite: drops the FULL ``UNIQUE INDEX ON (checkpoint_id)`` that
      migration 0029 silently produced (because the PG-only WHERE was
      ignored), then creates a partial unique index with the
      ``sqlite_where`` clause applied. Multi-decision history now works
      on SQLite.
    """
    op.drop_index(
        "ux_approval_decision_one_expired_per_checkpoint",
        table_name="approval_decision",
    )
    op.create_index(
        "ux_approval_decision_one_expired_per_checkpoint",
        "approval_decision",
        ["checkpoint_id"],
        unique=True,
        postgresql_where=sa.text("decision = 'expired'"),
        sqlite_where=sa.text("decision = 'expired'"),
    )


def downgrade() -> None:
    """Reverse to the migration 0029 state (PG-only partial-where)."""
    op.drop_index(
        "ux_approval_decision_one_expired_per_checkpoint",
        table_name="approval_decision",
    )
    op.create_index(
        "ux_approval_decision_one_expired_per_checkpoint",
        "approval_decision",
        ["checkpoint_id"],
        unique=True,
        postgresql_where=sa.text("decision = 'expired'"),
    )
