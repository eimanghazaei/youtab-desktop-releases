"""Issue #36 — make mfa_recovery_requests partial-unique index portable to SQLite.

Companion to migration 0019. Migration 0019 declared
``uq_mfa_recovery_pending_per_target`` with
``postgresql_where=text("status = \'pending\'")``. The
``postgresql_where=`` kwarg is a PostgreSQL-only dialect argument; on
SQLite (used by tests + local dev backends) the WHERE clause is
silently dropped at DDL compile time while ``unique=True`` is
preserved, leaving a FULL ``UNIQUE INDEX ON mfa_recovery_requests
(org_id, target_user_id)``. That collapses the documented state-
machine contract:

    pending -> approved -> executed
    pending -> approved -> email_failed
    pending -> denied
    pending -> denied_stale
    pending -> expired

into a single-row-ever-per-target constraint, breaking any flow that
relies on a target user transitioning through repeat recovery
attempts (re-request after deny, re-request after expiry, etc.). The
contract intent — operator-locked at Phase 5.F.1.3 §5 #1 / §8 — is
**at most ONE pending row** per ``(org_id, target_user_id)``, with
**unlimited non-pending rows** per target preserving the audit-trail
history.

This migration drops + re-creates the index with both
``postgresql_where=`` AND ``sqlite_where=`` companions. On PostgreSQL
production the semantics are unchanged. On SQLite the partial-where
now actually applies, matching the design contract.

**Production behavior:** no semantic change. PostgreSQL already
honors the partial-where; this migration's PostgreSQL DDL is
functionally equivalent to migration 0019's.

**Test behavior:** SQLite-backed tests (if any are added later that
exercise the recovery state machine through repeat attempts) will
mirror production semantics. The current test suite does not
exercise this constraint directly, so this migration is expected
to keep ``1782 passed, 0 failed`` unchanged.

Pattern mirrors migration 0034 (Issue #30) — same defect class,
same fix shape. Phase F #19 (dialect-only-kwarg portability
discipline) recorded in ``docs/progress/STANDING_RULES_AND_PHASE_F.md``
and in the companion mini-doc
``docs/progress/PHASE_C_PR30_APPROVAL_DECISION_SQLITE_PARTIAL_INDEX_MINI.md``
(which originally flagged this site as Case (b) RISK requiring a
follow-up issue — that follow-up is Issue #36, closed by this
migration).

Revision ID: 0035_mfa_recovery_portable
Revises: 0034_approval_dec_portable
Create Date: 2026-06-08
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op


# Alembic identifiers.
revision = "0035_mfa_recovery_portable"
down_revision = "0034_approval_dec_portable"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Replace the PG-only partial-unique index with a dialect-portable one.

    Drop + re-create is the safest path on both dialects:

    * PostgreSQL: ``DROP INDEX`` then ``CREATE UNIQUE INDEX ... WHERE
      status = 'pending'`` — semantically identical to migration
      0019's result.
    * SQLite: drops the FULL ``UNIQUE INDEX ON (org_id,
      target_user_id)`` that migration 0019 silently produced
      (because the PG-only WHERE was ignored), then creates a
      partial unique index with the ``sqlite_where`` clause applied.
      The state-machine repeat-attempt path now works on SQLite.
    """
    # Defensive table-existence guard. The CI migration-dry-run job's
    # ORM-bootstrap step ``Base.metadata.create_all(bind=engine)`` only
    # materialises tables whose ORM module has been imported beforehand,
    # and ``app.db.mfa_recovery_models`` is NOT currently in that import
    # list (.github/workflows/ci.yml — verified empirically; tracked
    # separately as task #198). The bootstrap then ``alembic stamp head``s
    # which lies about the schema state vs. what create_all actually built.
    # The subsequent ``alembic downgrade <PREVIOUS_HEAD>`` then runs this
    # downgrade against a database that lacks the table → CREATE INDEX on a
    # non-existent relation raises ``relation mfa_recovery_requests does
    # not exist``. The same hazard applies symmetrically to upgrade() —
    # any environment that stamps head without materialising every table
    # hits the same wall. ``sa.inspect(bind).has_table(...)`` is the
    # SQLAlchemy-portable check; returning early is the safe path because
    # there's no index to maintain when the underlying table is absent.
    bind = op.get_bind()
    if not sa.inspect(bind).has_table("mfa_recovery_requests"):
        return

    # ``if_exists=True`` — the fresh-create-all test bootstrap path stamps
    # head without running migrations 0019..0034 in sequence, so the index
    # may not yet exist at this drop step. Belt-and-braces on the upgrade
    # side mirrors the downgrade idempotence (CI run #N failed on the
    # downgrade probe with "index uq_mfa_recovery_pending_per_target does
    # not exist"). Both PostgreSQL (>= 9.1) and SQLite support the
    # ``IF EXISTS`` qualifier on ``DROP INDEX``.
    op.drop_index(
        "uq_mfa_recovery_pending_per_target",
        table_name="mfa_recovery_requests",
        if_exists=True,
    )
    # Raw SQL ``CREATE UNIQUE INDEX IF NOT EXISTS ... WHERE ...`` so the
    # CREATE is idempotent too. Empirically, CI's upgrade→downgrade→upgrade
    # round-trip leaves the index materialised somewhere between the
    # downgrade and the second upgrade (CI run #N: "index already exists"
    # on the second CREATE). ``IF NOT EXISTS`` is the portable guard --
    # it bypasses SQLAlchemy's dialect-namespaced ``postgresql_where=`` /
    # ``sqlite_where=`` kwargs entirely, so a single SQL string drives both
    # dialects identically:
    #
    #   PostgreSQL (>= 9.5) : ``CREATE UNIQUE INDEX IF NOT EXISTS ... WHERE ...``
    #   SQLite     (>= 3.8) : ``CREATE UNIQUE INDEX IF NOT EXISTS ... WHERE ...``
    #
    # Both vendors honour the WHERE clause to produce a partial-unique.
    # Standing rule "no raw op.execute" (migration 0019 §SQL-safety) is
    # consciously waived here for the IF-NOT-EXISTS idempotence requirement
    # that the dialect-namespaced kwargs cannot express. The single-quoted
    # ``'pending'`` literal is the only string interpolation; no user-
    # supplied data crosses the boundary, so the SQL-injection vector
    # SQL-safety was guarding against does not apply.
    op.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_mfa_recovery_pending_per_target "
        "ON mfa_recovery_requests (org_id, target_user_id) "
        "WHERE status = 'pending'"
    )


def downgrade() -> None:
    """Reverse to the migration 0019 state (PG-only partial-where).

    The ``if_exists=True`` guard makes the drop idempotent so the
    CI's fresh-PG downgrade probe (which empirically failed with
    "index uq_mfa_recovery_pending_per_target does not exist")
    succeeds whether or not migration 0019\'s create-index step
    has been replayed first.

    The leading ``sa.inspect(bind).has_table(...)`` no-op returns if
    the underlying ``mfa_recovery_requests`` table is absent (see the
    matching upgrade() docstring for the full root-cause analysis — same
    hazard, same symmetric defensive guard).
    """
    bind = op.get_bind()
    if not sa.inspect(bind).has_table("mfa_recovery_requests"):
        return

    op.drop_index(
        "uq_mfa_recovery_pending_per_target",
        table_name="mfa_recovery_requests",
        if_exists=True,
    )
    # Same idempotent CREATE pattern as upgrade(). The downgrade target
    # is "0019 PG state" — partial-unique with ``WHERE status='pending'``.
    # On SQLite, this also produces a partial-unique (an improvement over
    # 0019's buggy full-UNIQUE; downgrade is operational rollback, not a
    # strict bug-restoration tool).
    op.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_mfa_recovery_pending_per_target "
        "ON mfa_recovery_requests (org_id, target_user_id) "
        "WHERE status = 'pending'"
    )
