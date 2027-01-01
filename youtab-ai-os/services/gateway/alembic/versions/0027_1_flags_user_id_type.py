"""Fix cognitive_layer_flags.updated_by_user_id column type (UUID -> String(64)).

Phase 6.0 Commit 6.0.1 (migration 0022) declared
``cognitive_layer_flags.updated_by_user_id`` as ``UUID``, but the
column is a foreign key to ``users.id`` which is ``character varying``
(see ``services/gateway/app/db/user_models.py:49``). PostgreSQL
rejects the foreign-key constraint at CREATE TABLE time with::

    psycopg2.errors.DatatypeMismatch: foreign key constraint
    ``cognitive_layer_flags_updated_by_user_id_fkey`` cannot be
    implemented. Key columns ``updated_by_user_id`` and ``id`` are
    of incompatible types: uuid and character varying.

This migration corrects the type mismatch defensively. Three cases:

* **Table does not exist** (production was at <0022 when 0022 was
  edited in place by this commit). No-op here; the corrected 0022
  will create the table with the right type on the next run.
* **Table exists with VARCHAR/TEXT column** (already-correct state,
  e.g. someone applied a previous hotfix). No-op here.
* **Table exists with UUID column** (somehow 0022 applied with the
  wrong type — should be impossible given the FK constraint, but
  defensive): drop the FK, ALTER COLUMN TYPE to VARCHAR(64) with
  USING cast, re-create the FK.

The in-place fix to migration 0022 (same commit) handles
clean-chain-from-empty builds. This migration handles already-
existing DBs that somehow advanced past 0022 with the broken
schema. Both are needed.

**Downgrade is intentionally a no-op.** Downgrading would restore
the broken UUID type, which Postgres would reject at the FK constraint.
There is no honest downgrade path.

Revision ID: 0027_1_flags_user_id_type
Revises: 0027_multi_agent_roles
Create Date: 2026-05-21

Why the ``0027_1_*`` numbering: this is a hotfix slotted between
``0027_multi_agent_roles`` and the future ``0028_approval_decision``
(reserved by the Phase 6.7.1 design doc + ADR 0015 + ROADMAP).
Sub-numbered identifier preserves the 6.7.1 expected slot while
keeping the alembic chain linear. Alembic accepts any non-empty
string as a revision identifier; the sub-numbered convention here
mirrors the Phase commit-level sub-numbering (Phase 5.F.1.4.a/b/c,
Phase 6.1.1.1, etc.).
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = "0027_1_flags_user_id_type"
down_revision = "0027_multi_agent_roles"
branch_labels = None
depends_on = None


_TABLE = "cognitive_layer_flags"
_COLUMN = "updated_by_user_id"
_NEW_LENGTH = 64


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    # Case 1: table doesn't exist yet (production is still at <0022).
    # The corrected migration 0022 will create the table with the right
    # type on next deploy; this migration is a no-op.
    if _TABLE not in inspector.get_table_names():
        return

    # Case 2: column type is already correct. Be tolerant of any
    # string-ish type (VARCHAR / TEXT / CHARACTER VARYING) since the
    # canonical fix uses VARCHAR(64) but a previous hand-fix might have
    # used a different string variant.
    cols = {c["name"]: c for c in inspector.get_columns(_TABLE)}
    if _COLUMN not in cols:
        # Defensive: column missing entirely (shouldn't happen). Nothing
        # to fix here; leave the schema alone and let downstream catch.
        return

    col_type_str = str(cols[_COLUMN]["type"]).upper()
    if any(token in col_type_str for token in ("VARCHAR", "STRING", "TEXT", "CHARACTER VARYING")):
        # Already corrected.
        return

    # Case 3: column exists with UUID type (or anything non-string). Fix it.
    # Step a: locate the FK constraint name (auto-generated name varies).
    fks = inspector.get_foreign_keys(_TABLE)
    fk_name = None
    for fk in fks:
        if _COLUMN in fk.get("constrained_columns", []):
            fk_name = fk["name"]
            break

    # Step b: drop the FK constraint so the column type change isn't
    # blocked by Postgres's "constraint cannot be implemented" check.
    if fk_name:
        op.drop_constraint(fk_name, _TABLE, type_="foreignkey")

    # Step c: ALTER COLUMN TYPE with explicit USING cast. UUID -> text
    # is a built-in PostgreSQL cast; for any other source type the cast
    # falls back to the column's textual representation.
    op.alter_column(
        _TABLE,
        _COLUMN,
        type_=sa.String(length=_NEW_LENGTH),
        existing_nullable=True,
        postgresql_using=f"{_COLUMN}::text",
    )

    # Step d: re-create the FK with the canonical auto-generated name.
    # PostgreSQL's default naming is "<table>_<column>_fkey".
    op.create_foreign_key(
        f"{_TABLE}_{_COLUMN}_fkey",
        _TABLE,
        "users",
        [_COLUMN],
        ["id"],
    )


def downgrade() -> None:
    # Intentional no-op. Downgrading would re-introduce the
    # UUID-vs-String FK type mismatch that Postgres rejects at the FK
    # constraint level. There is no honest downgrade path.
    #
    # If you genuinely need to roll back to the pre-0028 state, the
    # answer is: also downgrade past 0022 (drop the entire table) and
    # re-apply the (corrected) 0022 from scratch. This downgrade()
    # body is deliberately empty to signal that "downgrade to broken"
    # is not supported.
    pass
