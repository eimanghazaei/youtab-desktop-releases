"""Give memory a durable, append-only supersession substrate (ADR-0043).

A correction between two owner-scoped claims is recorded as a *supersession
edge* — from the superseded claim to the superseding one — carrying a confidence
and a versioned edge kind. The superseded claim row is never mutated or deleted;
this edge is the entire durable footprint of a correction, which is what makes
the correction non-destructive (distinct from erasure) and reversible.

Retention is enforced in the database, not by convention. A ``BEFORE DELETE OR
UPDATE`` trigger refuses to delete an edge and refuses to rewrite its
load-bearing columns; only the ``status`` currency flag may move
(``active`` -> ``reversed``) when a later supersession reverses this one. So a
direct attempt to destroy the record of a correction, through the ordinary
runtime role, is refused by the append-only control (ADR-0043 negative control).

Expand-only: this revision adds one new table and its guard and touches no
existing table. Downgrade removes the edge kind and confidence entirely while
every original claim survives intact — nothing here ever held claim content.

Migration-graph note
--------------------
This revision is stacked directly on the erasure/tombstone head it composes
with: ``down_revision`` is ``0078_a_forgotten_memory_is_gone`` (PR #362), so on
this branch there is exactly one Alembic head and the supersession substrate
sits immediately above the tombstone substrate. The two are independent —
supersession adds one new table and its append-only guard and touches no
tombstone column — but chaining here is what lets a single recall query conjoin
``recallable`` (erasure) and ``not_superseded`` (supersession) on one migrated
schema. The revision is proven on a dedicated PostgreSQL database (see
``tests/memory/test_memory_supersession_pg.py`` and the composed-semantics proof
in ``tests/memory/test_composed_recall_semantics_pg.py``); the integration owner
re-linearises the prefix if several CP-02 migrations land together.

Revision ID: 0084_memory_supersession
Revises: 0083_a_forgotten_memory_is_gone
Create Date: 2026-08-18
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0084_memory_supersession"
down_revision = "0083_a_forgotten_memory_is_gone"
branch_labels = None
depends_on = None


TABLE = "memory_supersession"
IX_SUPERSEDED = "ix_memory_supersession_superseded"
IX_SUPERSEDING = "ix_memory_supersession_superseding"

_TRIGGER_FUNCTION = "memory_supersession_append_only"
_TRIGGER = "trg_memory_supersession_append_only"

# The append-only guard. DELETE is always refused: a superseded edge is retained
# history, never destroyed. UPDATE may move only the ``status`` currency flag;
# every load-bearing fact of the correction (who superseded whom, with what
# confidence, under which edge-kind version) is immutable. ``provenance`` (json)
# and the scope/temporal metadata are intentionally not compared here — the
# guard pins the facts and the retention, not annotation.
_CREATE_FUNCTION_SQL = f"""
CREATE OR REPLACE FUNCTION {_TRIGGER_FUNCTION}() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION
            'memory_supersession is append-only: deleting a supersession edge is refused (superseded history is retained, not destroyed)';
    END IF;
    IF NEW.id IS DISTINCT FROM OLD.id
       OR NEW.tenant_id IS DISTINCT FROM OLD.tenant_id
       OR NEW.superseded_kind IS DISTINCT FROM OLD.superseded_kind
       OR NEW.superseded_id IS DISTINCT FROM OLD.superseded_id
       OR NEW.superseding_kind IS DISTINCT FROM OLD.superseding_kind
       OR NEW.superseding_id IS DISTINCT FROM OLD.superseding_id
       OR NEW.confidence IS DISTINCT FROM OLD.confidence
       OR NEW.edge_kind IS DISTINCT FROM OLD.edge_kind
       OR NEW.edge_kind_version IS DISTINCT FROM OLD.edge_kind_version
       OR NEW.created_at IS DISTINCT FROM OLD.created_at THEN
        RAISE EXCEPTION
            'memory_supersession edges are immutable except status; attempted to modify a locked column';
    END IF;
    RETURN NEW;
END;
$$;
"""

_CREATE_TRIGGER_SQL = f"""
CREATE TRIGGER {_TRIGGER}
BEFORE DELETE OR UPDATE ON {TABLE}
FOR EACH ROW EXECUTE FUNCTION {_TRIGGER_FUNCTION}();
"""

_DROP_TRIGGER_SQL = f"DROP TRIGGER IF EXISTS {_TRIGGER} ON {TABLE};"
_DROP_FUNCTION_SQL = f"DROP FUNCTION IF EXISTS {_TRIGGER_FUNCTION}();"


def upgrade() -> None:
    op.create_table(
        TABLE,
        sa.Column("id", sa.String(), primary_key=True, nullable=False),
        # Owner scope. An edge may never cross a tenant or workspace boundary.
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=True),
        sa.Column("workspace_id", sa.String(), nullable=True),
        # Endpoints. kind is the MemoryKind value ("episodic" / "reflective").
        sa.Column("superseded_kind", sa.String(), nullable=False),
        sa.Column("superseded_id", sa.String(), nullable=False),
        sa.Column("superseding_kind", sa.String(), nullable=False),
        sa.Column("superseding_id", sa.String(), nullable=False),
        # Resolution metadata: confidence + versioned edge-kind contract.
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("edge_kind", sa.String(), nullable=False, server_default="supersedes"),
        sa.Column("edge_kind_version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("status", sa.String(), nullable=False, server_default="active"),
        sa.Column("provenance", sa.JSON(), nullable=False),
        sa.Column("valid_from", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )

    # The recall-exclusion probe shape: (tenant, superseded_kind, superseded_id,
    # status). An index here speeds ranking without dropping retention (ND-11) —
    # superseded rows stay in their own tables, only excluded from the read.
    op.create_index(
        IX_SUPERSEDED,
        TABLE,
        ["tenant_id", "superseded_kind", "superseded_id", "status"],
    )
    op.create_index(
        IX_SUPERSEDING,
        TABLE,
        ["tenant_id", "superseding_kind", "superseding_id"],
    )

    op.execute(_CREATE_FUNCTION_SQL)
    op.execute(_CREATE_TRIGGER_SQL)


def downgrade() -> None:
    op.execute(_DROP_TRIGGER_SQL)
    op.execute(_DROP_FUNCTION_SQL)
    op.drop_index(IX_SUPERSEDING, table_name=TABLE)
    op.drop_index(IX_SUPERSEDED, table_name=TABLE)
    op.drop_table(TABLE)
