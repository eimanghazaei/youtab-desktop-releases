"""Persist immutable per-candidate ordering for Learning contributions."""

from __future__ import annotations

from alembic import op


revision = "0119_contribution_sequence"
down_revision = "0118_memory_claim_maintenance_grants"
branch_labels = None
depends_on = None


_TABLE = "learning_contribution_lineage"


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return

    # Keep Alembic bookkeeping compatible with the 36-character 0118
    # down-revision, including create_all + stamp-head migration sandboxes.
    op.execute("ALTER TABLE IF EXISTS alembic_version ALTER COLUMN version_num TYPE varchar(64)")
    op.execute(f"ALTER TABLE {_TABLE} ADD COLUMN contribution_sequence integer")
    op.execute(f"ALTER TABLE {_TABLE} ADD COLUMN contribution_batch_offset integer")
    op.execute(f"ALTER TABLE {_TABLE} ADD COLUMN contribution_batch_length integer")
    op.execute(f"ALTER TABLE {_TABLE} ADD COLUMN contribution_batch_digest varchar(64)")
    # 0110 made lineage rows append-only. Temporarily suspend that exact
    # trigger only for this deterministic one-time backfill, then restore it
    # before exposing the new sequence as authoritative.
    op.execute(
        """
        DO $$
        BEGIN
          IF EXISTS (
            SELECT 1 FROM pg_trigger
             WHERE tgrelid = 'learning_contribution_lineage'::regclass
               AND tgname = 'learning_contribution_lineage_append_only'
               AND NOT tgisinternal
          ) THEN
            ALTER TABLE learning_contribution_lineage
              DISABLE TRIGGER learning_contribution_lineage_append_only;
          END IF;
        END
        $$
        """
    )
    # 0110 put FORCE ROW LEVEL SECURITY on this table, and its policies grant
    # visibility only to a tenant-scoped learning principal (via current_setting).
    # Migrations run as the NOBYPASSRLS owner youtab_migrator with no such
    # request context, so under FORCE RLS the backfill's SELECT/UPDATE sees ZERO
    # rows — leaving every contribution_sequence NULL and aborting the SET NOT
    # NULL below on real data (a superuser sandbox never reproduces it). Let the
    # table owner bypass RLS for this one deterministic backfill, then restore
    # FORCE. Transactional, so a failure rolls the FORCE state back too.
    op.execute(f"ALTER TABLE {_TABLE} NO FORCE ROW LEVEL SECURITY")
    op.execute(
        """
        -- A legacy production relation can contain rows whose logical
        -- contribution_id is NULL.  Backfill by physical row identity rather
        -- than that nullable logical key.  tableoid scopes ctid when the
        -- relation is partitioned, while MATERIALIZED ensures the identity is
        -- captured before this UPDATE writes a new tuple version.
        WITH ranked AS MATERIALIZED (
          SELECT tableoid AS table_oid,
                 ctid AS row_locator,
                 row_number() OVER (
                   PARTITION BY tenant_id, candidate_id
                   ORDER BY created_at, contribution_id, tableoid, ctid
                 ) - 1 AS contribution_sequence
            FROM learning_contribution_lineage
        )
        UPDATE learning_contribution_lineage AS target
           SET contribution_sequence = ranked.contribution_sequence,
               contribution_batch_offset = ranked.contribution_sequence,
               contribution_batch_length = 1,
               contribution_batch_digest = target.contribution_digest
          FROM ranked
         WHERE target.tableoid = ranked.table_oid
           AND target.ctid = ranked.row_locator
        """
    )
    # Restore FORCE RLS immediately after the backfill, before the columns are
    # exposed as authoritative.
    op.execute(f"ALTER TABLE {_TABLE} FORCE ROW LEVEL SECURITY")
    op.execute(
        """
        DO $$
        BEGIN
          IF EXISTS (
            SELECT 1 FROM pg_trigger
             WHERE tgrelid = 'learning_contribution_lineage'::regclass
               AND tgname = 'learning_contribution_lineage_append_only'
               AND NOT tgisinternal
          ) THEN
            ALTER TABLE learning_contribution_lineage
              ENABLE TRIGGER learning_contribution_lineage_append_only;
          END IF;
        END
        $$
        """
    )
    op.execute(f"ALTER TABLE {_TABLE} ALTER COLUMN contribution_sequence SET NOT NULL")
    op.execute(f"ALTER TABLE {_TABLE} ALTER COLUMN contribution_batch_offset SET NOT NULL")
    op.execute(f"ALTER TABLE {_TABLE} ALTER COLUMN contribution_batch_length SET NOT NULL")
    op.execute(f"ALTER TABLE {_TABLE} ALTER COLUMN contribution_batch_digest SET NOT NULL")
    op.execute(
        f"ALTER TABLE {_TABLE} ADD CONSTRAINT ck_learning_contribution_sequence_nonnegative "
        "CHECK (contribution_sequence >= 0)"
    )
    op.execute(
        f"ALTER TABLE {_TABLE} ADD CONSTRAINT uq_learning_contribution_candidate_sequence "
        "UNIQUE (tenant_id, candidate_id, contribution_sequence)"
    )
    op.execute(
        f"ALTER TABLE {_TABLE} ADD CONSTRAINT ck_learning_contribution_batch_bounds "
        "CHECK (contribution_batch_offset >= 0 AND contribution_batch_length BETWEEN 1 AND 256)"
    )
    op.execute(
        f"ALTER TABLE {_TABLE} ADD CONSTRAINT ck_learning_contribution_batch_membership "
        "CHECK (contribution_sequence >= contribution_batch_offset AND "
        "contribution_sequence < contribution_batch_offset + contribution_batch_length)"
    )
    op.execute(
        f"ALTER TABLE {_TABLE} ADD CONSTRAINT ck_learning_contribution_batch_digest "
        "CHECK (contribution_batch_digest ~ '^[0-9a-f]{64}$')"
    )
    op.execute(
        """
        CREATE FUNCTION learning_contribution_sequence_assign()
        RETURNS trigger LANGUAGE plpgsql AS $$
        DECLARE
          expected_sequence integer;
        BEGIN
          PERFORM pg_advisory_xact_lock(
            hashtextextended(
              NEW.tenant_id || '|' || NEW.candidate_id || '|contributions', 0
            )
          );
          SELECT COALESCE(MAX(contribution_sequence), -1) + 1
            INTO expected_sequence
            FROM learning_contribution_lineage
           WHERE tenant_id = NEW.tenant_id
             AND candidate_id = NEW.candidate_id;
          IF NEW.contribution_sequence IS NULL THEN
            NEW.contribution_sequence := expected_sequence;
          ELSIF NEW.contribution_sequence <> expected_sequence THEN
            RAISE EXCEPTION 'contribution_sequence_out_of_order';
          END IF;
          IF NEW.contribution_batch_offset IS NULL
             AND NEW.contribution_batch_length IS NULL
             AND NEW.contribution_batch_digest IS NULL THEN
            NEW.contribution_batch_offset := NEW.contribution_sequence;
            NEW.contribution_batch_length := 1;
            NEW.contribution_batch_digest := NEW.contribution_digest;
          ELSIF NEW.contribution_batch_offset IS NULL
             OR NEW.contribution_batch_length IS NULL
             OR NEW.contribution_batch_digest IS NULL THEN
            RAISE EXCEPTION 'contribution_batch_receipt_incomplete';
          END IF;
          RETURN NEW;
        END
        $$
        """
    )
    op.execute(
        """
        CREATE TRIGGER learning_contribution_sequence_before_insert
        BEFORE INSERT ON learning_contribution_lineage
        FOR EACH ROW EXECUTE FUNCTION learning_contribution_sequence_assign()
        """
    )


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return

    # Alembic records down_revision only after this body returns. A database
    # produced by create_all + stamp head still has the default VARCHAR(32),
    # which cannot hold ``0118_memory_claim_maintenance_grants``.
    op.execute("ALTER TABLE IF EXISTS alembic_version ALTER COLUMN version_num TYPE varchar(64)")
    op.execute(
        "DROP TRIGGER IF EXISTS learning_contribution_sequence_before_insert "
        "ON learning_contribution_lineage"
    )
    op.execute("DROP FUNCTION IF EXISTS learning_contribution_sequence_assign()")
    op.execute(f"ALTER TABLE {_TABLE} DROP CONSTRAINT uq_learning_contribution_candidate_sequence")
    op.execute(f"ALTER TABLE {_TABLE} DROP CONSTRAINT ck_learning_contribution_batch_digest")
    op.execute(f"ALTER TABLE {_TABLE} DROP CONSTRAINT ck_learning_contribution_batch_membership")
    op.execute(f"ALTER TABLE {_TABLE} DROP CONSTRAINT ck_learning_contribution_batch_bounds")
    op.execute(
        f"ALTER TABLE {_TABLE} DROP CONSTRAINT ck_learning_contribution_sequence_nonnegative"
    )
    op.execute(f"ALTER TABLE {_TABLE} DROP COLUMN contribution_batch_digest")
    op.execute(f"ALTER TABLE {_TABLE} DROP COLUMN contribution_batch_length")
    op.execute(f"ALTER TABLE {_TABLE} DROP COLUMN contribution_batch_offset")
    op.execute(f"ALTER TABLE {_TABLE} DROP COLUMN contribution_sequence")
