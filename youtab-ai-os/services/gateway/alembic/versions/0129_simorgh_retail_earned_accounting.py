"""Reserve future retail charges in the existing immutable usage ledger."""

import sqlalchemy as sa
from alembic import op

revision = "0129_simorgh_retail_earned_accounting"
down_revision = "0128_simorgh_retail_credit_hold"
branch_labels = None
depends_on = None

EARNED_GUARD_SQL = """
CREATE OR REPLACE FUNCTION usage_ledger_credit_matches_reservation()
RETURNS trigger AS $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM usage_reservations r
    WHERE r.id = NEW.reservation_id
      AND (
        (NEW.event_type = 'reserved' AND NEW.retail_delta_units = r.retail_reserved_units)
        OR (NEW.event_type IN ('released','expired','failed')
            AND NEW.retail_delta_units = -r.retail_reserved_units)
        OR (NEW.event_type IN ('settled','settled_late')
            AND ((r.retail_commercial_version_id IS NULL AND NEW.retail_delta_units = 0)
                 OR (r.retail_commercial_version_id IS NOT NULL
                     AND NEW.retail_delta_units BETWEEN 1 AND r.retail_reserved_units)))
        OR (NEW.event_type = 'adjusted' AND NEW.retail_delta_units = 0)
      )
  ) THEN
    RAISE EXCEPTION 'usage ledger retail charge differs from reservation hold'
      USING ERRCODE = '23514';
  END IF;
  RETURN NEW;
END;
$$ LANGUAGE plpgsql;
"""


def upgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.execute(EARNED_GUARD_SQL)
        op.execute("CREATE UNIQUE INDEX uq_usage_ledger_retail_earned_once "
                   "ON usage_ledger_events (reservation_id) "
                   "WHERE retail_commercial_version_id IS NOT NULL "
                   "AND event_type IN ('settled','settled_late')")


def downgrade() -> None:
    if op.get_bind().execute(sa.text(
        "SELECT 1 FROM usage_ledger_events WHERE retail_commercial_version_id IS NOT NULL "
        "AND event_type IN ('settled','settled_late') LIMIT 1"
    )).first():
        raise RuntimeError("Earned retail charges must be reconciled before downgrade")
    if op.get_bind().dialect.name == "postgresql":
        op.execute("DROP INDEX uq_usage_ledger_retail_earned_once")
        from importlib.util import module_from_spec, spec_from_file_location
        from pathlib import Path

        path = Path(__file__).with_name("0128_simorgh_retail_credit_hold.py")
        spec = spec_from_file_location("prior_credit_hold", path)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        op.execute(module.CREDIT_TRIGGER_DDLS[4].replace(
            "CREATE FUNCTION", "CREATE OR REPLACE FUNCTION", 1,
        ))
