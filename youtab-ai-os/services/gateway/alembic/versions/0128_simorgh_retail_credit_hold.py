"""Bind retail funding and atomic credit holds to governed usage."""

import sqlalchemy as sa
from alembic import op

revision = "0128_simorgh_retail_credit_hold"
down_revision = "0127_simorgh_retail_binding"
branch_labels = None
depends_on = None

CREDIT_TRIGGER_DDLS = (
    """
    CREATE FUNCTION usage_reservation_credit_immutable() RETURNS trigger AS $$
    BEGIN
      IF NEW.retail_currency IS DISTINCT FROM OLD.retail_currency
      OR NEW.retail_units_per_major IS DISTINCT FROM OLD.retail_units_per_major
      OR NEW.retail_reserved_units IS DISTINCT FROM OLD.retail_reserved_units THEN
        RAISE EXCEPTION 'usage reservation credit hold is immutable' USING ERRCODE = '0A000';
      END IF;
      RETURN NEW;
    END;
    $$ LANGUAGE plpgsql;
    """,
    """
    CREATE TRIGGER trg_usage_reservation_credit_immutable
    BEFORE UPDATE ON usage_reservations FOR EACH ROW
    EXECUTE FUNCTION usage_reservation_credit_immutable()
    """,
    """
    CREATE FUNCTION usage_credit_funding_immutable() RETURNS trigger AS $$
    BEGIN
      RAISE EXCEPTION 'usage credit funding is append-only' USING ERRCODE = '0A000';
    END;
    $$ LANGUAGE plpgsql;
    """,
    """
    CREATE TRIGGER trg_usage_credit_funding_immutable
    BEFORE UPDATE OR DELETE ON usage_credit_funding FOR EACH ROW
    EXECUTE FUNCTION usage_credit_funding_immutable()
    """,
    """
    CREATE FUNCTION usage_ledger_credit_matches_reservation()
    RETURNS trigger AS $$
    BEGIN
      IF NOT EXISTS (
        SELECT 1 FROM usage_reservations r
        WHERE r.id = NEW.reservation_id
          AND (
            (NEW.event_type = 'reserved' AND NEW.retail_delta_units = r.retail_reserved_units)
            OR (NEW.event_type IN ('released','expired','failed')
                AND NEW.retail_delta_units = -r.retail_reserved_units)
            OR (NEW.event_type NOT IN ('reserved','released','expired','failed')
                AND NEW.retail_delta_units = 0)
          )
      ) THEN
        RAISE EXCEPTION 'usage ledger credit delta differs from reservation hold'
          USING ERRCODE = '23514';
      END IF;
      RETURN NEW;
    END;
    $$ LANGUAGE plpgsql;
    """,
    """
    CREATE TRIGGER trg_usage_ledger_credit_matches_reservation
    BEFORE INSERT ON usage_ledger_events FOR EACH ROW
    EXECUTE FUNCTION usage_ledger_credit_matches_reservation()
    """,
)


def upgrade() -> None:
    if op.get_bind().execute(sa.text(
        "SELECT 1 FROM usage_reservations WHERE retail_commercial_version_id IS NOT NULL LIMIT 1"
    )).first():
        raise RuntimeError("Reconcile pre-credit retail reservations before enabling credit holds")

    op.create_table(
        "usage_credit_funding",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("billing_account_id", sa.String(64), nullable=False),
        sa.Column("product_id", sa.String(64), nullable=False),
        sa.Column("currency", sa.String(3), nullable=False),
        sa.Column("units_per_major", sa.BigInteger(), nullable=False),
        sa.Column("amount_units", sa.BigInteger(), nullable=False),
        sa.Column("source_kind", sa.String(24), nullable=False),
        sa.Column("source_ref", sa.String(128), nullable=False, unique=True),
        sa.Column("authorized_by", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("units_per_major > 0 AND amount_units > 0", name="ck_usage_credit_positive"),
        sa.CheckConstraint("source_kind IN ('owner_grant','verified_payment')", name="ck_usage_credit_source_kind"),
    )
    op.create_index(
        "ix_usage_credit_account", "usage_credit_funding",
        ["billing_account_id", "product_id", "currency"],
    )
    op.add_column("usage_reservations", sa.Column("retail_currency", sa.String(3)))
    op.add_column("usage_reservations", sa.Column("retail_units_per_major", sa.BigInteger()))
    op.add_column("usage_reservations", sa.Column(
        "retail_reserved_units", sa.BigInteger(), nullable=False, server_default="0"
    ))
    op.create_check_constraint(
        "ck_usage_reservation_retail_hold", "usage_reservations",
        "(retail_commercial_version_id IS NULL AND retail_currency IS NULL "
        "AND retail_units_per_major IS NULL AND retail_reserved_units = 0) OR "
        "(retail_commercial_version_id IS NOT NULL AND retail_currency IS NOT NULL "
        "AND retail_units_per_major > 0 AND retail_reserved_units > 0)",
    )
    op.add_column("usage_ledger_events", sa.Column(
        "retail_delta_units", sa.BigInteger(), nullable=False, server_default="0"
    ))
    op.create_check_constraint(
        "ck_usage_ledger_retail_delta", "usage_ledger_events",
        "(retail_commercial_version_id IS NOT NULL OR retail_delta_units = 0) AND "
        "((event_type = 'reserved' AND retail_delta_units >= 0) OR "
        "(event_type IN ('released','expired','failed') AND retail_delta_units <= 0) "
        "OR event_type IN ('settled','settled_late','adjusted'))",
    )
    if op.get_bind().dialect.name == "postgresql":
        for ddl in CREDIT_TRIGGER_DDLS:
            op.execute(ddl)


def downgrade() -> None:
    if op.get_bind().execute(sa.text(
        "SELECT 1 FROM usage_credit_funding LIMIT 1"
    )).first() or op.get_bind().execute(sa.text(
        "SELECT 1 FROM usage_reservations WHERE retail_reserved_units > 0 LIMIT 1"
    )).first():
        raise RuntimeError("Credit receipts and retail holds must be reconciled before downgrade")
    if op.get_bind().dialect.name == "postgresql":
        op.execute("DROP TRIGGER trg_usage_ledger_credit_matches_reservation ON usage_ledger_events")
        op.execute("DROP FUNCTION usage_ledger_credit_matches_reservation()")
        op.execute("DROP TRIGGER trg_usage_credit_funding_immutable ON usage_credit_funding")
        op.execute("DROP FUNCTION usage_credit_funding_immutable()")
        op.execute("DROP TRIGGER trg_usage_reservation_credit_immutable ON usage_reservations")
        op.execute("DROP FUNCTION usage_reservation_credit_immutable()")
    op.drop_constraint("ck_usage_ledger_retail_delta", "usage_ledger_events", type_="check")
    op.drop_column("usage_ledger_events", "retail_delta_units")
    op.drop_constraint("ck_usage_reservation_retail_hold", "usage_reservations", type_="check")
    for column in ("retail_reserved_units", "retail_units_per_major", "retail_currency"):
        op.drop_column("usage_reservations", column)
    op.drop_index("ix_usage_credit_account", table_name="usage_credit_funding")
    op.drop_table("usage_credit_funding")
