"""Bind optional customer retail price evidence to the existing usage ledger."""

import sqlalchemy as sa
from alembic import op

revision = "0127_simorgh_retail_binding"
down_revision = "0126_simorgh_customer_keys"
branch_labels = None
depends_on = None

RETAIL_LEDGER_TRIGGER_DDLS = (
    """
    CREATE FUNCTION usage_ledger_retail_matches_reservation()
    RETURNS trigger AS $$
    BEGIN
      IF NOT EXISTS (
        SELECT 1 FROM usage_reservations r
        WHERE r.id = NEW.reservation_id
          AND r.retail_commercial_version_id IS NOT DISTINCT FROM NEW.retail_commercial_version_id
          AND r.retail_commercial_digest IS NOT DISTINCT FROM NEW.retail_commercial_digest
      ) THEN
        RAISE EXCEPTION 'usage ledger retail binding differs from reservation'
          USING ERRCODE = '23514';
      END IF;
      RETURN NEW;
    END;
    $$ LANGUAGE plpgsql;
    """,
    "CREATE TRIGGER trg_usage_ledger_retail_matches_reservation "
    "BEFORE INSERT ON usage_ledger_events FOR EACH ROW "
    "EXECUTE FUNCTION usage_ledger_retail_matches_reservation()",
)


def reservation_guard_ddl(*, retail: bool) -> str:
    retail_checks = """
              OR NEW.retail_commercial_version_id IS DISTINCT FROM OLD.retail_commercial_version_id
              OR NEW.retail_commercial_digest IS DISTINCT FROM OLD.retail_commercial_digest
    """ if retail else ""
    return f"""
        CREATE OR REPLACE FUNCTION usage_reservation_authority_immutable()
        RETURNS trigger AS $$
        BEGIN
          IF NEW.billing_account_id IS DISTINCT FROM OLD.billing_account_id
          OR NEW.tenant_id IS DISTINCT FROM OLD.tenant_id
          OR NEW.product_id IS DISTINCT FROM OLD.product_id
          OR NEW.profile_id IS DISTINCT FROM OLD.profile_id
          OR NEW.entitlement_version_id IS DISTINCT FROM OLD.entitlement_version_id
          OR NEW.pricing_policy_id IS DISTINCT FROM OLD.pricing_policy_id
          OR NEW.pricing_policy_version IS DISTINCT FROM OLD.pricing_policy_version
          {retail_checks}
          OR NEW.binding_version IS DISTINCT FROM OLD.binding_version
          OR NEW.authorized_engine_ids::text IS DISTINCT FROM OLD.authorized_engine_ids::text
          OR NEW.engine_id IS DISTINCT FROM OLD.engine_id
          OR NEW.idempotency_key IS DISTINCT FROM OLD.idempotency_key
          OR NEW.request_fingerprint IS DISTINCT FROM OLD.request_fingerprint
          OR NEW.metering IS DISTINCT FROM OLD.metering
          OR NEW.created_at IS DISTINCT FROM OLD.created_at
          THEN
            RAISE EXCEPTION 'usage_reservations reserve-time authority is immutable'
              USING ERRCODE = '0A000';
          END IF;
          RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
        """


def _reservation_guard(*, retail: bool) -> None:
    op.execute(reservation_guard_ddl(retail=retail))


def upgrade() -> None:
    op.create_unique_constraint(
        "uq_commercial_version_id_digest", "commercial_package_versions", ["id", "config_digest"]
    )
    for table in ("usage_reservations", "usage_ledger_events"):
        op.add_column(table, sa.Column("retail_commercial_version_id", sa.String(64)))
        op.add_column(table, sa.Column("retail_commercial_digest", sa.String(64)))
        op.create_check_constraint(
            f"ck_{'usage_reservation' if table == 'usage_reservations' else 'usage_ledger'}_retail_pair",
            table,
            "(retail_commercial_version_id IS NULL) = (retail_commercial_digest IS NULL)",
        )
        op.create_foreign_key(
            f"fk_{'usage_reservation' if table == 'usage_reservations' else 'usage_ledger'}_retail_version",
            table,
            "commercial_package_versions",
            ["retail_commercial_version_id", "retail_commercial_digest"],
            ["id", "config_digest"],
        )
    op.create_unique_constraint(
        "uq_usage_reservation_retail_binding",
        "usage_reservations",
        ["id", "retail_commercial_version_id", "retail_commercial_digest"],
    )
    op.create_foreign_key(
        "fk_usage_ledger_retail_reservation",
        "usage_ledger_events",
        "usage_reservations",
        ["reservation_id", "retail_commercial_version_id", "retail_commercial_digest"],
        ["id", "retail_commercial_version_id", "retail_commercial_digest"],
    )
    if op.get_bind().dialect.name == "postgresql":
        _reservation_guard(retail=True)
        for ddl in RETAIL_LEDGER_TRIGGER_DDLS:
            op.execute(ddl)


def downgrade() -> None:
    if op.get_bind().execute(
        sa.text("SELECT 1 FROM usage_reservations WHERE retail_commercial_version_id IS NOT NULL LIMIT 1")
    ).first():
        raise RuntimeError("Retail reservations must be reconciled before downgrading")
    if op.get_bind().dialect.name == "postgresql":
        op.execute(
            "DROP TRIGGER trg_usage_ledger_retail_matches_reservation ON usage_ledger_events"
        )
        op.execute("DROP FUNCTION usage_ledger_retail_matches_reservation()")
        _reservation_guard(retail=False)
    op.drop_constraint("fk_usage_ledger_retail_reservation", "usage_ledger_events", type_="foreignkey")
    op.drop_constraint("uq_usage_reservation_retail_binding", "usage_reservations", type_="unique")
    for table in ("usage_ledger_events", "usage_reservations"):
        prefix = "usage_reservation" if table == "usage_reservations" else "usage_ledger"
        op.drop_constraint(f"fk_{prefix}_retail_version", table, type_="foreignkey")
        op.drop_constraint(f"ck_{prefix}_retail_pair", table, type_="check")
        op.drop_column(table, "retail_commercial_digest")
        op.drop_column(table, "retail_commercial_version_id")
    op.drop_constraint("uq_commercial_version_id_digest", "commercial_package_versions", type_="unique")
