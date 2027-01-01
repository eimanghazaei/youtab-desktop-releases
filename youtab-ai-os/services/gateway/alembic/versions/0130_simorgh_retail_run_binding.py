"""One immutable retail reservation per durable Brain run, across all accounts."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import sqlalchemy as sa
from alembic import op

revision = "0130_simorgh_retail_run_binding"
down_revision = "0129_simorgh_retail_earned_accounting"
branch_labels = None
depends_on = None


def _prior_guard():
    path = Path(__file__).with_name("0127_simorgh_retail_ledger_binding.py")
    spec = spec_from_file_location("prior_retail_guard", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.reservation_guard_ddl(retail=True)


def run_guard_ddl():
    prior = _prior_guard()
    marker = "OR NEW.request_fingerprint IS DISTINCT FROM OLD.request_fingerprint"
    if prior.count(marker) != 1:
        raise RuntimeError("prior reservation authority guard changed")
    return prior.replace(
        marker,
        "OR NEW.correlation_id IS DISTINCT FROM OLD.correlation_id\n"
        "          OR NEW.principal_user_id IS DISTINCT FROM OLD.principal_user_id\n"
        f"          {marker}",
        1,
    )


def upgrade() -> None:
    op.create_check_constraint(
        "ck_usage_reservation_retail_run_required", "usage_reservations",
        "retail_commercial_version_id IS NULL OR "
        "(correlation_id IS NOT NULL AND principal_user_id IS NOT NULL)",
    )
    op.create_index(
        "uq_usage_reservation_retail_run", "usage_reservations", ["correlation_id"],
        unique=True, postgresql_where=sa.text("retail_commercial_version_id IS NOT NULL"),
    )
    if op.get_bind().dialect.name == "postgresql":
        op.execute(run_guard_ddl())


def downgrade() -> None:
    if op.get_bind().execute(sa.text(
        "SELECT 1 FROM usage_reservations WHERE retail_commercial_version_id IS NOT NULL LIMIT 1"
    )).first():
        raise RuntimeError("Retail run bindings must be reconciled before downgrade")
    if op.get_bind().dialect.name == "postgresql":
        op.execute(_prior_guard())
    op.drop_index("uq_usage_reservation_retail_run", table_name="usage_reservations")
    op.drop_constraint(
        "ck_usage_reservation_retail_run_required", "usage_reservations", type_="check"
    )
