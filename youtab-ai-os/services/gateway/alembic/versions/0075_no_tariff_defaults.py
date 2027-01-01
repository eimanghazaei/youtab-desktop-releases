"""Remove database-owned Agent Call tariff defaults.

Revision ID: 0073_no_tariff_defaults
Revises: 0072_commerce_tax_policy
"""

from alembic import op

revision = "0075_no_tariff_defaults"
down_revision = "0074_commerce_tax_policy"
branch_labels = None
depends_on = None


_LEGACY_DEFAULTS = {
    "commission_percent": "30",
    "min_topup_cents": "1000",
    "min_call_balance_cents": "100",
    "max_topup_cents": "50000",
    "vat_percent": "21",
}


def upgrade() -> None:
    for column in _LEGACY_DEFAULTS:
        op.alter_column("agent_call_pricing", column, server_default=None)


def downgrade() -> None:
    for column, value in _LEGACY_DEFAULTS.items():
        op.alter_column("agent_call_pricing", column, server_default=value)
