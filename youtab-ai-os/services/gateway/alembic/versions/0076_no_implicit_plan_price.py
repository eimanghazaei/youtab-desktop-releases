"""Remove the legacy database-owned free monthly plan price.

Revision ID: 0074_no_implicit_plan_price
Revises: 0073_no_tariff_defaults
"""

from alembic import op

revision = "0076_no_implicit_plan_price"
down_revision = "0075_no_tariff_defaults"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.alter_column("plans", "price_monthly", server_default=None)


def downgrade() -> None:
    op.alter_column("plans", "price_monthly", server_default="0")
