"""agent call: VAT on the per-minute price

The owner sets a NET price; the customer is charged that plus VAT (21%
in the Netherlands). Storing net keeps two different kinds of money
apart: commission is a cut of revenue, VAT is money that was never ours
and is owed to the tax authority.

Each call charge also records its own VAT split, so an invoice line can
be produced from the ledger row alone rather than re-derived from a
tariff that may have moved since.

Revision ID: 0053_agent_call_vat
Revises: 0052_agent_call_debt_notices
"""

import sqlalchemy as sa
from alembic import op

revision = "0053_agent_call_vat"
down_revision = "0052_agent_call_debt_notices"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "agent_call_pricing",
        sa.Column("vat_percent", sa.Integer(), nullable=False, server_default="21"),
    )
    op.add_column(
        "agent_call_wallet_transactions",
        sa.Column("vat_percent", sa.Integer(), nullable=True),
    )
    op.add_column(
        "agent_call_wallet_transactions",
        sa.Column("vat_cents", sa.Integer(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("agent_call_wallet_transactions", "vat_cents")
    op.drop_column("agent_call_wallet_transactions", "vat_percent")
    op.drop_column("agent_call_pricing", "vat_percent")
