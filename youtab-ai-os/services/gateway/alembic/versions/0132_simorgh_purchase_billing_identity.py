"""Freeze complete buyer and seller identity before Simorgh checkout.

Revision ID: 0132_simorgh_purchase_billing_identity
Revises: 0131_simorgh_api_purchases
"""

import sqlalchemy as sa
from alembic import op

revision = "0132_simorgh_purchase_billing_identity"
down_revision = "0131_simorgh_api_purchases"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if op.get_bind().execute(sa.text("SELECT 1 FROM simorgh_api_purchases LIMIT 1")).first():
        raise RuntimeError("existing Simorgh purchase intents need billing-identity reconciliation")
    op.add_column("simorgh_api_purchases", sa.Column("buyer_billing_identity", sa.JSON(), nullable=False))
    op.add_column("simorgh_api_purchases", sa.Column("seller_billing_identity", sa.JSON(), nullable=False))


def downgrade() -> None:
    if op.get_bind().execute(sa.text("SELECT 1 FROM simorgh_api_purchases LIMIT 1")).first():
        raise RuntimeError("billing identity must not be erased from a purchase")
    op.drop_column("simorgh_api_purchases", "seller_billing_identity")
    op.drop_column("simorgh_api_purchases", "buyer_billing_identity")
