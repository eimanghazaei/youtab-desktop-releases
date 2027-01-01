"""add subscription renewal and cancel columns

Revision ID: 0062_subscription_renewal
Revises: 0061_2026_08_pricing_update

Adds the columns a recurring subscription needs:

* ``cancel_at_period_end`` — cancel-without-refund. When True the account keeps
  the package until ``current_period_end`` and then resolves to Free; the
  renewal worker skips it. Defaults False, so every existing row renews.
* ``billing_interval`` / ``currency`` — the terms the subscription was bought
  on, so the renewal worker can re-quote the current published price without
  guessing.
* ``mollie_customer_id`` / ``mollie_mandate_id`` — the Mollie customer + SEPA
  (or card) mandate the first payment created, used to charge subsequent
  periods. Nullable: a row that never paid (or paid before this migration)
  has no mandate and cannot be charged again.
"""

from alembic import op
import sqlalchemy as sa

revision = "0062_subscription_renewal"
down_revision = "0061_2026_08_pricing_update"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "subscriptions",
        sa.Column("cancel_at_period_end", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.add_column(
        "subscriptions",
        sa.Column("billing_interval", sa.String(16), nullable=False, server_default="monthly"),
    )
    op.add_column(
        "subscriptions",
        sa.Column("currency", sa.String(3), nullable=False, server_default="EUR"),
    )
    op.add_column(
        "subscriptions",
        sa.Column("mollie_customer_id", sa.String(64), nullable=True),
    )
    op.add_column(
        "subscriptions",
        sa.Column("mollie_mandate_id", sa.String(64), nullable=True),
    )
    op.add_column(
        "subscriptions",
        sa.Column("renewal_claimed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "subscriptions",
        sa.Column("renewal_payment_id", sa.String(64), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("subscriptions", "renewal_payment_id")
    op.drop_column("subscriptions", "renewal_claimed_at")
    op.drop_column("subscriptions", "mollie_mandate_id")
    op.drop_column("subscriptions", "mollie_customer_id")
    op.drop_column("subscriptions", "currency")
    op.drop_column("subscriptions", "billing_interval")
    op.drop_column("subscriptions", "cancel_at_period_end")
