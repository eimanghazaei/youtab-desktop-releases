"""Freeze customer Simorgh purchase intent before external payment.

Revision ID: 0131_simorgh_api_purchases
Revises: 0130_simorgh_retail_run_binding
"""

import sqlalchemy as sa
from alembic import op

revision = "0131_simorgh_api_purchases"
down_revision = "0130_simorgh_retail_run_binding"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "simorgh_api_purchases",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("billing_account_id", sa.String(64), nullable=False),
        sa.Column("payer_user_id", sa.String(64), nullable=False),
        sa.Column("idempotency_key", sa.String(128), nullable=False),
        sa.Column("request_fingerprint", sa.String(64), nullable=False),
        sa.Column("commercial_version_id", sa.String(64), nullable=False),
        sa.Column("commercial_digest", sa.String(64), nullable=False),
        sa.Column("tax_policy_version_id", sa.String(64), sa.ForeignKey("commerce_tax_policy_versions.id"), nullable=False),
        sa.Column("vat_basis_points", sa.Integer(), nullable=False),
        sa.Column("currency", sa.String(3), nullable=False),
        sa.Column("minor_units_per_major", sa.Integer(), nullable=False),
        sa.Column("credit_units_per_major", sa.BigInteger(), nullable=False),
        sa.Column("net_minor", sa.BigInteger(), nullable=False),
        sa.Column("vat_minor", sa.BigInteger(), nullable=False),
        sa.Column("gross_minor", sa.BigInteger(), nullable=False),
        sa.Column("credit_units", sa.BigInteger(), nullable=False),
        sa.Column("state", sa.String(16), nullable=False, server_default="pending"),
        sa.Column("provider_payment_id", sa.String(128), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("paid_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["commercial_version_id", "commercial_digest"],
            ["commercial_package_versions.id", "commercial_package_versions.config_digest"],
            name="fk_simorgh_purchase_commercial_version",
        ),
        sa.UniqueConstraint("billing_account_id", "idempotency_key", name="uq_simorgh_purchase_account_retry"),
        sa.UniqueConstraint("provider_payment_id", name="uq_simorgh_purchase_provider_payment"),
        sa.CheckConstraint("state IN ('pending','paid','failed','refunded')", name="ck_simorgh_purchase_state"),
        sa.CheckConstraint("vat_basis_points BETWEEN 0 AND 10000", name="ck_simorgh_purchase_vat"),
        sa.CheckConstraint(
            "minor_units_per_major > 0 AND credit_units_per_major > 0 AND net_minor > 0 "
            "AND vat_minor >= 0 AND gross_minor = net_minor + vat_minor AND credit_units > 0",
            name="ck_simorgh_purchase_amounts",
        ),
    )
    op.create_index("ix_simorgh_api_purchases_billing_account_id", "simorgh_api_purchases", ["billing_account_id"])
    op.create_index(
        "ix_simorgh_purchase_account_created", "simorgh_api_purchases", ["billing_account_id", "created_at"],
    )
    op.execute("""
        CREATE FUNCTION simorgh_purchase_frozen() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            IF (to_jsonb(NEW) - 'state' - 'provider_payment_id' - 'paid_at')
               IS DISTINCT FROM
               (to_jsonb(OLD) - 'state' - 'provider_payment_id' - 'paid_at') THEN
                RAISE EXCEPTION 'Simorgh purchase authority is immutable';
            END IF;
            RETURN NEW;
        END;
        $$
    """)
    op.execute("""
        CREATE TRIGGER simorgh_purchase_frozen_update
        BEFORE UPDATE ON simorgh_api_purchases
        FOR EACH ROW EXECUTE FUNCTION simorgh_purchase_frozen()
    """)


def downgrade() -> None:
    bind = op.get_bind()
    if bind.execute(sa.text("SELECT 1 FROM simorgh_api_purchases LIMIT 1")).first():
        raise RuntimeError("Simorgh purchases must be reconciled before downgrade")
    op.execute("DROP TRIGGER IF EXISTS simorgh_purchase_frozen_update ON simorgh_api_purchases")
    op.execute("DROP FUNCTION IF EXISTS simorgh_purchase_frozen()")
    op.drop_index("ix_simorgh_purchase_account_created", table_name="simorgh_api_purchases")
    op.drop_index("ix_simorgh_api_purchases_billing_account_id", table_name="simorgh_api_purchases")
    op.drop_table("simorgh_api_purchases")
