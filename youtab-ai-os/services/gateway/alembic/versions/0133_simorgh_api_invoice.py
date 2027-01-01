"""Issue immutable sequential Simorgh invoices beside verified funding.

Revision ID: 0133_simorgh_api_invoice
Revises: 0132_simorgh_purchase_billing_identity
"""

import sqlalchemy as sa
from alembic import op

revision = "0133_simorgh_api_invoice"
down_revision = "0132_simorgh_purchase_billing_identity"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "simorgh_api_invoices",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("purchase_id", sa.String(64), sa.ForeignKey("simorgh_api_purchases.id"),
                  nullable=False, unique=True),
        sa.Column("billing_account_id", sa.String(64), nullable=False),
        sa.Column("number", sa.Integer(), nullable=False, unique=True),
        sa.Column("snapshot", sa.JSON(), nullable=False),
        sa.Column("issued_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("number > 0", name="ck_simorgh_invoice_number_positive"),
    )
    op.create_index("ix_simorgh_api_invoices_billing_account_id", "simorgh_api_invoices",
                    ["billing_account_id"])
    op.execute("""
        CREATE FUNCTION simorgh_invoice_insert_only() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            RAISE EXCEPTION 'Simorgh invoice is immutable';
        END;
        $$
    """)
    op.execute("""
        CREATE TRIGGER simorgh_invoice_no_update_delete
        BEFORE UPDATE OR DELETE ON simorgh_api_invoices
        FOR EACH ROW EXECUTE FUNCTION simorgh_invoice_insert_only()
    """)


def downgrade() -> None:
    if op.get_bind().execute(sa.text("SELECT 1 FROM simorgh_api_invoices LIMIT 1")).first():
        raise RuntimeError("issued Simorgh invoices must not be erased")
    op.execute("DROP TRIGGER IF EXISTS simorgh_invoice_no_update_delete ON simorgh_api_invoices")
    op.execute("DROP FUNCTION IF EXISTS simorgh_invoice_insert_only()")
    op.drop_index("ix_simorgh_api_invoices_billing_account_id", table_name="simorgh_api_invoices")
    op.drop_table("simorgh_api_invoices")
