"""Add immutable Owner-controlled commerce VAT policy.

Revision ID: 0072_commerce_tax_policy
Revises: 0071_youtab_chat_ep0_flag
"""

from alembic import op
import sqlalchemy as sa

revision = "0074_commerce_tax_policy"
down_revision = "0073_bound_effect_approvals"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "commerce_tax_policy_versions",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("product_id", sa.String(length=64), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("vat_basis_points", sa.Integer(), nullable=False),
        sa.Column("effective_from", sa.DateTime(timezone=True), nullable=False),
        sa.Column("effective_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="enabled"),
        sa.Column("provenance_ref", sa.String(length=255), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("version > 0", name="ck_commerce_tax_version_positive"),
        sa.CheckConstraint(
            "vat_basis_points >= 0 AND vat_basis_points <= 10000",
            name="ck_commerce_tax_vat_range",
        ),
        sa.CheckConstraint("status IN ('enabled','retired')", name="ck_commerce_tax_status"),
    )
    op.create_index(
        "ix_commerce_tax_policy_versions_product_id",
        "commerce_tax_policy_versions",
        ["product_id"],
    )
    op.create_index(
        "uq_commerce_tax_product_version",
        "commerce_tax_policy_versions",
        ["product_id", "version"],
        unique=True,
    )
    op.create_index(
        "uq_commerce_tax_single_active",
        "commerce_tax_policy_versions",
        ["product_id"],
        unique=True,
        postgresql_where=sa.text("effective_until IS NULL AND status = 'enabled'"),
        sqlite_where=sa.text("effective_until IS NULL AND status = 'enabled'"),
    )
    op.execute(
        sa.text(
            "INSERT INTO commerce_tax_policy_versions "
            "(id, product_id, version, vat_basis_points, effective_from, effective_until, "
            "status, provenance_ref, created_at) VALUES "
            "('ctpv_youtab_v1', 'youtab', 1, 2100, CURRENT_TIMESTAMP, NULL, "
            "'enabled', 'migration/legacy-vat-21-percent', CURRENT_TIMESTAMP)"
        )
    )


def downgrade() -> None:
    op.drop_table("commerce_tax_policy_versions")
