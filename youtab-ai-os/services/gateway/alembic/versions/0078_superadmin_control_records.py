"""Add the versioned Owner control-plane record store.

Revision ID: 0078_superadmin_control_records
Revises: 0077_typed_effect_journal
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0078_superadmin_control_records"
down_revision = "0077_typed_effect_journal"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "superadmin_control_records",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("domain", sa.String(48), nullable=False),
        sa.Column("name", sa.String(128), nullable=False),
        sa.Column("kind", sa.String(48), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("config", sa.JSON(), nullable=False),
        sa.Column("created_by", sa.String(64), nullable=False),
        sa.Column("updated_by", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("domain", "name", name="uq_superadmin_control_domain_name"),
    )
    op.create_index("ix_superadmin_control_records_domain", "superadmin_control_records", ["domain"])
    op.create_index("ix_superadmin_control_records_status", "superadmin_control_records", ["status"])
    op.create_index(
        "ix_superadmin_control_domain_status",
        "superadmin_control_records",
        ["domain", "status"],
    )


def downgrade() -> None:
    op.drop_index("ix_superadmin_control_domain_status", table_name="superadmin_control_records")
    op.drop_index("ix_superadmin_control_records_status", table_name="superadmin_control_records")
    op.drop_index("ix_superadmin_control_records_domain", table_name="superadmin_control_records")
    op.drop_table("superadmin_control_records")
