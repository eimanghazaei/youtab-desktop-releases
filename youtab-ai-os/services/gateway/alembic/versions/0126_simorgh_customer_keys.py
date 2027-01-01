"""Distinguish workspace-bound customer keys from legacy API credentials."""

import sqlalchemy as sa
from alembic import op

revision = "0126_simorgh_customer_keys"
down_revision = "0125_business_read_sub_lock"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("api_keys", sa.Column("key_kind", sa.String(), nullable=False, server_default="legacy"))
    op.add_column("api_keys", sa.Column("workspace_id", sa.String(length=128), nullable=True))
    op.add_column("api_keys", sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    if op.get_bind().execute(sa.text("SELECT 1 FROM api_keys WHERE key_kind <> 'legacy' LIMIT 1")).first():
        raise RuntimeError("Revoke and remove customer API keys before downgrading")
    op.drop_column("api_keys", "expires_at")
    op.drop_column("api_keys", "workspace_id")
    op.drop_column("api_keys", "key_kind")
