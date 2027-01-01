"""voice calls: tenant-scoped idempotency for billable placement

Revision ID: 0045_voice_call_idempotency
Revises: 0044_chat_lifecycle_runtime
"""

import sqlalchemy as sa
from alembic import op

revision = "0045_voice_call_idempotency"
down_revision = "0044_chat_lifecycle_runtime"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "voice_calls",
        sa.Column("idempotency_key", sa.String(length=128), nullable=True),
    )
    op.create_index(
        "uq_voice_calls_tenant_idempotency_key",
        "voice_calls",
        ["tenant_id", "idempotency_key"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index(
        "uq_voice_calls_tenant_idempotency_key",
        table_name="voice_calls",
    )
    op.drop_column("voice_calls", "idempotency_key")
