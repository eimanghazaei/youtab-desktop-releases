"""Keep Owner-installed provider keys encrypted and separate from inventory."""

import sqlalchemy as sa
from alembic import op

revision = "0124_provider_credentials"
down_revision = "0123_chat_refused_engine_call"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "provider_credentials",
        sa.Column("provider_id", sa.String(length=64), primary_key=True),
        sa.Column("ciphertext", sa.Text(), nullable=False),
    )


def downgrade() -> None:
    table = sa.table("provider_credentials", sa.column("provider_id", sa.String))
    if op.get_bind().execute(sa.select(sa.func.count()).select_from(table)).scalar_one():
        raise RuntimeError("remove provider credentials before downgrading")
    op.drop_table("provider_credentials")
