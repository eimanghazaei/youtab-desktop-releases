"""Record metered model proposals that code refuses as unverified tasks."""

import sqlalchemy as sa
from alembic import op

revision = "0123_chat_refused_engine_call"
down_revision = "0122_mfa_step_up_method"
branch_labels = None
depends_on = None

TABLE = "youtab_chat_engine_call"
CONSTRAINT = "ck_youtab_chat_engine_call_outcome"
OLD = "outcome IN ('answered', 'cancelled', 'empty', 'failed', 'reasoning_only')"
NEW = "outcome IN ('answered', 'cancelled', 'empty', 'failed', 'reasoning_only', 'refused')"


def upgrade() -> None:
    with op.batch_alter_table(TABLE) as batch:
        batch.drop_constraint(CONSTRAINT, type_="check")
        batch.create_check_constraint(CONSTRAINT, NEW)


def downgrade() -> None:
    ledger = sa.table(TABLE, sa.column("outcome", sa.String))
    count = op.get_bind().execute(
        sa.select(sa.func.count()).select_from(ledger).where(ledger.c.outcome == "refused")
    ).scalar_one()
    if count:
        raise RuntimeError("cannot discard refused model-call audit rows")
    with op.batch_alter_table(TABLE) as batch:
        batch.drop_constraint(CONSTRAINT, type_="check")
        batch.create_check_constraint(CONSTRAINT, OLD)
