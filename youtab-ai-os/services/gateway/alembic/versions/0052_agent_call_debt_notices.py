"""agent call: hard call-balance floor + debt notices

Two owner rules that 0050 did not carry:

1. A tenant may not start a call below a fixed floor (EUR 1.00 by
   default), independent of the per-minute price. "One minute of
   credit" is not a safe threshold on its own — billing rounds up to a
   started minute, so a balance holding exactly one minute passes the
   check and then overruns a second into the next.

2. When a call does outrun its credit, the owner gets a work item
   carrying everything an invoice needs, captured at the moment of the
   overrun rather than joined months later.

Revision ID: 0052_agent_call_debt_notices
Revises: 0051_agent_call_wallet
"""

import sqlalchemy as sa
from alembic import op

revision = "0052_agent_call_debt_notices"
down_revision = "0051_agent_call_wallet"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "agent_call_pricing",
        sa.Column(
            "min_call_balance_cents",
            sa.Integer(),
            nullable=False,
            server_default="100",
        ),
    )

    op.create_table(
        "agent_call_debt_notices",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("org_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=True),
        sa.Column("call_id", sa.String(), nullable=True),
        # JSON copies, not foreign keys: an invoice must state who the
        # customer was and what the call was when the debt was incurred.
        sa.Column("user_snapshot", sa.JSON(), nullable=False),
        sa.Column("call_snapshot", sa.JSON(), nullable=False),
        sa.Column("debt_cents", sa.Integer(), nullable=False),
        sa.Column("balance_after_cents", sa.Integer(), nullable=False),
        sa.Column("charged_cents", sa.Integer(), nullable=False),
        sa.Column("currency", sa.String(length=3), nullable=False, server_default="EUR"),
        sa.Column(
            "invoice_email_sent", sa.Boolean(), nullable=False, server_default=sa.false()
        ),
        sa.Column("invoice_email_sent_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("invoice_email_error", sa.Text(), nullable=True),
        sa.Column("resolved", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        # One notice per call — a retried charge must not produce a
        # second invoice for the same minutes.
        sa.UniqueConstraint("call_id", name="uq_ac_debt_notice_call"),
    )
    # As in 0051: ORM-generated names, except the composite the model
    # declares itself.
    for name, cols in (
        ("ix_ac_debt_notice_org_created", ["org_id", "created_at"]),
        ("ix_agent_call_debt_notices_user_id", ["user_id"]),
        ("ix_agent_call_debt_notices_resolved", ["resolved"]),
        ("ix_agent_call_debt_notices_org_id", ["org_id"]),
        ("ix_agent_call_debt_notices_call_id", ["call_id"]),
    ):
        op.create_index(name, "agent_call_debt_notices", cols)


def downgrade() -> None:
    for name in (
        "ix_agent_call_debt_notices_call_id",
        "ix_agent_call_debt_notices_org_id",
        "ix_agent_call_debt_notices_resolved",
        "ix_agent_call_debt_notices_user_id",
        "ix_ac_debt_notice_org_created",
    ):
        op.drop_index(name, table_name="agent_call_debt_notices")
    op.drop_table("agent_call_debt_notices")
    op.drop_column("agent_call_pricing", "min_call_balance_cents")
