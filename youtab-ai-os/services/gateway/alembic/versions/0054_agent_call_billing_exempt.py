"""agent call: billing-exempt wallets

The owner's own account, demos, support callbacks — calls that are
placed and metered but never charged, with the credit gate skipped.

A flag on the wallet rather than a check on the auth role, deliberately.
Administering the platform and calling for free are different decisions;
coupling them means the day a second super-admin is created, unlimited
free calling is created with them. Exemption is granted per account and
is visible in the owner panel.

Exempt calls still write a ledger row at the real tariff — the call
still cost carrier minutes and model time, and that number has to be
visible even when nobody is billed for it. The row uses a distinct kind
so giveaway usage never lands in revenue figures.

Revision ID: 0054_agent_call_billing_exempt
Revises: 0053_agent_call_vat
"""

import sqlalchemy as sa
from alembic import op

revision = "0054_agent_call_billing_exempt"
down_revision = "0053_agent_call_vat"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "agent_call_wallets",
        sa.Column(
            "billing_exempt", sa.Boolean(), nullable=False, server_default=sa.false()
        ),
    )
    op.create_index(
        "ix_agent_call_wallets_billing_exempt",
        "agent_call_wallets",
        ["billing_exempt"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_agent_call_wallets_billing_exempt", table_name="agent_call_wallets"
    )
    op.drop_column("agent_call_wallets", "billing_exempt")
