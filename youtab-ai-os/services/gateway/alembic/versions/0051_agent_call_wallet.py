"""agent call: prepaid wallet, owner-set tariff, commission ledger

No package grants calling. A tenant tops up (min €10), Youtab keeps a
commission, and the remainder buys talk time at the per-minute price the
owner sets in the superadmin panel. The customer is shown minutes; the
schema stores cents, because minutes are derived from a tariff that
moves.

Seeds one tariff row so a fresh deployment has a defined price instead
of a NULL one: €1.00/min, 30% commission, €10 minimum. The owner
changes it from the panel, which appends a new active row rather than
updating this one.

Revision ID: 0051_agent_call_wallet
Revises: 0050_voice_call_instructions

MERGE NOTE — `feat/usage-ledger-and-reservation` carries its own
0048_usage_ledger_and_pricing on the same lineage. Whichever branch
merges second re-points its down_revision. See 0049 for the detail.
"""

import uuid
from datetime import UTC, datetime

import sqlalchemy as sa
from alembic import op

revision = "0051_agent_call_wallet"
down_revision = "0050_voice_call_instructions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    pricing = op.create_table(
        "agent_call_pricing",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("price_cents_per_minute", sa.Integer(), nullable=False),
        sa.Column("commission_percent", sa.Integer(), nullable=False, server_default="30"),
        sa.Column("min_topup_cents", sa.Integer(), nullable=False, server_default="1000"),
        sa.Column("max_topup_cents", sa.Integer(), nullable=False, server_default="50000"),
        sa.Column("currency", sa.String(length=3), nullable=False, server_default="EUR"),
        sa.Column("active", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column("created_by", sa.String(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index("ix_agent_call_pricing_active", "agent_call_pricing", ["active"])

    # A deployment with no tariff cannot price a call, and the failure
    # would surface as a division by zero at dial time. Seed a defined
    # one instead.
    op.bulk_insert(
        pricing,
        [
            {
                "id": f"acp_{uuid.uuid5(uuid.NAMESPACE_URL, 'youtab/agent-call/tariff/v1').hex}",
                "price_cents_per_minute": 100,
                "commission_percent": 30,
                "min_topup_cents": 1000,
                "max_topup_cents": 50000,
                "currency": "EUR",
                "active": True,
                "note": "Seed tariff — EUR 1.00/min, 30% commission, EUR 10 minimum.",
                "created_by": "migration/0050",
                "created_at": datetime(2026, 8, 5, tzinfo=UTC),
            }
        ],
    )

    op.create_table(
        "agent_call_wallets",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("org_id", sa.String(), nullable=False),
        sa.Column("balance_cents", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("currency", sa.String(length=3), nullable=False, server_default="EUR"),
        sa.Column("lifetime_topup_cents", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "lifetime_commission_cents", sa.Integer(), nullable=False, server_default="0"
        ),
        sa.Column("lifetime_spent_cents", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index(
        "ix_agent_call_wallets_org_id", "agent_call_wallets", ["org_id"], unique=True
    )

    op.create_table(
        "agent_call_wallet_transactions",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("wallet_id", sa.String(), nullable=False),
        sa.Column("org_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=True),
        sa.Column("kind", sa.String(length=16), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="pending"),
        sa.Column("gross_cents", sa.Integer(), nullable=True),
        sa.Column("commission_cents", sa.Integer(), nullable=True),
        sa.Column("amount_cents", sa.Integer(), nullable=False),
        sa.Column("currency", sa.String(length=3), nullable=False, server_default="EUR"),
        sa.Column("balance_after_cents", sa.Integer(), nullable=True),
        sa.Column("provider", sa.String(length=32), nullable=True),
        sa.Column("provider_payment_id", sa.String(length=64), nullable=True),
        sa.Column("call_id", sa.String(), nullable=True),
        sa.Column("billed_seconds", sa.Integer(), nullable=True),
        sa.Column("price_cents_per_minute", sa.Integer(), nullable=True),
        sa.Column("commission_percent", sa.Integer(), nullable=True),
        sa.Column("description", sa.String(length=255), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        # Mollie re-delivers webhooks; one credit per payment.
        sa.UniqueConstraint("provider_payment_id", name="uq_ac_wallet_tx_payment"),
        # Twilio re-posts status callbacks; one charge per call.
        sa.UniqueConstraint("call_id", "kind", name="uq_ac_wallet_tx_call_kind"),
    )
    # Names follow what SQLAlchemy generates for the ORM columns, except
    # the composite, which the model declares explicitly. The CI sandbox
    # builds the schema with create_all and then runs downgrade(), so a
    # name invented here drops an index that never existed.
    for name, cols in (
        ("ix_agent_call_wallet_transactions_wallet_id", ["wallet_id"]),
        ("ix_ac_wallet_tx_org_created", ["org_id", "created_at"]),
        ("ix_agent_call_wallet_transactions_call_id", ["call_id"]),
        ("ix_agent_call_wallet_transactions_provider_payment_id", ["provider_payment_id"]),
        ("ix_agent_call_wallet_transactions_user_id", ["user_id"]),
        ("ix_agent_call_wallet_transactions_org_id", ["org_id"]),
    ):
        op.create_index(name, "agent_call_wallet_transactions", cols)


def downgrade() -> None:
    for name in (
        "ix_agent_call_wallet_transactions_org_id",
        "ix_agent_call_wallet_transactions_user_id",
        "ix_agent_call_wallet_transactions_provider_payment_id",
        "ix_agent_call_wallet_transactions_call_id",
        "ix_ac_wallet_tx_org_created",
        "ix_agent_call_wallet_transactions_wallet_id",
    ):
        op.drop_index(name, table_name="agent_call_wallet_transactions")
    op.drop_table("agent_call_wallet_transactions")
    op.drop_index("ix_agent_call_wallets_org_id", table_name="agent_call_wallets")
    op.drop_table("agent_call_wallets")
    op.drop_index("ix_agent_call_pricing_active", table_name="agent_call_pricing")
    op.drop_table("agent_call_pricing")
