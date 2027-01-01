"""agent call wallet: invoice numbers on the ledger

Revision ID: 0057_agent_call_invoice_numbers
Revises: 0056_agent_call_wallet_per_user

A paid top-up is a supply, and a supply needs an invoice the customer can put
in their books. Nothing issued one: the only invoice in the wallet was for
debt (``agent_call_debt_notices``), raised when a call overran the balance.
A customer who paid EUR 10 got credit and no document at all.

Why the number lives here and not in a table of its own
-------------------------------------------------------
The invoice *is* the ledger row — same amount, same date, same customer, same
payment reference. A separate table would duplicate all of it and then have to
be kept in step with it, and the first time the two disagreed the books would
be wrong in a way nobody could reconcile. Three columns on the row that
already holds the money is the whole feature.

Why nullable, on a column that is legally required to be unbroken
-----------------------------------------------------------------
Most rows never carry a number, and that is the point. A pending top-up is not
a supply. A failed payment is not a supply — no money moved, no credit was
given — so it must not consume a number, because the Dutch requirement is that
the issued series has no holes in it. A number is allocated at the moment a
document is issued and never in advance, so "has an invoice_number" and "an
invoice exists" are the same statement.

``unique=True`` is the guarantee. Allocation reads the current maximum, and two
webhooks arriving together would otherwise both read the same one — Mollie
re-delivers by design. The constraint turns that race into an IntegrityError
the caller retries, rather than two customers holding invoice 0003336.

The series starts at 3336 because the Owner's existing bookkeeping already runs
to 3335; continuing it is what keeps their year unbroken.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0057_agent_call_invoice_numbers"
down_revision = "0056_agent_call_wallet_per_user"
branch_labels = None
depends_on = None

LEDGER = "agent_call_wallet_transactions"


def upgrade() -> None:
    op.add_column(LEDGER, sa.Column("invoice_number", sa.Integer(), nullable=True))
    op.add_column(
        LEDGER, sa.Column("invoice_email_sent_at", sa.DateTime(timezone=True), nullable=True)
    )
    op.add_column(LEDGER, sa.Column("invoice_email_error", sa.Text(), nullable=True))
    op.create_unique_constraint("uq_ac_wallet_tx_invoice_number", LEDGER, ["invoice_number"])


def downgrade() -> None:
    op.drop_constraint("uq_ac_wallet_tx_invoice_number", LEDGER, type_="unique")
    op.drop_column(LEDGER, "invoice_email_error")
    op.drop_column(LEDGER, "invoice_email_sent_at")
    op.drop_column(LEDGER, "invoice_number")
