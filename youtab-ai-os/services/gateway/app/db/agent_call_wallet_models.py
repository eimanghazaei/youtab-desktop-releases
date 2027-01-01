"""Prepaid Agent Call wallet — money in, minutes out.

The product rule this schema encodes
------------------------------------
No package grants calling. Free, Pro, Enterprise — none of them. To
place a call a tenant must top up, minimum €10. Youtab keeps a
commission (30% by default) and the remainder buys talk time at a
per-minute price the owner sets in the superadmin panel.

**The customer is shown minutes, never money.** €10 at a €1/min tariff
is "7 minutes", not "€7". That is a presentation rule with a storage
consequence: money is still the source of truth in this schema, because
minutes are derived from a tariff that changes, and a stored minute
would silently re-value itself the next time the owner edits the price.
So we store cents and render minutes.

Why the tariff is versioned instead of a settings row
-----------------------------------------------------
:class:`AgentCallPricing` appends a new row per change and marks one
active. An UPDATE-in-place tariff makes historical calls unauditable:
a €0.50 call re-reads as €2.00 after a price rise, and the ledger stops
reconciling. Every debit also snapshots the price it was billed at, so
a call's cost can be re-derived from the row alone, without joining to
a tariff that has since moved.

Debt is representable on purpose
--------------------------------
``balance_cents`` may go negative. A call cannot be cut off mid-sentence
the instant credit runs out, so a long call can overrun the balance that
authorised it. Recording the true debt keeps the ledger honest and lets
the owner see who owes what; clamping at zero would silently gift the
overrun and make the books disagree with the carrier invoice.
"""

from __future__ import annotations

from datetime import UTC, datetime

from app.db.database import Base
from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)


def _utcnow() -> datetime:
    return datetime.now(UTC)


# Ledger kinds. Commission is not its own row: a top-up records gross,
# commission and net together so the three can never drift apart.
KIND_TOPUP = "topup"
KIND_CALL = "call"
KIND_ADJUSTMENT = "adjustment"
#: A call on an exempt wallet: recorded at its real cost, balance
#: untouched. Kept distinct from KIND_CALL so "what did we give away"
#: is one query, and so exempt usage never pollutes revenue figures.
KIND_EXEMPT_CALL = "exempt_call"

STATUS_PENDING = "pending"
STATUS_PAID = "paid"
STATUS_FAILED = "failed"
STATUS_EXPIRED = "expired"
STATUS_CANCELED = "canceled"
STATUS_SETTLED = "settled"


class AgentCallPricing(Base):
    """Owner-set tariff. One active row; history preserved."""

    __tablename__ = "agent_call_pricing"

    # No index=True: Postgres already maintains a unique index for the
    # primary key, so a second one costs writes and disk for nothing.
    id = Column(String, primary_key=True)

    #: What one started minute of conversation costs the customer.
    price_cents_per_minute = Column(Integer, nullable=False)
    #: Youtab's cut of every top-up, in whole percent.
    commission_percent = Column(Integer, nullable=False)
    #: Smallest accepted top-up. The product minimum is €10.
    min_topup_cents = Column(Integer, nullable=False)
    #: Hard floor to start a call, independent of the per-minute price.
    #: One minute of credit is not enough on its own: if the owner drops
    #: the price to €0.50/min, a €0.60 balance would buy a minute and
    #: then overrun on the second, so the floor is stated separately.
    min_call_balance_cents = Column(Integer, nullable=False)
    #: Typo guard on the other end.
    max_topup_cents = Column(Integer, nullable=False)
    #: VAT rate captured from the Owner-published tariff. VAT is extracted
    #: once from the VAT-inclusive top-up and printed on that invoice; it is
    #: never added again to the per-minute wallet debit. Commission is taken
    #: from the payment net of VAT because tax is not Youtab revenue.
    vat_percent = Column(Integer, nullable=False)

    currency = Column(String(3), nullable=False, default="EUR")

    #: Exactly one row should carry True. Enforced in the service layer
    #: rather than by a partial index, because SQLite (the test backend)
    #: does not support them and a money invariant must be testable.
    active = Column(Boolean, nullable=False, default=False, index=True)

    note = Column(Text, nullable=True)
    created_by = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)


class AgentCallWallet(Base):
    """One prepaid balance per CUSTOMER, in cents, net of commission.

    ``org_id`` was ``unique=True`` — one balance per tenant — and
    ``app.auth.register_service`` then put every self-registered account in a
    single shared tenant. That gave the whole product one wallet: three
    unrelated customers saw the same credit, one customer's top-up funded the
    others, and any of them could spend it. For a prepaid product that means
    carrier spend the payer never authorised.

    Uniqueness is now on the pair. ``user_id`` is nullable only so the
    migration that introduced it could add the column before attributing the
    rows; every wallet this code creates names its owner.
    """

    __tablename__ = "agent_call_wallets"

    # No index=True: Postgres already maintains a unique index for the
    # primary key, so a second one costs writes and disk for nothing.
    id = Column(String, primary_key=True)
    org_id = Column(String, nullable=False, index=True)
    user_id = Column(String, nullable=True, index=True)

    #: Usable credit — what the customer may still spend. Commission is
    #: already deducted at top-up, so this number times the tariff is
    #: exactly the minutes we owe them. May be negative (see docstring).
    balance_cents = Column(Integer, nullable=False, default=0)
    currency = Column(String(3), nullable=False, default="EUR")

    __table_args__ = (
        # The pair, not the tenant. This constraint is what stops one
        # customer's balance from also being another customer's balance.
        UniqueConstraint("org_id", "user_id", name="uq_agent_call_wallets_org_user"),
    )

    #: Calls are placed and metered but never charged, and the credit
    #: gate is skipped. For the owner's own account and for anything the
    #: company eats deliberately (demos, support callbacks, trials).
    #:
    #: A flag on the wallet rather than a check on the auth role: being
    #: allowed to administer the platform and being allowed to call for
    #: free are different decisions, and coupling them means the day a
    #: second super-admin is created, unlimited free calling is created
    #: with them. This way exemption is granted per account, visibly.
    billing_exempt = Column(Boolean, nullable=False, default=False, index=True)

    #: Lifetime totals, for the owner's report. Derivable from the
    #: ledger, kept here so the dashboard does not aggregate on read.
    lifetime_topup_cents = Column(Integer, nullable=False, default=0)
    lifetime_commission_cents = Column(Integer, nullable=False, default=0)
    lifetime_spent_cents = Column(Integer, nullable=False, default=0)

    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow)


class AgentCallWalletTransaction(Base):
    """Append-only ledger. Amounts are positive; ``kind`` gives direction.

    Both writers here arrive over retrying networks — Mollie re-delivers
    webhooks by design, Twilio re-posts status callbacks — so both are
    made idempotent by a unique constraint rather than by "have I seen
    this" logic. The constraint is the guarantee; the pre-check in the
    service is only an optimisation that avoids a noisy IntegrityError.
    """

    __tablename__ = "agent_call_wallet_transactions"
    __table_args__ = (
        UniqueConstraint("provider_payment_id", name="uq_ac_wallet_tx_payment"),
        UniqueConstraint("call_id", "kind", name="uq_ac_wallet_tx_call_kind"),
        # Named here rather than `unique=True` on the column, and that is not
        # style. `unique=True` produces a constraint the BACKEND names, so
        # PostgreSQL called it `agent_call_wallet_transactions_invoice_number_key`
        # while migration 0057 dropped `uq_ac_wallet_tx_invoice_number` — a name
        # nothing had created. The CI baseline is built by `create_all`, so the
        # downgrade ran against the ORM's spelling and failed. Migration 0056
        # wrote this exact rule down one revision earlier; this is it being
        # applied rather than re-learned.
        UniqueConstraint("invoice_number", name="uq_ac_wallet_tx_invoice_number"),
        Index("ix_ac_wallet_tx_org_created", "org_id", "created_at"),
    )

    # No index=True: Postgres already maintains a unique index for the
    # primary key, so a second one costs writes and disk for nothing.
    id = Column(String, primary_key=True)
    wallet_id = Column(String, nullable=False, index=True)
    org_id = Column(String, nullable=False, index=True)
    user_id = Column(String, nullable=True, index=True)

    kind = Column(String(16), nullable=False)
    status = Column(String(16), nullable=False, default=STATUS_PENDING)

    #: What the customer paid (top-ups) — before commission.
    gross_cents = Column(Integer, nullable=True)
    #: Youtab's cut on this transaction.
    commission_cents = Column(Integer, nullable=True)
    #: The credit added, or the charge taken. Always positive.
    amount_cents = Column(Integer, nullable=False)
    currency = Column(String(3), nullable=False, default="EUR")

    balance_after_cents = Column(Integer, nullable=True)

    provider = Column(String(32), nullable=True)
    provider_payment_id = Column(String(64), nullable=True, index=True)

    call_id = Column(String, nullable=True, index=True)
    billed_seconds = Column(Integer, nullable=True)
    #: Tariff snapshot. Lets a call's cost be re-derived from this row
    #: alone after the owner changes the price.
    price_cents_per_minute = Column(Integer, nullable=True)
    commission_percent = Column(Integer, nullable=True)
    #: Tax split on a call charge. ``amount_cents`` is VAT-inclusive;
    #: this is the portion of it that is tax, so an invoice line can be
    #: produced from this row without re-deriving anything.
    vat_percent = Column(Integer, nullable=True)
    vat_cents = Column(Integer, nullable=True)

    description = Column(String(255), nullable=True)

    #: Sequential invoice number, allocated when the document is issued and
    #: never before. Nullable because most rows never carry one: a pending or
    #: failed top-up is not a supply, and a failed payment that consumed a
    #: number would leave a hole in the sequence. Dutch bookkeeping requires
    #: the series to be unbroken, so a number is spent only on a real invoice.
    #:
    #: An integer rather than the formatted string: "0003336" is presentation,
    #: and storing the padding would make the next-number query a string sort.
    invoice_number = Column(Integer, nullable=True)
    invoice_email_sent_at = Column(DateTime(timezone=True), nullable=True)
    invoice_email_error = Column(Text, nullable=True)

    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow)


class AgentCallDebtNotice(Base):
    """Raised when a call drives a tenant's balance to zero or below.

    A call cannot be cut off mid-sentence when credit runs out, so the
    overrun is real money already spent with the carrier. This row is
    the owner's work item for recovering it: it carries everything an
    invoice needs, captured at the moment of the overrun.

    Both snapshots are stored as JSON rather than as foreign keys on
    purpose. A user can change their email, a call row can be amended;
    an invoice must reflect who the customer was and what the call was
    **when the debt was incurred**, not what the join returns months
    later when someone finally chases it.
    """

    __tablename__ = "agent_call_debt_notices"
    __table_args__ = (
        # One notice per call. The charge path is already idempotent per
        # call_id, but a retry that slipped through must not produce a
        # second invoice for the same minutes.
        UniqueConstraint("call_id", name="uq_ac_debt_notice_call"),
        Index("ix_ac_debt_notice_org_created", "org_id", "created_at"),
    )

    # No index=True: Postgres already maintains a unique index for the
    # primary key, so a second one costs writes and disk for nothing.
    id = Column(String, primary_key=True)
    org_id = Column(String, nullable=False, index=True)
    user_id = Column(String, nullable=True, index=True)
    call_id = Column(String, nullable=True, index=True)

    #: username / full_name / email / role, as at the time of the debt.
    user_snapshot = Column(JSON, nullable=False, default=dict)
    #: from / to / duration / started / ended / minutes billed.
    call_snapshot = Column(JSON, nullable=False, default=dict)

    debt_cents = Column(Integer, nullable=False)
    balance_after_cents = Column(Integer, nullable=False)
    charged_cents = Column(Integer, nullable=False)
    currency = Column(String(3), nullable=False, default="EUR")

    #: Invoice lifecycle. `resolved` is set by the owner once paid.
    invoice_email_sent = Column(Boolean, nullable=False, default=False)
    invoice_email_sent_at = Column(DateTime(timezone=True), nullable=True)
    invoice_email_error = Column(Text, nullable=True)
    resolved = Column(Boolean, nullable=False, default=False, index=True)

    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
