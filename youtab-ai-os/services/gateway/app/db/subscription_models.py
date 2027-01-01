from app.db.database import Base
from sqlalchemy import Boolean, Column, DateTime, String


class Subscription(Base):
    __tablename__ = "subscriptions"

    id = Column(String, primary_key=True, index=True)

    org_id = Column(String, nullable=False, index=True)
    product_id = Column(String, nullable=False, index=True)
    plan_id = Column(String, nullable=False, index=True)

    status = Column(String, default="active")

    trial = Column(Boolean, default=False)

    trial_ends_at = Column(DateTime, nullable=True)

    active = Column(Boolean, default=True)

    # Migration 0047 — payment verification. `status == "active"` is not
    # payment: a row is created optimistically at checkout and stays there when
    # the card is declined, so granting a paid package on status alone grants it
    # to people who did not pay.
    #
    # All four are nullable with no default on purpose. Every pre-existing row
    # therefore reads "grants no paid package", and the entitlement resolver
    # resolves it to Free — the safe direction. A backfill inferring a package
    # from `status` would recreate exactly the defect these columns exist to
    # remove, so migration 0047 performs none.

    #: Which versioned entitlement package this subscription grants. NULL means
    #: none: the account is Free until a package is deliberately assigned.
    package_key = Column(String(32), nullable=True, index=True)

    #: Set ONLY by a verified server-side billing event. A frontend, a JWT claim
    #: or a request body can never cause this to be written.
    payment_verified_at = Column(DateTime(timezone=True), nullable=True)

    #: The billing event that verified the payment — a provider event id, for
    #: audit. Never a token, key or card detail (A02/A09).
    payment_verification_ref = Column(String(255), nullable=True)

    #: Paid access ends here. NULL means open-ended; a past value resolves to
    #: Free without any row having to be rewritten when it lapses.
    current_period_end = Column(DateTime(timezone=True), nullable=True)

    # --- migration 0062 — recurring billing + cancel -------------------------

    #: Cancel-without-refund. When True the account keeps the package until
    #: ``current_period_end`` and then resolves to Free; the renewal worker
    #: skips it. Default False, so a legacy row renews unless cancelled.
    cancel_at_period_end = Column(Boolean, default=False, nullable=False)

    #: The terms the subscription was bought on, so the renewal worker can
    #: re-quote the current published price rather than guess.
    billing_interval = Column(String(16), default="monthly", nullable=False)
    currency = Column(String(3), default="EUR", nullable=False)

    #: The Mollie customer + mandate the first payment created, used to charge
    #: subsequent periods. NULL = no mandate: an unpaid row, or a row that paid
    #: before this migration, cannot be charged again.
    mollie_customer_id = Column(String(64), nullable=True)
    mollie_mandate_id = Column(String(64), nullable=True)

    #: Set by the renewal worker BEFORE it starts a Mollie payment, cleared by
    #: the webhook when the payment resolves. Serializes renewal per period: a
    #: row whose claim is still fresh is never charged twice, even across a
    #: lost or delayed webhook.
    renewal_claimed_at = Column(DateTime(timezone=True), nullable=True)

    #: The in-flight renewal reference. Before the provider call it is a
    #: ``renewal_*`` attempt/idempotency key carried in webhook metadata; after
    #: Mollie responds it becomes the ``tr_*`` payment id used for polling.
    #: Either form prevents a lost response from becoming a blind retry.
    renewal_payment_id = Column(String(64), nullable=True)
