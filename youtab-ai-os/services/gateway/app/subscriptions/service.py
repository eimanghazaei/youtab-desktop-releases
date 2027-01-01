"""Subscription purchase — checkout, renewal and Mollie webhook grant.

Two rules, both inherited from existing subsystems:

* **Money rule (from the wallet).** A Mollie webhook body is not evidence of
  payment. The webhook reads ``id=tr_xxx``, re-fetches the payment over an
  authenticated TLS connection, and moves state only when Mollie's own API
  says ``paid`` — and only when the payment's terms match what this checkout
  persisted.

* **Entitlement rule (from migration 0047).** ``payment_verified_at`` is
  written ONLY here, from a verified billing event. The checkout persists the
  subscription optimistically with ``payment_verified_at=NULL`` — which the
  resolver reads as Free — and this module is the only code that flips it to a
  paid package. A declined, canceled or still-pending payment therefore never
  grants anything.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime, timedelta

from app.agent_call_wallet import mollie_client
from app.commerce import catalogue
from app.commerce.contracts import BillingInterval, Channel
from app.db.subscription_models import Subscription
from app.security.effect_kill_switch import EffectKillSwitchRefused
from app.security.payment_effect_gate import payment_effect_permit
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)

PRODUCT_ID = "youtab"
METADATA_TYPE = "subscription"

_PERIOD_DAYS = {
    BillingInterval.MONTHLY: 30,
    BillingInterval.ANNUAL: 365,
    BillingInterval.ONE_TIME: None,  # never renews
}

#: A renewal claim older than this is treated as abandoned and retried — a
#: lost webhook must not freeze a paying account's billing forever.
_RENEWAL_RETRY = timedelta(hours=24)


class CheckoutRefused(RuntimeError):  # noqa: N818 - reads as its refusal, not a type
    """The checkout cannot proceed. Carries an RFC-7807-style code + detail."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail


def _period_end(interval: BillingInterval, now: datetime) -> datetime | None:
    days = _PERIOD_DAYS[interval]
    if days is None:
        return None
    return now + timedelta(days=days)


def _as_utc(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _new_subscription(
    *,
    product_id: str,
    package_key: str,
    org_id: str,
    billing_interval: BillingInterval,
    currency: str,
) -> Subscription:
    return Subscription(
        id=str(uuid.uuid4()),
        org_id=org_id,
        product_id=product_id,
        # The legacy plans table has no row for commerce packages; the resolver
        # reads ``package_key``, never ``plan_id``, so the key doubles here.
        plan_id=package_key,
        status="active",
        trial=False,
        active=True,
        package_key=package_key,
        payment_verified_at=None,
        payment_verification_ref=None,
        current_period_end=None,
        cancel_at_period_end=False,
        billing_interval=billing_interval.value,
        currency=currency,
    )


def _metadata(
    subscription: Subscription,
    *,
    amount_cents: int,
    renewal: bool,
    renewal_attempt_id: str | None = None,
) -> dict:
    metadata = {
        "type": METADATA_TYPE,
        "subscription_id": subscription.id,
        "package_key": subscription.package_key,
        "product_id": subscription.product_id,
        "org_id": subscription.org_id,
        "billing_interval": subscription.billing_interval,
        "amount_cents": amount_cents,
        "currency": subscription.currency,
        "renewal": renewal,
    }
    if renewal_attempt_id:
        metadata["renewal_attempt_id"] = renewal_attempt_id
    return metadata


async def start_checkout(
    db: Session,
    *,
    product_id: str,
    package_key: str,
    quote_digest: str,
    billing_interval: BillingInterval,
    currency: str,
    channel: Channel,
    org_id: str,
    user_id: str,
    customer_name: str,
    redirect_url: str,
    webhook_url: str,
    now: datetime | None = None,
) -> tuple[Subscription, mollie_client.MolliePayment]:
    """Re-quote server-side, persist the row, create a customer, start payment.

    The amount is derived from the published catalogue, never accepted from the
    client. ``quote_digest`` is only compared against the freshly derived quote:
    if the price moved since the client saw it, the checkout refuses.

    The subscription is committed BEFORE the payment is created, so a webhook
    that arrives the instant Mollie charges can always find its row. The first
    payment uses ``sequenceType="first"`` and a freshly created Mollie customer,
    so a mandate is established for later ``sequenceType="recurring"`` charges.
    """
    now = now or datetime.now(UTC)

    fresh = catalogue.quote_purchase(
        db,
        product_id=product_id,
        package_key=package_key,
        billing_interval=billing_interval,
        currency=currency,
        channel=channel,
        now=now,
    )
    if fresh.quote_digest != quote_digest:
        raise CheckoutRefused(
            "quote_stale",
            "the amount payable changed since the quote was issued; re-quote and retry",
        )

    # Resource preflight: refuse durable checkout-row creation while emergency
    # authority is already armed or unreadable. Each provider mutation below
    # still rechecks under a lock, so this does not become authorization.
    with payment_effect_permit(db):
        pass

    subscription = _new_subscription(
        product_id=product_id,
        package_key=package_key,
        org_id=org_id,
        billing_interval=billing_interval,
        currency=currency,
    )
    db.add(subscription)
    db.commit()  # before the payment exists, so the webhook can always find it

    # A recurring payment must belong to a customer; create it before the
    # first payment so the mandate is linked to a customer we know.
    with payment_effect_permit(db) as authority:
        customer_id = await mollie_client.create_customer(
            name=customer_name,
            idempotency_key=f"customer_{subscription.id}",
            authority=authority,
        )
        # Keep the provider identity durable before permit cleanup. A cleanup
        # failure is ambiguous, but it must not orphan a created customer from
        # the subscription row that initiated it.
        subscription.mollie_customer_id = customer_id or None

    # Customer creation and payment creation are separate provider mutations.
    # Re-read authority after the durable customer binding and immediately
    # before the second externalization.
    with payment_effect_permit(db) as authority:
        payment = await mollie_client.create_payment(
            amount_cents=fresh.final_price_minor,
            description=f"Youtab {package_key}",
            redirect_url=redirect_url,
            webhook_url=webhook_url,
            metadata=_metadata(subscription, amount_cents=fresh.final_price_minor, renewal=False),
            sequence_type="first",
            customer_id=customer_id or None,
            idempotency_key=f"first_{subscription.id}",
            authority=authority,
        )
    return subscription, payment


async def handle_webhook(db: Session, *, payment_id: str, now: datetime | None = None) -> str:
    """Apply a verified Mollie notification. Idempotent; returns the outcome.

    Re-fetches the payment state itself — the route never trusts the body — and
    validates every binding field against the persisted subscription before
    granting (first payment) or extending (renewal). Return values are a small
    closed set so the route can map them to status codes without leaking data.
    """
    now = now or datetime.now(UTC)
    payment = await mollie_client.get_payment(payment_id)

    metadata = payment.metadata or {}
    subscription_id = str(metadata.get("subscription_id") or "")
    subscription = (
        db.get(Subscription, subscription_id, with_for_update=True) if subscription_id else None
    )
    renewal = bool(metadata.get("renewal"))
    renewal_attempt_id = str(metadata.get("renewal_attempt_id") or "")
    renewal_ref_matches = bool(
        renewal
        and subscription is not None
        and (
            subscription.renewal_payment_id == payment_id
            or (renewal_attempt_id and subscription.renewal_payment_id == renewal_attempt_id)
        )
    )

    if not payment.is_paid:
        # A terminal failure on a renewal releases its claim so the period can
        # be retried; a still-open payment keeps it (no double charge).
        if renewal and subscription is not None and payment.is_terminal_unpaid:
            if not renewal_ref_matches:
                return "stale_webhook"  # an older or already-resolved attempt
            subscription.renewal_claimed_at = None
            subscription.renewal_payment_id = None
            db.commit()
            return "renewal_failed"
        if renewal_ref_matches and subscription is not None:
            # A lost provider response/commit leaves only the durable attempt
            # reference. The independently fetched webhook object supplies the
            # real payment id for later reconciliation.
            subscription.renewal_payment_id = payment_id
            db.commit()
        return "not_paid"

    if str(metadata.get("type") or "") != METADATA_TYPE:
        return "not_a_subscription_payment"
    if subscription is None:
        return "subscription_not_found"
    # Strict renewal binding comes before the general idempotency check: a
    # renewal payment is only this attempt's when it matches the in-flight
    # renewal_payment_id. A redelivered or superseded renewal is stale.
    if renewal and not renewal_ref_matches:
        return "stale_webhook"
    if subscription.payment_verification_ref == payment_id:
        return "already_verified"  # redelivered; the grant already landed

    # Every binding field must match what the checkout persisted, or the paid
    # payment was aimed at something this subscription does not describe.
    if (
        str(metadata.get("org_id") or "") != subscription.org_id
        or str(metadata.get("product_id") or "") != subscription.product_id
        or str(metadata.get("package_key") or "") != subscription.package_key
    ):
        log.error("subscription webhook binding mismatch for subscription %r", subscription_id[:8])
        return "binding_mismatch"

    if int(metadata.get("amount_cents") or 0) != payment.amount_cents:
        log.error(
            "subscription webhook amount mismatch: expected %s collected %s",
            metadata.get("amount_cents"),
            payment.amount_cents,
        )
        return "amount_mismatch"

    interval = BillingInterval(str(metadata.get("billing_interval") or "monthly"))

    if renewal:
        period_days = _PERIOD_DAYS.get(interval)
        if period_days is None:
            return "not_renewable"
        base = subscription.current_period_end or now
        if _as_utc(base) < now:
            base = now
        subscription.current_period_end = base + timedelta(days=period_days)
        subscription.payment_verification_ref = payment_id
        subscription.renewal_claimed_at = None
        subscription.renewal_payment_id = None
        db.commit()
        log.info(
            "subscription renewed: package=%s payment_ref=%s",
            subscription.package_key,
            payment_id[:8],
        )
        return "renewed"

    # First grant: one active paid subscription per org+product (the resolver
    # refuses two), so a fresh purchase supersedes the previous one.
    superseded = (
        db.execute(
            select(Subscription).where(
                Subscription.org_id == subscription.org_id,
                Subscription.product_id == subscription.product_id,
                Subscription.id != subscription.id,
                Subscription.active.is_(True),
            )
        )
        .scalars()
        .all()
    )
    for other in superseded:
        other.active = False

    subscription.payment_verified_at = now
    subscription.payment_verification_ref = payment_id
    subscription.current_period_end = _period_end(interval, now)
    subscription.mollie_customer_id = payment.customer_id or subscription.mollie_customer_id
    subscription.mollie_mandate_id = payment.mandate_id or subscription.mollie_mandate_id
    db.commit()
    log.info(
        "subscription granted: package=%s payment_ref=%s", subscription.package_key, payment_id[:8]
    )
    return "granted"


def cancel_subscription(db: Session, *, org_id: str, product_id: str) -> Subscription | None:
    """Cancel without refund: keep the package until ``current_period_end``.

    Returns the cancelled row, or None when the account has no verified paid
    subscription to cancel. The resolver keeps granting the package until the
    period lapses; the renewal worker skips the row.
    """
    row = (
        db.execute(
            select(Subscription)
            .where(
                Subscription.org_id == org_id,
                Subscription.product_id == product_id,
                Subscription.active.is_(True),
                Subscription.payment_verified_at.isnot(None),
            )
            .order_by(Subscription.payment_verified_at.desc())
            .limit(1)
        )
        .scalars()
        .first()
    )
    if row is None:
        return None
    row.cancel_at_period_end = True
    db.commit()
    return row


async def _reconcile_stale_claim(db: Session, subscription: Subscription, now: datetime) -> str:
    """Resolve a stale renewal claim against Mollie before any retry.

    Returns "recovered" (the lost payment was paid; the period is extended),
    "retry" (the previous payment failed; safe to charge again), or "pending"
    (cannot tell yet; leave the claim and try later).
    """
    payment_id = subscription.renewal_payment_id
    if not payment_id or payment_id.startswith("renewal_"):
        # No provider id means the worker died before the call, or Mollie may
        # have accepted the idempotent attempt while the response/commit was
        # lost. Its webhook can still match the durable attempt metadata.
        # Retrying after Mollie's idempotency window would risk a second charge,
        # so leave the claim for webhook/manual reconciliation.
        log.warning(
            "renewal claim has no payment id after retry window; leaving for manual review: subscription=%s",
            subscription.id[:8],
        )
        return "pending"
    try:
        previous = await mollie_client.get_payment(payment_id)
    except mollie_client.MollieError:
        return "pending"  # unreachable; do not guess
    if previous.is_paid:
        interval = BillingInterval(subscription.billing_interval)
        period_days = _PERIOD_DAYS.get(interval)
        if period_days is not None:
            base = subscription.current_period_end or now
            if _as_utc(base) < now:
                base = now
            subscription.current_period_end = base + timedelta(days=period_days)
        subscription.payment_verification_ref = payment_id
        subscription.renewal_claimed_at = None
        subscription.renewal_payment_id = None
        db.commit()
        return "recovered"
    if previous.is_terminal_unpaid:
        subscription.renewal_claimed_at = None
        subscription.renewal_payment_id = None
        db.commit()
        return "retry"
    return "pending"


async def run_renewals(db: Session, *, webhook_url: str, now: datetime | None = None) -> int:
    """Charge every subscription whose paid period has lapsed, via its mandate.

    Each due row is CLAIMED (``renewal_claimed_at``) and committed before the
    Mollie call. A stale claim is reconciled against Mollie first, so a lost
    webhook cannot turn into a silent double charge: the previous payment's
    real state (paid/failed/open) decides whether to extend, retry, or wait.
    The price is re-quoted so a renewal pays the CURRENT published price.

    Note: production deploys blue/green (one active gateway at a time), so a
    single worker runs this loop; ``with_for_update`` serializes a row within
    that worker.
    """
    now = now or datetime.now(UTC)
    stale_claim_before = now - _RENEWAL_RETRY

    # Do not mint claims indefinitely while emergency authority is already
    # unavailable. The provider permit below rechecks after each durable claim
    # and remains the actual execution authorization.
    try:
        with payment_effect_permit(db):
            pass
    except EffectKillSwitchRefused as exc:
        log.warning("subscription renewals blocked by payment effect gate: %s", exc.reason)
        return 0

    started = 0
    # One row per transaction: lock -> process -> commit, so no stale ORM
    # objects survive a commit, and SKIP LOCKED lets overlapping workers pass
    # rows another worker already holds.
    while True:
        subscription = (
            db.execute(
                select(Subscription)
                .where(
                    Subscription.product_id == PRODUCT_ID,
                    Subscription.active.is_(True),
                    Subscription.status == "active",
                    Subscription.payment_verified_at.isnot(None),
                    Subscription.cancel_at_period_end.is_(False),
                    Subscription.current_period_end.isnot(None),
                    Subscription.current_period_end <= now,
                    Subscription.mollie_customer_id.isnot(None),
                    Subscription.mollie_mandate_id.isnot(None),
                    or_(
                        Subscription.renewal_claimed_at.is_(None),
                        Subscription.renewal_claimed_at < stale_claim_before,
                    ),
                )
                .with_for_update(skip_locked=True)
                .limit(1)
            )
            .scalars()
            .first()
        )
        if subscription is None:
            break

        # Reconcile a stale claim before charging again.
        if subscription.renewal_claimed_at is not None:
            outcome = await _reconcile_stale_claim(db, subscription, now)
            if outcome != "retry":
                # "recovered" already extended the period; "pending" re-claims
                # (marks fresh) so this row is not re-selected this run.
                if outcome == "pending":
                    subscription.renewal_claimed_at = now
                    db.commit()
                continue

        subscription.renewal_claimed_at = now
        renewal_attempt_id = f"renewal_{uuid.uuid4().hex}"
        # Persist the attempt before externalization. If Mollie accepts the
        # charge but the response/commit is lost, webhook metadata still binds
        # the provider payment to this exact claim.
        subscription.renewal_payment_id = renewal_attempt_id
        db.commit()  # claim committed BEFORE the network call
        try:
            fresh = catalogue.quote_purchase(
                db,
                product_id=subscription.product_id,
                package_key=subscription.package_key,
                billing_interval=BillingInterval(subscription.billing_interval),
                currency=subscription.currency,
                channel=Channel.WEB,
                now=now,
            )
            # The durable renewal claim remains intact on every refusal. The
            # shared authority transaction covers exactly the provider
            # mutation and the provider-id write on one connection.
            with payment_effect_permit(db) as authority:
                payment = await mollie_client.create_payment(
                    amount_cents=fresh.final_price_minor,
                    description=f"Youtab {subscription.package_key} renewal",
                    redirect_url="",  # recurring payments never redirect
                    webhook_url=webhook_url,
                    metadata=_metadata(
                        subscription,
                        amount_cents=fresh.final_price_minor,
                        renewal=True,
                        renewal_attempt_id=renewal_attempt_id,
                    ),
                    sequence_type="recurring",
                    customer_id=subscription.mollie_customer_id,
                    mandate_id=subscription.mollie_mandate_id,
                    idempotency_key=renewal_attempt_id,
                    authority=authority,
                )
                # Persist the exact provider identity while authority remains
                # held. If permit cleanup fails, the durable claim can still
                # reconcile instead of becoming an id-less manual unknown.
                subscription.renewal_payment_id = payment.payment_id
            started += 1
        except Exception as exc:
            # The claim stays; the webhook (or the retry window) resolves it.
            log.warning(
                "subscription renewal failed: subscription=%s error=%s",
                subscription.id[:8],
                type(exc).__name__,
            )
            continue
    return started


__all__ = [
    "CheckoutRefused",
    "METADATA_TYPE",
    "PRODUCT_ID",
    "cancel_subscription",
    "handle_webhook",
    "run_renewals",
    "start_checkout",
]
