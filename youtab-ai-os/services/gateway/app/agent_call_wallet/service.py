"""Wallet operations — the only module allowed to move money.

Locking
-------
Balance mutations take a row lock on the wallet
(``SELECT ... FOR UPDATE``). Without it two calls placed in the same
instant both read the same balance, both pass the credit check, and the
tenant goes further into debt than either call authorised.
``with_for_update()`` is a no-op on SQLite (the test backend serialises
writes anyway) and a real lock on Postgres, which is the only backend
that runs concurrent workers.

Idempotency
-----------
Both money events arrive over retrying networks, so both are keyed on a
unique constraint rather than on "have I seen this" logic: top-ups by
``provider_payment_id``, charges by ``call_id``. The constraint is the
guarantee; the pre-check here only avoids a noisy IntegrityError on the
common path.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from app.agent_call_wallet.debt import raise_debt_notice
from app.agent_call_wallet.tariff import (
    active_tariff,
    cents_to_minutes,
    seconds_to_cents,
)
from app.db.agent_call_wallet_models import (
    KIND_CALL,
    KIND_EXEMPT_CALL,
    KIND_TOPUP,
    STATUS_CANCELED,
    STATUS_EXPIRED,
    STATUS_FAILED,
    STATUS_PAID,
    STATUS_PENDING,
    STATUS_SETTLED,
    AgentCallWallet,
    AgentCallWalletTransaction,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)


class WalletError(RuntimeError):
    """Base for wallet failures the route layer maps to RFC 7807."""


class NoCredit(WalletError):  # noqa: N818 - a credit refusal, not a fault type
    """Not enough credit to start a call.

    Carries minutes, not money — the customer-facing unit. The cents are
    kept alongside for the owner's report and for logs.
    """

    def __init__(self, *, minutes_available: int, balance_cents: int) -> None:
        self.minutes_available = minutes_available
        self.balance_cents = balance_cents
        super().__init__(
            "No calling time left. Add credit to place a call."
            if minutes_available <= 0
            else f"Only {minutes_available} minutes left."
        )


def get_or_create_wallet(
    db: Session, org_id: str, user_id: str, *, for_update: bool = False
) -> AgentCallWallet:
    """Return this CUSTOMER's wallet, creating an empty one on first touch.

    ``user_id`` is positional and required, so no caller can reach somebody
    else's money by forgetting an argument. This function used to key on
    ``org_id`` alone, which was one balance per tenant — and at the time every
    self-registered account was in one shared tenant, so it was one balance for
    the entire product. Three unrelated customers were
    reported seeing the same credit; one could spend what another had paid in.

    Nothing else about the money changes. ``balance_cents`` is still the
    single source of truth, ``charge_for_call`` still subtracts from it and
    ``credit_topup`` still adds to it. The only difference is which row those
    operate on — which is why this does not introduce a second, derivable
    notion of "balance" that could disagree with the stored one.

    Creation races resolve through the ``(org_id, user_id)`` unique
    constraint: the loser catches the IntegrityError and re-reads the winner's
    row.
    """
    # Stripped before the test, not after it: `"   "` is truthy, so a bare
    # falsiness check would accept whitespace and mint a wallet owned by a
    # name no account can ever hold — an unowned wallet wearing a user_id.
    user_id = (user_id or "").strip()
    if not user_id:
        # An unowned wallet is a shared wallet by another name. Callers reach
        # this from an authenticated session; a session with no subject must
        # not be handed one.
        raise WalletError("a wallet needs an owner: no user_id was supplied")

    def _lookup():
        q = db.query(AgentCallWallet).filter(
            AgentCallWallet.org_id == org_id,
            AgentCallWallet.user_id == user_id,
        )
        return q.with_for_update().first() if for_update else q.first()

    wallet = _lookup()
    if wallet is not None:
        return wallet

    wallet = AgentCallWallet(id=f"acw_{uuid.uuid4().hex}", org_id=org_id, user_id=user_id)
    db.add(wallet)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()
        existing = _lookup()
        if existing is None:  # pragma: no cover — the constraint says impossible
            raise
        return existing
    return wallet


def wallet_view(db: Session, org_id: str, user_id: str) -> dict[str, Any]:
    """What the customer is shown: minutes, and nothing denominated in money.

    The tariff and the top-up bounds are included because the top-up
    dialog needs to say "€10 buys N minutes" — that is the one place a
    price is quoted, and it is quoted as a conversion, not as a balance.
    """
    wallet = get_or_create_wallet(db, org_id, user_id)
    db.commit()
    t = active_tariff(db)
    minutes = cents_to_minutes(wallet.balance_cents, t)
    if wallet.billing_exempt:
        # Nothing to count down and nothing to buy.
        return {
            "minutes_available": None,
            "unlimited": True,
            "can_place_call": True,
            "in_debt": False,
            "currency": t.currency,
        }
    return {
        "minutes_available": minutes,
        "unlimited": False,
        "can_place_call": minutes > 0,
        "in_debt": wallet.balance_cents < 0,
        # Quoting the conversion, not the customer's balance.
        "min_topup_cents": t.min_topup_cents,
        "max_topup_cents": t.max_topup_cents,
        "minutes_per_min_topup": cents_to_minutes(t.credit_for(t.min_topup_cents), t),
        "currency": t.currency,
    }


def owner_view(db: Session, org_id: str, user_id: str) -> dict[str, Any]:
    """The money view — superadmin only. Never returned to a customer."""
    wallet = get_or_create_wallet(db, org_id, user_id)
    db.commit()
    t = active_tariff(db)
    return {
        "org_id": org_id,
        "balance_cents": wallet.balance_cents,
        "minutes_available": cents_to_minutes(wallet.balance_cents, t),
        "in_debt": wallet.balance_cents < 0,
        "debt_cents": -wallet.balance_cents if wallet.balance_cents < 0 else 0,
        "lifetime_topup_cents": wallet.lifetime_topup_cents,
        "lifetime_commission_cents": wallet.lifetime_commission_cents,
        "lifetime_spent_cents": wallet.lifetime_spent_cents,
        "billing_exempt": wallet.billing_exempt,
        "currency": wallet.currency,
    }


def ensure_call_affordable(db: Session, org_id: str, user_id: str) -> AgentCallWallet:
    """Raise :class:`NoCredit` unless the balance clears the owner's floor.

    The threshold is ``tariff.call_floor_cents`` — the larger of the
    owner-set minimum (EUR 1.00 by default) and one minute's price.

    A pure "one minute available" test is not enough. Billing rounds up
    to a started minute, so a balance holding exactly one minute passes
    the check and then overruns the moment the call runs a second into
    the next minute. The floor keeps a margin between "allowed to start"
    and "certain to go into debt".
    """
    wallet = get_or_create_wallet(db, org_id, user_id, for_update=True)
    if wallet.billing_exempt:
        return wallet
    t = active_tariff(db)
    if wallet.balance_cents < t.call_floor_cents:
        raise NoCredit(
            minutes_available=cents_to_minutes(wallet.balance_cents, t),
            balance_cents=wallet.balance_cents,
        )
    return wallet


def charge_for_call(
    db: Session,
    *,
    org_id: str,
    call_id: str,
    seconds: int | None,
    user_id: str,
) -> AgentCallWalletTransaction | None:
    """Charge a finished call. Idempotent per ``call_id``.

    ``user_id`` is required. It used to default to ``None``, which was
    harmless while one tenant held one balance — the charge landed on the
    tenant either way. With a balance per customer, an unattributed charge has
    no wallet to come out of, so a caller that forgot it would make the call
    free. Required here so that is a failure in development rather than a
    revenue hole in production.

    Returns the ledger row, or ``None`` when there is nothing to charge
    (the call never connected) or the call was already billed.

    The balance may go negative here: a call cannot be cut off
    mid-sentence when credit runs out, so a long call can overrun the
    credit that authorised it. The debt is recorded rather than clamped
    — the next affordability check then blocks the next call, and the
    owner's report shows who owes what.
    """
    t = active_tariff(db)
    amount = seconds_to_cents(seconds, t)
    if amount <= 0:
        return None
    already = (
        db.query(AgentCallWalletTransaction)
        .filter(
            AgentCallWalletTransaction.call_id == call_id,
            AgentCallWalletTransaction.kind == KIND_CALL,
        )
        .first()
    )
    if already is not None:
        return None

    wallet = get_or_create_wallet(db, org_id, user_id, for_update=True)

    # Exempt wallets are metered, not charged. The cost is still written
    # to the ledger at the real tariff, because the call still cost us
    # carrier minutes and model time — the owner needs to see that number
    # even when nobody is billed for it.
    if wallet.billing_exempt:
        tx = AgentCallWalletTransaction(
            id=f"actx_{uuid.uuid4().hex}",
            wallet_id=wallet.id,
            org_id=org_id,
            user_id=user_id,
            kind=KIND_EXEMPT_CALL,
            status=STATUS_SETTLED,
            amount_cents=amount,
            currency=wallet.currency,
            balance_after_cents=wallet.balance_cents,
            call_id=call_id,
            billed_seconds=seconds,
            price_cents_per_minute=t.price_cents_per_minute,
            # No VAT on a call: the credit being spent was already taxed at
            # top-up. Zero rather than NULL, so a reader can tell "no tax on
            # this line" from "nobody recorded it".
            vat_percent=0,
            vat_cents=0,
            description=f"Agent Call (exempt) — {seconds}s",
        )
        db.add(tx)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            return None
        return tx

    wallet.balance_cents -= amount
    wallet.lifetime_spent_cents += amount

    tx = AgentCallWalletTransaction(
        id=f"actx_{uuid.uuid4().hex}",
        wallet_id=wallet.id,
        org_id=org_id,
        user_id=user_id,
        kind=KIND_CALL,
        status=STATUS_SETTLED,
        amount_cents=amount,
        currency=wallet.currency,
        balance_after_cents=wallet.balance_cents,
        call_id=call_id,
        billed_seconds=seconds,
        price_cents_per_minute=t.price_cents_per_minute,
        commission_percent=t.commission_percent,
        # `amount_cents` is what the wallet lost (VAT-inclusive). The tax
        # portion is split out so an invoice can be produced from this row
        # alone, without re-deriving it from a tariff that may have moved.
        vat_percent=0,
        vat_cents=0,
        description=f"Agent Call — {seconds}s",
    )
    db.add(tx)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        log.info("duplicate charge for call %s ignored", call_id)
        return None
    # A call that consumed the last of the credit is the owner's problem
    # to chase, so it is raised as a work item rather than only logged.
    if wallet.balance_cents <= 0:
        log.warning(
            "org %s balance is %d cents after call %s — raising debt notice",
            org_id,
            wallet.balance_cents,
            call_id,
        )
        try:
            raise_debt_notice(
                db,
                org_id=org_id,
                user_id=user_id,
                call_id=call_id,
                charged_cents=amount,
                balance_after_cents=wallet.balance_cents,
            )
        except Exception as exc:
            log.error("debt notice failed for call %s: %s", call_id, exc)
    return tx


#: How many top-ups one customer may start per hour. A real customer needs one,
#: occasionally two after abandoning a checkout. The ceiling exists for the
#: other case: every start mints a Mollie payment and a ledger row, and the
#: route is authenticated, so an abusive account is a known account.
MAX_TOPUP_STARTS_PER_HOUR = 5

#: The window the count is taken over.
TOPUP_START_WINDOW = timedelta(hours=1)


def recent_topup_starts(db: Session, *, org_id: str, user_id: str) -> int:
    """How many top-ups this customer has started in the last hour.

    Counted per customer and not per IP, deliberately. The global
    ``RateLimitMiddleware`` keys on ``request.client.host``, which behind the
    production proxy is the proxy — its own comment says every caller shares
    one bucket. That bucket is worse than no protection for this route: an
    abusive account is not isolated by it, and the requests it does spend come
    out of the same allowance real customers are drawing on.

    This route is authenticated, so there is a real identity to count against,
    and no header a caller controls is consulted.

    Counted against the ledger rows rather than in process memory, so the limit
    holds across gateway replicas instead of being one worker's opinion.
    Every created row counts, including provider transport failures. Authority
    is checked before row creation, so a persistently armed or unreadable switch
    creates no rows; if arm wins the narrow race before the final provider gate,
    that one durable attempt remains bounded by this quota.
    """
    since = datetime.now(UTC) - TOPUP_START_WINDOW
    return int(
        db.query(AgentCallWalletTransaction)
        .filter(
            AgentCallWalletTransaction.org_id == org_id,
            AgentCallWalletTransaction.user_id == user_id,
            AgentCallWalletTransaction.kind == KIND_TOPUP,
            AgentCallWalletTransaction.created_at >= since,
        )
        .count()
    )


def create_pending_topup(
    db: Session,
    *,
    org_id: str,
    user_id: str,
    gross_cents: int,
) -> AgentCallWalletTransaction:
    """Record an intended top-up before talking to the PSP.

    Commission is computed and stored now, at the tariff in force when
    the customer was quoted — not at settlement time, which could be
    minutes later and after an owner price change.

    ``user_id`` is required. It was ``str | None``, which let money arrive
    without naming who paid it; the credit then had to land somewhere, and
    "somewhere" was the tenant's single wallet — the failure this whole
    change exists to remove. It is also what the migration's conservation
    proof depends on, since an unattributed ledger row cannot be assigned
    to anybody when the balance is split.
    """
    t = active_tariff(db)
    wallet = get_or_create_wallet(db, org_id, user_id)
    # One split, so vat + commission + credit always equals what was paid.
    vat, commission, credit = t.split_topup(gross_cents)
    tx = AgentCallWalletTransaction(
        id=f"actx_{uuid.uuid4().hex}",
        wallet_id=wallet.id,
        org_id=org_id,
        user_id=user_id,
        kind=KIND_TOPUP,
        status=STATUS_PENDING,
        gross_cents=gross_cents,
        commission_cents=commission,
        amount_cents=credit,
        currency=t.currency,
        provider="mollie",
        price_cents_per_minute=t.price_cents_per_minute,
        commission_percent=t.commission_percent,
        # Recorded HERE, on the top-up, because this is the one moment VAT is
        # charged. It used to be recorded on every call instead, which is what
        # taxed the same money twice.
        vat_percent=t.vat_percent,
        vat_cents=vat,
        description=f"Agent Call top-up — {cents_to_minutes(credit, t)} minutes",
    )
    db.add(tx)
    db.commit()
    return tx


def attach_payment_id(
    db: Session, *, transaction_id: str, provider_payment_id: str, commit: bool = True
) -> None:
    tx = db.get(AgentCallWalletTransaction, transaction_id)
    if tx is None:  # pragma: no cover — caller just created it
        return
    tx.provider_payment_id = provider_payment_id
    if commit:
        db.commit()


def mark_topup_failed(db: Session, *, transaction_id: str, status: str) -> None:
    tx = db.get(AgentCallWalletTransaction, transaction_id)
    if tx is None or tx.status != STATUS_PENDING:
        return
    tx.status = (
        status if status in {STATUS_FAILED, STATUS_EXPIRED, STATUS_CANCELED} else STATUS_FAILED
    )
    db.commit()


def credit_topup(
    db: Session,
    *,
    provider_payment_id: str,
    paid_cents: int,
    paid_currency: str,
    transaction_id: str | None = None,
) -> AgentCallWalletTransaction | None:
    """Credit a paid top-up. Idempotent per ``provider_payment_id``.

    The caller must already have verified with the PSP that the payment
    is genuinely paid — this function trusts that, and moves money.

    What it does not take on trust is the amount. ``paid_cents`` and
    ``paid_currency`` are what the PSP says it actually collected, and they
    are required rather than optional so that no caller can skip the check
    by leaving them out. This function used to credit ``tx.amount_cents``
    — the figure *we* wrote down when the payment was created — without
    ever comparing it to what arrived.

    In Mollie test mode nothing arrives, so the difference is invisible. In
    live mode it is not: a bank-transfer payment settles at the amount the
    customer actually transferred, which they type themselves, so "asked
    for EUR 500" and "received EUR 1" are both ``paid`` payments. Crediting
    the amount we asked for would turn EUR 1 into EUR 500 of call time.
    """
    # Locked before it is read, and that ordering is the whole guarantee.
    #
    # Mollie redelivers webhooks by design, and two deliveries of one payment
    # can be in flight together. Without the lock both workers read the row
    # while it still says pending, both pass the "already paid?" test below,
    # and both go on to credit — the wallet lock further down does not save
    # it, because by then each worker is holding a decision it made from a
    # stale row. Measured, not feared: two concurrent credits of one EUR 10.00
    # payment left the wallet holding 1400 cents of call time.
    #
    # ``FOR UPDATE`` makes the second worker wait here, and PostgreSQL hands it
    # the row as it stands *after* the first commits — status ``paid`` — so the
    # test below sees the truth and it returns without touching the money.
    tx = (
        db.query(AgentCallWalletTransaction)
        .filter(AgentCallWalletTransaction.provider_payment_id == provider_payment_id)
        .populate_existing()
        .with_for_update()
        .first()
    )
    if tx is None and transaction_id:
        # The same row, reached the other way: the webhook that arrives before
        # we have written the payment id back. Locked identically — a lookup
        # that skipped the lock would be a second door into the same race.
        tx = (
            db.query(AgentCallWalletTransaction)
            .filter(AgentCallWalletTransaction.id == transaction_id)
            .populate_existing()
            .with_for_update()
            .first()
        )
        if tx is not None and tx.provider_payment_id is None:
            tx.provider_payment_id = provider_payment_id

    if tx is None:
        log.warning("topup credit for unknown payment %s ignored", provider_payment_id)
        return None
    if tx.status == STATUS_PAID:
        return None
    if tx.kind != KIND_TOPUP:
        log.warning("payment %s maps to a non-topup row; ignored", provider_payment_id)
        return None

    # What we asked for, against what arrived.
    expected = int(tx.gross_cents or 0)
    if (paid_currency or "").upper() != (tx.currency or "EUR").upper():
        # Never converted here. A rate belongs to whoever set the price, and
        # guessing one silently re-values the top-up.
        log.error(
            "payment %s settled in %s but the top-up was quoted in %s; not credited",
            provider_payment_id,
            paid_currency,
            tx.currency,
        )
        return None
    if paid_cents < expected:
        # The dangerous direction, so it fails closed: an underpayment must
        # never buy the minutes of a full payment. Left pending deliberately
        # rather than marked failed — the money is real and the Owner has to
        # decide whether to refund it or credit what arrived.
        log.error(
            "payment %s collected %d cents against a %d cent top-up; not credited",
            provider_payment_id,
            paid_cents,
            expected,
        )
        return None
    if paid_cents > expected:
        # Not refused: the customer is not at fault and holding their credit
        # hostage helps nobody. They get what they were quoted, and the
        # difference is a real discrepancy for a human to settle.
        log.error(
            "payment %s collected %d cents against a %d cent top-up; crediting the "
            "quoted amount, the difference needs reconciling",
            provider_payment_id,
            paid_cents,
            expected,
        )

    wallet = get_or_create_wallet(db, tx.org_id, tx.user_id, for_update=True)
    wallet.balance_cents += tx.amount_cents
    wallet.lifetime_topup_cents += tx.gross_cents or 0
    wallet.lifetime_commission_cents += tx.commission_cents or 0
    tx.status = STATUS_PAID
    tx.balance_after_cents = wallet.balance_cents
    db.commit()
    log.info(
        "wallet %s credited %d cents (gross %s, commission %s, payment %s)",
        wallet.id,
        tx.amount_cents,
        tx.gross_cents,
        tx.commission_cents,
        provider_payment_id,
    )
    return tx


def list_transactions(
    db: Session,
    org_id: str,
    *,
    user_id: str | None = None,
    limit: int = 25,
    money: bool = False,
) -> list[dict[str, Any]]:
    """Ledger rows, newest first.

    ``money=False`` (the customer view) renders minutes and hides every
    cent figure. ``money=True`` is the owner view.
    """
    limit = max(1, min(int(limit), 100))
    t = active_tariff(db)
    query = db.query(AgentCallWalletTransaction).filter(AgentCallWalletTransaction.org_id == org_id)
    if user_id is not None:
        # A customer's history is theirs. Unscoped, this showed every customer
        # every other customer's top-ups and calls.
        query = query.filter(AgentCallWalletTransaction.user_id == user_id)
    rows = query.order_by(AgentCallWalletTransaction.created_at.desc()).limit(limit).all()
    out = []
    for r in rows:
        per_min = r.price_cents_per_minute or t.price_cents_per_minute
        item: dict[str, Any] = {
            "id": r.id,
            "kind": r.kind,
            "status": r.status,
            "minutes": (r.amount_cents // per_min) if per_min else 0,
            "call_id": r.call_id,
            "billed_seconds": r.billed_seconds,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        if money:
            item.update(
                {
                    "gross_cents": r.gross_cents,
                    "commission_cents": r.commission_cents,
                    "amount_cents": r.amount_cents,
                    "balance_after_cents": r.balance_after_cents,
                    "price_cents_per_minute": r.price_cents_per_minute,
                    "currency": r.currency,
                }
            )
        out.append(item)
    return out
