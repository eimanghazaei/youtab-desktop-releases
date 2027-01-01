"""The tariff — the only place a minute becomes money, or money minutes.

Owner-set from the superadmin panel. Changing the price appends a new
active row rather than updating the old one, so a call billed last month
still re-derives at last month's price and the ledger keeps reconciling.

Rounding is deliberate and asymmetric, in the customer's favour on the
side that matters:

* **Billing rounds up** to whole started minutes. Standard telco
  practice, and it matters: per-second billing on a €1/min tariff makes
  a 4-second wrong number cost less than the carrier already charged us
  to connect it.
* **Minutes shown round down.** Promising 7 minutes and cutting off at
  6:40 is worse than promising 6 and giving 7.
"""

from __future__ import annotations

import logging
import math
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from app.db.agent_call_wallet_models import AgentCallPricing
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)

#: Named once, so every refusal points at the same place. The Owner reading a
#: 503 in a log needs the next action, not a diagnosis.
PANEL = "superadmin panel, under Agent Call pricing"


class TariffNotConfigured(RuntimeError):  # noqa: N818 - stable public exception name
    """No usable active tariff. The product must not sell calls on a guess.

    There used to be a set of FALLBACK_* constants here, and `active_tariff`
    returned them whenever the active row was missing or its price was
    unusable. It logged a line and carried on selling at EUR 1.00 a minute with
    a 30% commission — numbers the Owner had never chosen, on a deployment where
    the panel would have shown something else entirely.

    A silent fallback is the wrong shape for money. The price is the Owner's to
    set, from the panel, and nowhere else; when it is not set the answer is to
    refuse, the same way a missing telephony provider refuses rather than
    placing free calls.
    """


@dataclass(frozen=True)
class Tariff:
    price_cents_per_minute: int
    commission_percent: int
    min_topup_cents: int
    max_topup_cents: int
    #: Hard floor to start a call. Stated separately from the per-minute
    #: price because "one minute of credit" is not a safe threshold: at
    #: EUR 0.50/min a EUR 0.60 balance buys a minute and then overruns on
    #: the second. The owner sets an absolute floor instead.
    min_call_balance_cents: int
    #: VAT rate, applied ONCE — when the customer tops up. NL standard 21%.
    vat_percent: int
    currency: str = "EUR"

    @property
    def charge_cents_per_minute(self) -> int:
        """What the wallet is debited per started minute.

        The Owner's price, with nothing added. VAT is charged ONCE, when the
        customer tops up, and the invoice states it there — so adding it again
        per minute taxed the same money twice: EUR 10 was invoiced as EUR 8.26
        plus EUR 1.74 BTW, and then each minute was debited at 89 + 19 cents.

        Credit is net of VAT by the time it reaches the wallet, so the minute
        price must be net too, or the two sides do not describe the same money.
        """
        return self.price_cents_per_minute

    def vat_on(self, net_cents: int) -> int:
        """Tax due ON TOP OF a net amount. Half-up to the cent."""
        return ((net_cents * self.vat_percent) + 50) // 100

    def vat_inside(self, paid_cents: int) -> int:
        """The VAT already contained in a VAT-inclusive amount.

        This is what a top-up needs, and it is not `vat_on`: a customer pays
        EUR 10 including tax, so the tax is 10 - 10/1.21 = EUR 1.74, not 21% of
        EUR 10. Getting that backwards over-collects by 21% of the tax.

        Derived the same way the invoice derives it (`invoices._split_vat`), so
        the ledger and the document a customer's accountant reads cannot drift.
        """
        if self.vat_percent <= 0 or paid_cents <= 0:
            return 0
        net = round(paid_cents * 100 / (100 + self.vat_percent))
        return int(paid_cents) - int(net)

    @property
    def call_floor_cents(self) -> int:
        """Credit required before a call may start.

        The larger of the owner's floor and one minute — a floor below
        the price of a single minute would let a call start that cannot
        pay for its own first minute.
        """
        return max(self.min_call_balance_cents, self.charge_cents_per_minute)

    def commission_on(self, net_cents: int) -> int:
        """Youtab's cut, taken from the NET amount.

        Net, not what the customer paid: the VAT inside a payment is the tax
        authority's, never revenue, so taking a percentage of it would be taking
        a cut of somebody else's money.

        Floor division, so a rounding remainder lands in the customer's credit
        rather than in the commission.
        """
        return (int(net_cents) * int(self.commission_percent)) // 100

    def split_topup(self, paid_cents: int) -> tuple[int, int, int]:
        """A payment, divided into (vat, commission, credit).

        One place, because these three have to sum to what the customer paid.
        Computed in this order and the credit taken as the remainder, so
        rounding can never make the parts disagree with the whole.
        """
        paid = int(paid_cents)
        vat = self.vat_inside(paid)
        commission = self.commission_on(paid - vat)
        return vat, commission, paid - vat - commission

    def credit_for(self, paid_cents: int) -> int:
        """What a top-up actually buys: net of VAT, then net of commission."""
        return self.split_topup(paid_cents)[2]


def active_tariff(db: Session) -> Tariff:
    """The tariff the Owner set, or a refusal.

    Every value comes from the active row. Nothing here supplies a number the
    Owner did not choose: a missing row, an unusable price or a missing limit
    raises, and the caller decides what to tell whom. Selling at a price nobody
    set is worse than not selling.
    """
    row = (
        db.query(AgentCallPricing)
        .filter(AgentCallPricing.active.is_(True))
        .order_by(AgentCallPricing.created_at.desc())
        .first()
    )
    if row is None:
        raise TariffNotConfigured(
            "no active agent_call_pricing row: nobody has set a tariff. Set one "
            f"in the {PANEL}. There is no price to charge and nothing to guess."
        )

    price = row.price_cents_per_minute
    if not price or price < 1:
        # A zero price makes every call free and divides by zero in the minutes
        # view. It used to fall back to EUR 1.00; now it stops.
        raise TariffNotConfigured(
            f"active tariff {row.id} has price_cents_per_minute={price!r}, "
            f"which cannot be charged. Set the price in the {PANEL}."
        )

    for field, value in (
        ("min_topup_cents", row.min_topup_cents),
        ("max_topup_cents", row.max_topup_cents),
        ("min_call_balance_cents", row.min_call_balance_cents),
    ):
        if not value or value < 1:
            raise TariffNotConfigured(
                f"active tariff {row.id} has {field}={value!r}. Set it in the "
                f"{PANEL}; there is no default to stand in."
            )

    if row.vat_percent is None:
        raise TariffNotConfigured(
            f"active tariff {row.id} has no vat_percent. Set the rate in the "
            f"{PANEL} — the invoice has to state it."
        )
    if row.commission_percent is None or not 0 <= row.commission_percent <= 100:
        raise TariffNotConfigured(
            f"active tariff {row.id} has commission_percent={row.commission_percent!r}. "
            f"Set a value from 0 to 100 in the {PANEL}; it will not be clamped."
        )
    if not 0 <= row.vat_percent <= 100:
        raise TariffNotConfigured(
            f"active tariff {row.id} has vat_percent={row.vat_percent!r}. "
            f"Set a value from 0 to 100 in the {PANEL}; it will not be clamped."
        )
    if row.currency != "EUR":
        raise TariffNotConfigured(
            f"active tariff {row.id} has currency={row.currency!r}; this product "
            "currently settles only EUR and will not guess or convert a currency."
        )

    return Tariff(
        price_cents_per_minute=price,
        commission_percent=row.commission_percent,
        min_topup_cents=row.min_topup_cents,
        max_topup_cents=row.max_topup_cents,
        min_call_balance_cents=row.min_call_balance_cents,
        vat_percent=row.vat_percent,
        currency=row.currency,
    )


def stage_tariff(
    db: Session,
    *,
    price_cents_per_minute: int,
    commission_percent: int,
    min_topup_cents: int,
    max_topup_cents: int,
    # Required, not defaulted: the panel sends both, and a default here
    # would be a value the Owner did not choose reaching the tariff table.
    min_call_balance_cents: int,
    vat_percent: int,
    created_by: str | None = None,
    note: str | None = None,
) -> AgentCallPricing:
    """Stage a new active tariff and retire the previous one.

    Validation is strict because these four numbers are the whole
    commercial model and they arrive from a form. The caller owns the
    transaction, allowing the Owner route to commit the audit row atomically.
    """
    if price_cents_per_minute < 1:
        raise ValueError("price_cents_per_minute must be at least 1")
    if not 0 <= commission_percent <= 100:
        raise ValueError("commission_percent must be between 0 and 100")
    if min_topup_cents < 1:
        raise ValueError("min_topup_cents must be at least 1")
    if max_topup_cents < min_topup_cents:
        raise ValueError("max_topup_cents must be at least min_topup_cents")
    if not 0 <= vat_percent <= 100:
        raise ValueError("vat_percent must be between 0 and 100")
    if min_call_balance_cents < 1:
        raise ValueError("min_call_balance_cents must be at least 1")
    if min_call_balance_cents > min_topup_cents:
        raise ValueError(
            "min_call_balance_cents cannot exceed min_topup_cents — a customer "
            "who paid the minimum would be unable to call"
        )
    # A minimum top-up that cannot buy one minute would sell the customer
    # zero minutes for real money. Checked through the same split the wallet
    # uses, VAT included — a guard that computes the sum its own way validates
    # a tariff the product will not actually apply.
    candidate = Tariff(
        price_cents_per_minute=price_cents_per_minute,
        commission_percent=commission_percent,
        min_topup_cents=min_topup_cents,
        max_topup_cents=max_topup_cents,
        min_call_balance_cents=min_call_balance_cents,
        vat_percent=vat_percent,
    )
    credit = candidate.credit_for(min_topup_cents)
    if credit < price_cents_per_minute:
        raise ValueError(
            f"a minimum top-up of {min_topup_cents} at {commission_percent}% "
            f"commission and {vat_percent}% VAT yields {credit} cents of credit, "
            f"which buys no minutes at {price_cents_per_minute} cents/min"
        )

    # Serialize competing Owner writes. Without this lock, two simultaneous
    # saves can both retire the same active row and then each insert a new
    # active tariff. PostgreSQL honours FOR UPDATE; SQLite safely ignores it
    # in unit tests.
    db.query(AgentCallPricing).filter(AgentCallPricing.active.is_(True)).with_for_update().all()
    db.query(AgentCallPricing).filter(AgentCallPricing.active.is_(True)).update(
        {"active": False}, synchronize_session=False
    )
    row = AgentCallPricing(
        id=f"acp_{uuid.uuid4().hex}",
        price_cents_per_minute=price_cents_per_minute,
        commission_percent=commission_percent,
        min_topup_cents=min_topup_cents,
        max_topup_cents=max_topup_cents,
        min_call_balance_cents=min_call_balance_cents,
        vat_percent=vat_percent,
        currency="EUR",
        active=True,
        note=note,
        created_by=created_by,
        created_at=datetime.now(UTC),
    )
    db.add(row)
    db.flush()
    return row


def set_tariff(
    db: Session,
    *,
    price_cents_per_minute: int,
    commission_percent: int,
    min_topup_cents: int,
    max_topup_cents: int,
    min_call_balance_cents: int,
    vat_percent: int,
    created_by: str | None = None,
    note: str | None = None,
) -> AgentCallPricing:
    """Append and commit a tariff for trusted service/seed callers.

    HTTP mutations use :func:`stage_tariff` so price and audit commit together.
    Every monetary field remains required: this wrapper supplies no price.
    """
    row = stage_tariff(
        db,
        price_cents_per_minute=price_cents_per_minute,
        commission_percent=commission_percent,
        min_topup_cents=min_topup_cents,
        max_topup_cents=max_topup_cents,
        min_call_balance_cents=min_call_balance_cents,
        vat_percent=vat_percent,
        created_by=created_by,
        note=note,
    )
    db.commit()
    return row


def seconds_to_cents(seconds: int | None, tariff: Tariff) -> int:
    """Cost of a finished call. Rounds up to whole started minutes.

    A call that never connected costs nothing.
    """
    if not seconds or seconds <= 0:
        return 0
    return math.ceil(seconds / 60) * tariff.charge_cents_per_minute


def cents_to_minutes(cents: int, tariff: Tariff) -> int:
    """Minutes a balance buys. Rounds down; never negative.

    This is the only number the customer sees.
    """
    if cents <= 0:
        return 0
    return cents // tariff.charge_cents_per_minute
