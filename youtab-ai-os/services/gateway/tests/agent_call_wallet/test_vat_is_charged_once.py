"""VAT is taken once, when the customer pays, and it says so on the invoice.

It used to be taken twice. `gross_price_cents_per_minute` multiplied the
Owner's net price by ``(100 + vat_percent)`` and every minute was debited at
that rate — while the top-up had *already* had VAT deducted from it by
``invoices._split_vat``, because a Mollie payment is VAT-inclusive under Dutch
law. So the same 21% came off twice: once from the payment and once from every
minute the payment bought.

With the live tariff (89 c/min, 21%) a EUR 10.00 top-up bought 7 minutes and
the customer paid EUR 1.43 for each. Charging once, the same EUR 10.00 buys 9
minutes at EUR 1.11. Nobody was overcharged in production — no live payment had
settled yet — but the arithmetic was wrong and the invoice disagreed with the
ledger, which is the part that would not have been noticed.

What is pinned here is the property, not the numbers: the parts of a payment
sum to the payment, the VAT recorded equals the VAT the invoice prints, and a
minute costs what the Owner typed.
"""

from __future__ import annotations

import pytest
from app.agent_call_wallet import tariff
from app.agent_call_wallet.invoices import _split_vat
from app.db.agent_call_wallet_models import AgentCallPricing
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

#: Production's own tariff, so a failure here is a failure about real money.
LIVE = dict(
    price_cents_per_minute=89,
    commission_percent=21,
    min_topup_cents=1000,
    max_topup_cents=50_000,
    min_call_balance_cents=100,
    vat_percent=21,
)


def make(**overrides) -> tariff.Tariff:
    return tariff.Tariff(**{**LIVE, **overrides})


@pytest.fixture()
def db():
    """An empty pricing table: these tests are about what set_tariff accepts."""
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    AgentCallPricing.__table__.create(engine)
    session = sessionmaker(bind=engine)()
    try:
        yield session
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Once, not twice
# ---------------------------------------------------------------------------


def test_a_minute_costs_what_the_owner_typed():
    t = make()

    assert t.charge_cents_per_minute == 89, (
        "the per-minute charge must be the Owner's price with nothing added; "
        "adding VAT here is the second charge"
    )


def test_a_minute_does_not_move_when_vat_does():
    """The tax rate changing must not silently reprice the product."""
    assert make(vat_percent=0).charge_cents_per_minute == 89
    assert make(vat_percent=21).charge_cents_per_minute == 89
    assert make(vat_percent=99).charge_cents_per_minute == 89


def test_vat_comes_out_of_the_payment_not_on_top_of_it():
    """A Mollie payment is what the customer agreed to pay, tax included."""
    t = make()

    vat = t.vat_inside(1000)

    assert vat == 174, "EUR 10.00 at 21% contains EUR 1.74 of VAT"
    assert vat < 1000, "VAT cannot exceed the payment it came out of"


def test_no_vat_rate_means_no_vat():
    assert make(vat_percent=0).vat_inside(1000) == 0


def test_the_ledger_and_the_invoice_agree_to_the_cent():
    """Two code paths computed the tax; they have to produce one number.

    `invoices._split_vat` prints the figure the customer sees. If the wallet
    records a different one, the books disagree with the documents and the
    difference is only visible to whoever reconciles them.
    """
    t = make()

    for paid in (100, 999, 1000, 1234, 5000, 12345, 50_000):
        _, invoice_vat = _split_vat(paid, t.vat_percent)

        assert t.vat_inside(paid) == invoice_vat, f"ledger and invoice differ at {paid}"


# ---------------------------------------------------------------------------
# The payment is fully accounted for
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("paid", [100, 999, 1000, 1001, 1234, 5000, 12345, 50_000])
@pytest.mark.parametrize("commission", [0, 1, 21, 30])
def test_every_cent_of_a_payment_is_one_of_the_three_parts(paid, commission):
    """Tax, our cut, their credit — and nothing left over.

    A residual cent is not a rounding curiosity: it is money that arrived and
    is recorded nowhere, which is how a ledger stops balancing.
    """
    t = make(commission_percent=commission)

    vat, our_cut, credit = t.split_topup(paid)

    assert vat + our_cut + credit == paid
    assert vat >= 0 and our_cut >= 0 and credit >= 0, "no part of a payment is negative"


def test_the_commission_is_taken_on_the_net_not_the_tax():
    """Tax collected for the state is not revenue to take a cut of."""
    t = make(commission_percent=21)

    vat, our_cut, _ = t.split_topup(1000)

    assert our_cut == t.commission_on(1000 - vat)
    assert our_cut < t.commission_on(1000), "the cut was taken on the tax as well"


def test_credit_is_what_split_topup_leaves():
    """One implementation, so the wallet and the panel cannot drift."""
    t = make()

    assert t.credit_for(5000) == t.split_topup(5000)[2]


# ---------------------------------------------------------------------------
# What the customer gets for the money
# ---------------------------------------------------------------------------


def test_ten_euros_buys_more_minutes_than_it_did():
    """The regression stated as the customer experiences it."""
    t = make(commission_percent=1)

    minutes = tariff.cents_to_minutes(t.credit_for(1000), t)

    assert minutes == 9, f"EUR 10.00 should buy 9 minutes at 89 c/min, got {minutes}"


def test_a_started_minute_is_charged_at_the_net_price():
    t = make()

    assert tariff.seconds_to_cents(1, t) == 89, "a started minute is a whole minute"
    assert tariff.seconds_to_cents(61, t) == 178, "two started minutes, net"
    assert tariff.seconds_to_cents(0, t) == 0, "no seconds, no charge"


def test_the_floor_still_covers_a_whole_minute():
    """The floor is compared against the same price the call is charged at."""
    t = make(min_call_balance_cents=1)

    assert t.call_floor_cents >= t.charge_cents_per_minute, (
        "a call allowed to start below one minute's charge cannot pay for its " "own first minute"
    )


# ---------------------------------------------------------------------------
# set_tariff validates through the split it will actually apply
# ---------------------------------------------------------------------------


def test_a_minimum_that_buys_no_minutes_after_vat_is_refused(db):
    """The guard has to use the same split the wallet does.

    A EUR 1.00 minimum at 21% commission and 21% VAT leaves 66c of credit —
    17c VAT, 17c commission. Subtracting commission alone makes it look like
    79c, so the numbers below are chosen to sit between: at 70 c/min the real
    split sells no minute and the VAT-blind one thinks it sells a minute.

    Without this, a tariff that takes real money and delivers nothing would be
    accepted by the panel.
    """
    with pytest.raises(ValueError, match="VAT"):
        tariff.set_tariff(
            db,
            price_cents_per_minute=70,
            commission_percent=21,
            min_topup_cents=100,
            max_topup_cents=50_000,
            min_call_balance_cents=100,
            vat_percent=21,
        )


def test_the_live_tariff_is_accepted(db):
    """A guard that refuses production is a guard that gets removed."""
    row = tariff.set_tariff(db, **LIVE)

    assert row.price_cents_per_minute == 89
    assert row.vat_percent == 21
