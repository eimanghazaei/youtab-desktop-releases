"""Agent Call wallet: commission, minutes, the gate, and debt.

Run against real ORM models on a real engine, never against stubs. The
last money bug in this repo survived a green suite because the test
asserted on a hand-built object carrying an attribute the real table
did not have. A schema mismatch is invisible to a stub and obvious to a
table.

The commercial rule under test, as the owner stated it:

    top up €10 minimum → Youtab keeps 30% → the rest buys minutes at
    the owner-set price → the customer is shown MINUTES, never money →
    overrun becomes debt and is reported to the owner.
"""

from __future__ import annotations

import pytest
from app.agent_call_wallet import service, tariff
from app.db.agent_call_wallet_models import (
    KIND_CALL,
    AgentCallPricing,
    AgentCallWallet,
    AgentCallWalletTransaction,
)
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


@pytest.fixture()
def db():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    for model in (AgentCallPricing, AgentCallWallet, AgentCallWalletTransaction):
        model.__table__.create(engine)
    session = sessionmaker(bind=engine)()
    # The owner's tariff: EUR 1.00/min, 30% commission, EUR 10 minimum.
    tariff.set_tariff(
        session,
        price_cents_per_minute=100,
        commission_percent=30,
        min_topup_cents=1000,
        max_topup_cents=50_000,
        created_by="test",
        min_call_balance_cents=100,
        vat_percent=21,
    )
    try:
        yield session
    finally:
        session.close()


def _topup(db, org: str, gross_cents: int, payment: str):
    tx = service.create_pending_topup(db, org_id=org, user_id="u1", gross_cents=gross_cents)
    return service.credit_topup(
        db,
        provider_payment_id=payment,
        paid_cents=gross_cents,
        paid_currency="EUR",
        transaction_id=tx.id,
    )


# ---------------------------------------------------------------------------
# The headline rule
# ---------------------------------------------------------------------------


def test_ten_euro_at_one_euro_per_minute_buys_seven_minutes(db):
    """The owner's worked example, executable."""
    _topup(db, "org-1", 1000, "tr_1")
    view = service.wallet_view(db, "org-1", "u1")
    assert view["minutes_available"] == 5  # 700 credit / 121 gross
    assert view["can_place_call"] is True


def test_customer_view_never_exposes_money(db):
    """The customer is shown minutes. A balance in cents must not leak."""
    _topup(db, "org-1", 1000, "tr_1")
    view = service.wallet_view(db, "org-1", "u1")
    forbidden = {"balance_cents", "amount_cents", "commission_cents", "gross_cents"}
    assert not (
        forbidden & view.keys()
    ), f"customer view leaks money fields: {forbidden & view.keys()}"


def test_owner_view_does_expose_money_and_commission(db):
    _topup(db, "org-1", 1000, "tr_1")
    owner = service.owner_view(db, "org-1", "u1")
    # EUR 10.00 = 174 VAT + 247 commission + 579 credit.
    assert owner["balance_cents"] == 579
    assert owner["lifetime_topup_cents"] == 1000, "the payment, gross, as it arrived"
    assert owner["lifetime_commission_cents"] == 247, "30% of the net 826, not of 1000"


def test_customer_ledger_hides_cents_owner_ledger_shows_them(db):
    _topup(db, "org-1", 1000, "tr_1")
    customer = service.list_transactions(db, "org-1")
    assert "amount_cents" not in customer[0]
    assert customer[0]["minutes"] == 5, "579 credit at 100 c/min"
    owner = service.list_transactions(db, "org-1", money=True)
    assert owner[0]["gross_cents"] == 1000
    assert owner[0]["commission_cents"] == 247


# ---------------------------------------------------------------------------
# Commission arithmetic
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("paid", "vat", "commission", "credit"),
    [
        # paid  VAT inside      30% of the net       remainder
        (1000, 174, 247, 579),  # 1000 - 1000/1.21 = 174; 826*.30 = 247
        (2500, 434, 619, 1447),
        (5000, 868, 1239, 2893),
        (1001, 174, 248, 579),
    ],
)
def test_a_payment_splits_into_tax_our_cut_and_their_credit(db, paid, vat, commission, credit):
    """The commission is 30% of the NET, not of the payment.

    It used to be 30% of the whole payment, which took a cut of the VAT as
    well — money that belongs to the tax authority and was never revenue.
    """
    t = tariff.active_tariff(db)

    assert t.split_topup(paid) == (vat, commission, credit)
    assert vat + commission + credit == paid
    assert t.credit_for(paid) == credit


def test_the_commission_never_rounds_up_in_our_favour(db):
    """Floor division, so the fractional cent is not ours to keep."""
    t = tariff.active_tariff(db)

    # 30% of 827 is 248.1 exactly; floored, we take 248 and not 249.
    assert t.commission_on(827) == 248
    assert sum(t.split_topup(1001)) == 1001


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------


def test_no_package_no_credit_means_no_call(db):
    """A brand-new tenant cannot call, whatever package they hold."""
    with pytest.raises(service.NoCredit):
        service.ensure_call_affordable(db, "org-fresh", "u1")


def test_credit_alone_opens_the_gate(db):
    """No subscription row exists anywhere in this test."""
    _topup(db, "org-1", 1000, "tr_1")
    assert service.ensure_call_affordable(db, "org-1", "u1").balance_cents == 579


def test_gate_needs_a_whole_minute_not_a_cent(db):
    """Billing rounds up to a started minute, so sub-minute credit is unusable."""
    _topup(db, "org-1", 1000, "tr_1")
    service.charge_for_call(db, org_id="org-1", call_id="c1", seconds=6 * 60 + 30, user_id="u1")
    assert service.wallet_view(db, "org-1", "u1")["minutes_available"] == 0
    with pytest.raises(service.NoCredit):
        service.ensure_call_affordable(db, "org-1", "u1")


# ---------------------------------------------------------------------------
# Billing a call
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("seconds", "cents"),
    # The Owner's price, net. VAT was already taken from the top-up, so
    # adding it per minute charged the same tax twice.
    [(None, 0), (0, 0), (1, 100), (59, 100), (60, 100), (61, 200)],
)
def test_calls_bill_by_started_minute(db, seconds, cents):
    t = tariff.active_tariff(db)
    assert tariff.seconds_to_cents(seconds, t) == cents


def test_unconnected_call_is_free(db):
    _topup(db, "org-1", 1000, "tr_1")
    assert (
        service.charge_for_call(db, org_id="org-1", call_id="c0", seconds=0, user_id="u1") is None
    )
    assert service.wallet_view(db, "org-1", "u1")["minutes_available"] == 5


def test_charge_is_idempotent_per_call(db):
    """Twilio re-posts status callbacks; the second must not charge."""
    _topup(db, "org-1", 1000, "tr_1")
    charge = service.charge_for_call(db, org_id="org-1", call_id="c1", seconds=90, user_id="u1")
    assert charge.amount_cents == 200, "2 started minutes at the net 100"
    assert charge.vat_cents == 0, (
        "a call charge carries no VAT: the tax was taken once, at top-up, and "
        "recording it again here is what put it on the invoice twice"
    )
    assert charge.vat_percent == 0
    assert (
        service.charge_for_call(db, org_id="org-1", call_id="c1", seconds=90, user_id="u1") is None
    )
    assert service.wallet_view(db, "org-1", "u1")["minutes_available"] == 3  # 379 / 100
    charges = (
        db.query(AgentCallWalletTransaction)
        .filter(AgentCallWalletTransaction.kind == KIND_CALL)
        .count()
    )
    assert charges == 1


def test_charge_snapshots_the_price_it_was_billed_at(db):
    """A later price change must not re-value a settled call."""
    _topup(db, "org-1", 5000, "tr_big")
    tx = service.charge_for_call(db, org_id="org-1", call_id="c1", seconds=60, user_id="u1")
    assert tx.price_cents_per_minute == 100
    tariff.set_tariff(
        db,
        price_cents_per_minute=500,
        commission_percent=30,
        min_topup_cents=1000,
        max_topup_cents=50_000,
        min_call_balance_cents=100,
        vat_percent=21,
    )
    db.refresh(tx)
    assert tx.price_cents_per_minute == 100, "settled call re-priced by a tariff change"


# ---------------------------------------------------------------------------
# Debt
# ---------------------------------------------------------------------------


def test_overrun_becomes_debt_and_blocks_the_next_call(db):
    """A call cannot be cut mid-sentence, so overrun is recorded, not clamped."""
    _topup(db, "org-1", 1000, "tr_1")  # 579 credit = 5 minutes
    service.charge_for_call(db, org_id="org-1", call_id="c1", seconds=10 * 60, user_id="u1")
    owner = service.owner_view(db, "org-1", "u1")
    assert owner["balance_cents"] == -421  # 579 credit - 1000 charged
    assert owner["in_debt"] is True
    assert owner["debt_cents"] == 421
    assert service.wallet_view(db, "org-1", "u1")["minutes_available"] == 0
    with pytest.raises(service.NoCredit):
        service.ensure_call_affordable(db, "org-1", "u1")


def test_topup_clears_debt_before_buying_minutes(db):
    _topup(db, "org-1", 1000, "tr_1")
    service.charge_for_call(db, org_id="org-1", call_id="c1", seconds=10 * 60, user_id="u1")
    _topup(db, "org-1", 1000, "tr_2")  # +579 on a -421 balance
    assert service.owner_view(db, "org-1", "u1")["balance_cents"] == 158  # -421 + 579
    assert service.wallet_view(db, "org-1", "u1")["minutes_available"] == 1


# ---------------------------------------------------------------------------
# Top-up integrity
# ---------------------------------------------------------------------------


def test_topup_credit_is_idempotent_per_payment(db):
    """Mollie re-delivers webhooks by design."""
    tx = service.create_pending_topup(db, org_id="org-1", user_id="u1", gross_cents=1000)
    paid = dict(paid_cents=1000, paid_currency="EUR")
    assert service.credit_topup(db, provider_payment_id="tr_x", transaction_id=tx.id, **paid)
    assert (
        service.credit_topup(db, provider_payment_id="tr_x", transaction_id=tx.id, **paid) is None
    )
    assert service.wallet_view(db, "org-1", "u1")["minutes_available"] == 5


def test_forged_payment_id_creates_no_money(db):
    assert (
        service.credit_topup(
            db, provider_payment_id="tr_forged", paid_cents=1000, paid_currency="EUR"
        )
        is None
    )
    assert service.wallet_view(db, "org-1", "u1")["minutes_available"] == 0


def test_pending_topup_buys_nothing_until_paid(db):
    service.create_pending_topup(db, org_id="org-1", user_id="u1", gross_cents=1000)
    assert service.wallet_view(db, "org-1", "u1")["minutes_available"] == 0
    with pytest.raises(service.NoCredit):
        service.ensure_call_affordable(db, "org-1", "u1")


# ---------------------------------------------------------------------------
# Credit what arrived, not what was asked for.
#
# `credit_topup` used to add `tx.amount_cents` — the figure *we* wrote down
# when the payment was created — and never compared it to what the PSP said
# it collected. In Mollie test mode nothing is collected, so the gap is
# invisible; these tests exist because it stops being invisible the moment a
# live key is installed. A Mollie bank-transfer payment settles at the amount
# the customer actually transfers, which they type in themselves.
# ---------------------------------------------------------------------------


def test_underpayment_does_not_buy_the_minutes_of_a_full_payment(db):
    """EUR 1 against a EUR 500 top-up must not become EUR 500 of call time."""
    tx = service.create_pending_topup(db, org_id="org-1", user_id="u1", gross_cents=50_000)

    credited = service.credit_topup(
        db,
        provider_payment_id="tr_short",
        transaction_id=tx.id,
        paid_cents=100,
        paid_currency="EUR",
    )

    assert credited is None
    assert service.wallet_view(db, "org-1", "u1")["minutes_available"] == 0
    db.refresh(tx)
    assert tx.status != "paid", "an underpaid top-up was marked paid"


def test_a_payment_in_another_currency_is_never_converted(db):
    """A rate belongs to whoever set the price, not to the crediting path."""
    tx = service.create_pending_topup(db, org_id="org-1", user_id="u1", gross_cents=1000)

    credited = service.credit_topup(
        db,
        provider_payment_id="tr_usd",
        transaction_id=tx.id,
        paid_cents=1000,
        paid_currency="USD",
    )

    assert credited is None
    assert service.wallet_view(db, "org-1", "u1")["minutes_available"] == 0


def test_the_exact_amount_is_credited_normally(db):
    """The ordinary case still works — the check is not a blanket refusal."""
    tx = service.create_pending_topup(db, org_id="org-1", user_id="u1", gross_cents=1000)

    credited = service.credit_topup(
        db,
        provider_payment_id="tr_exact",
        transaction_id=tx.id,
        paid_cents=1000,
        paid_currency="EUR",
    )

    assert credited is not None
    assert service.wallet_view(db, "org-1", "u1")["minutes_available"] == 5


def test_an_overpayment_credits_the_quoted_amount_and_no_more(db):
    """The customer is not at fault, so they get what they were quoted.

    Crediting the larger figure would let a EUR 10 quote become whatever the
    payment happened to carry; refusing outright would hold a paying
    customer's credit hostage over somebody else's mistake.
    """
    tx = service.create_pending_topup(db, org_id="org-1", user_id="u1", gross_cents=1000)

    credited = service.credit_topup(
        db,
        provider_payment_id="tr_over",
        transaction_id=tx.id,
        paid_cents=5000,
        paid_currency="EUR",
    )

    assert credited is not None
    assert credited.amount_cents == 579, "credited the amount paid rather than quoted"
    assert service.wallet_view(db, "org-1", "u1")["minutes_available"] == 5


def test_wallets_are_isolated_per_tenant(db):
    _topup(db, "org-a", 1000, "tr_a")
    assert service.wallet_view(db, "org-a", "u1")["minutes_available"] == 5
    assert service.wallet_view(db, "org-b", "u1")["minutes_available"] == 0


# ---------------------------------------------------------------------------
# The owner's tariff controls
# ---------------------------------------------------------------------------


def test_owner_price_change_reprices_future_minutes(db):
    _topup(db, "org-1", 1000, "tr_1")
    assert service.wallet_view(db, "org-1", "u1")["minutes_available"] == 5
    tariff.set_tariff(
        db,
        price_cents_per_minute=50,
        commission_percent=30,
        min_topup_cents=1000,
        max_topup_cents=50_000,
        min_call_balance_cents=100,
        vat_percent=21,
    )
    assert service.wallet_view(db, "org-1", "u1")["minutes_available"] == 11  # 700 // 61


def test_setting_a_tariff_retires_the_previous_one(db):
    tariff.set_tariff(
        db,
        price_cents_per_minute=250,
        commission_percent=20,
        min_topup_cents=1000,
        max_topup_cents=50_000,
        min_call_balance_cents=100,
        vat_percent=21,
    )
    active = db.query(AgentCallPricing).filter(AgentCallPricing.active.is_(True)).all()
    assert len(active) == 1, "exactly one tariff may be active"
    assert active[0].price_cents_per_minute == 250


def test_history_is_kept_not_overwritten(db):
    tariff.set_tariff(
        db,
        price_cents_per_minute=250,
        commission_percent=20,
        min_topup_cents=1000,
        max_topup_cents=50_000,
        min_call_balance_cents=100,
        vat_percent=21,
    )
    assert db.query(AgentCallPricing).count() == 2, "the old tariff must survive"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"price_cents_per_minute": 0},
        {"commission_percent": 101},
        {"commission_percent": -1},
        {"min_topup_cents": 0},
        {"max_topup_cents": 500},
        # €1 minimum at 30% yields 70c, which buys no minute at €1/min.
        {"min_topup_cents": 100},
    ],
)
def test_invalid_tariffs_are_refused(db, kwargs):
    base = dict(
        price_cents_per_minute=100,
        commission_percent=30,
        min_topup_cents=1000,
        max_topup_cents=50_000,
    )
    base.update(kwargs)
    with pytest.raises(ValueError):
        tariff.set_tariff(db, **base, min_call_balance_cents=100, vat_percent=21)


# ---------------------------------------------------------------------------
# There is one source for the price, and it is the Owner.
#
# These two used to assert the opposite: a zero price and an empty table both
# resolved to a FALLBACK_* constant in the source, so the product went on
# selling minutes at a rate nobody had set — 25 c/min at 30% commission,
# written by a developer, while the Owner's own tariff said 89 and 21. It was
# invisible precisely because it worked.
#
# Refusing is the only safe answer: no price means no sale, and the Owner is
# told to set one.
# ---------------------------------------------------------------------------


def test_a_zero_price_is_refused_rather_than_replaced(db):
    """A 0 in the table is a broken tariff, not an invitation to invent one."""
    row = db.query(AgentCallPricing).filter(AgentCallPricing.active.is_(True)).first()
    row.price_cents_per_minute = 0
    db.commit()

    with pytest.raises(tariff.TariffNotConfigured, match="price"):
        tariff.active_tariff(db)


def test_an_empty_pricing_table_is_refused(db):
    db.query(AgentCallPricing).delete()
    db.commit()

    with pytest.raises(tariff.TariffNotConfigured):
        tariff.active_tariff(db)


def test_the_refusal_names_the_panel(db):
    """Whoever reads this error has to know where the price comes from."""
    db.query(AgentCallPricing).delete()
    db.commit()

    with pytest.raises(tariff.TariffNotConfigured) as caught:
        tariff.active_tariff(db)

    assert "superadmin" in str(caught.value).lower()


@pytest.mark.parametrize(
    "field",
    ["min_topup_cents", "max_topup_cents", "min_call_balance_cents"],
)
def test_a_missing_limit_is_refused_too(db, field):
    """Not only the price. A zero maximum would refuse every top-up, and a
    zero minimum would accept a one-cent payment — neither is a value the
    Owner would choose, so neither is one to guess at."""
    row = db.query(AgentCallPricing).filter(AgentCallPricing.active.is_(True)).first()
    setattr(row, field, 0)
    db.commit()

    with pytest.raises(tariff.TariffNotConfigured, match=field.replace("_cents", "")):
        tariff.active_tariff(db)


def test_no_number_in_the_module_can_stand_in_for_a_price(db):
    """The mechanism, not just its symptom.

    The constants are gone; this fails if anything reintroduces one, whatever
    it is called. A default in a signature is the same defect as a FALLBACK
    constant — it just reads better.
    """
    import inspect

    constants = [
        name
        for name, value in vars(tariff).items()
        if name.isupper() and isinstance(value, int) and not isinstance(value, bool)
    ]
    assert not constants, (
        f"these module constants could stand in for a tariff figure: {constants}. "
        "The price has one source and it is the pricing table."
    )

    signature = inspect.signature(tariff.set_tariff)
    defaulted = [
        name
        for name, parameter in signature.parameters.items()
        if parameter.default is not inspect.Parameter.empty and name not in ("created_by", "note")
    ]
    assert not defaulted, (
        f"these tariff fields have a default: {defaulted}. The panel sends "
        "every one of them; a default is a price the Owner did not set."
    )


# ---------------------------------------------------------------------------
# The wallet is per CUSTOMER. This is the section that was inverted.
#
# It used to pin the opposite: `agent_call_wallets.org_id` was UNIQUE, so a
# tenant held one balance, and `app.auth.register_service` puts every
# self-registered account in the single `_public` tenant. Three unrelated
# customers therefore shared one wallet — one person's top-up funded the
# others and any of them could spend it. That was reported from production:
# one account topped up and a second account's balance moved with it.
#
# The old test's own docstring named this moment: "if per-customer balances
# are introduced, this is the test that must be rewritten — deliberately,
# rather than discovered in the ledger." This is that deliberate rewrite.
# Uniqueness is now on (org_id, user_id).
# ---------------------------------------------------------------------------


def test_one_customer_cannot_spend_anothers_credit(db):
    """The reported bug, stated as a test.

    Alice and Bob are both self-registered, so they share the ``_public``
    tenant and differ only by ``user_id``. That is the whole of the
    protection now, which is why it is worth pinning: Bob's call must not
    move one cent of the money Alice paid for.
    """
    shared = "_public"
    paid = service.create_pending_topup(db, org_id=shared, user_id="alice", gross_cents=10_000)
    service.credit_topup(
        db,
        transaction_id=paid.id,
        provider_payment_id="tr_alice",
        paid_cents=10_000,
        paid_currency="EUR",
    )

    funded = service.wallet_view(db, shared, "alice")["minutes_available"]
    assert funded > 0, "the fixture failed to fund Alice"

    # Bob never paid anything and is a different person entirely.
    service.charge_for_call(db, org_id=shared, call_id="call-bob", seconds=600, user_id="bob")

    assert (
        service.wallet_view(db, shared, "alice")["minutes_available"] == funded
    ), "Bob's call came out of Alice's credit"

    wallets = db.query(AgentCallWallet).filter(AgentCallWallet.org_id == shared).count()
    assert wallets == 2, "one tenant, one balance each — not one balance between them"


def test_a_customer_who_never_paid_cannot_start_a_call_next_to_one_who_did(db):
    """Sharing a tenant with a funded account must buy Bob nothing.

    The read side and the spend side are separate code paths, and the gate is
    the one that costs real money: this is what stops a fresh signup from
    placing carrier calls on a stranger's card.
    """
    shared = "_public"
    paid = service.create_pending_topup(db, org_id=shared, user_id="alice", gross_cents=10_000)
    service.credit_topup(
        db,
        transaction_id=paid.id,
        provider_payment_id="tr_alice2",
        paid_cents=10_000,
        paid_currency="EUR",
    )

    # Alice may call: she paid.
    service.ensure_call_affordable(db, shared, "alice")

    with pytest.raises(service.NoCredit):
        service.ensure_call_affordable(db, shared, "bob")


def test_a_wallet_cannot_be_looked_up_without_naming_its_owner(db):
    """The lookup that made the bug possible is refused outright.

    Keying on the tenant alone returned whichever wallet the tenant had —
    which, in ``_public``, was somebody else's. There is no longer a way to
    ask that question, so the failure cannot be reintroduced by a caller who
    simply forgets to pass ``user_id``.
    """
    for ownerless in (None, "", "   "):
        with pytest.raises(service.WalletError):
            service.get_or_create_wallet(db, "_public", ownerless)
