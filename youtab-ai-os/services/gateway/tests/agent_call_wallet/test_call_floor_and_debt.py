"""The EUR 1.00 call floor, and what happens when a call outruns credit.

Two owner rules:

* A tenant below the floor cannot start a call at all — not "cannot
  afford a minute", but below a stated absolute amount. The distinction
  matters: at EUR 0.50/min a EUR 0.60 balance buys one minute and then
  goes into debt a second into the second minute.
* When a call does outrun its credit, the owner gets a work item with
  the customer's full details and the call as it was, so a payment
  invoice can go out automatically.
"""

from __future__ import annotations

import pytest
from app.agent_call_wallet import debt, service, tariff
from app.db.agent_call_wallet_models import (
    AgentCallDebtNotice,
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
    for model in (
        AgentCallPricing,
        AgentCallWallet,
        AgentCallWalletTransaction,
        AgentCallDebtNotice,
    ):
        model.__table__.create(engine)
    session = sessionmaker(bind=engine)()
    tariff.set_tariff(
        session,
        price_cents_per_minute=100,
        commission_percent=30,
        min_topup_cents=1000,
        max_topup_cents=50_000,
        min_call_balance_cents=100,
        vat_percent=21,
        created_by="test",
    )
    try:
        yield session
    finally:
        session.close()


def _fund(db, org: str, gross: int, payment: str):
    tx = service.create_pending_topup(db, org_id=org, user_id="u1", gross_cents=gross)
    return service.credit_topup(
        db,
        provider_payment_id=payment,
        paid_cents=gross,
        paid_currency="EUR",
        transaction_id=tx.id,
    )


def _drain_to(db, org: str, target_cents: int):
    """Spend the wallet down to an exact balance, bypassing the tariff."""
    wallet = service.get_or_create_wallet(db, org, "u1")
    wallet.balance_cents = target_cents
    db.commit()


# ---------------------------------------------------------------------------
# The floor
# ---------------------------------------------------------------------------


def test_below_one_euro_cannot_call(db):
    _fund(db, "org-1", 1000, "tr_1")
    _drain_to(db, "org-1", 99)
    with pytest.raises(service.NoCredit):
        service.ensure_call_affordable(db, "org-1", "u1")


def test_the_floor_is_never_below_one_minute(db):
    """The floor may not sit below one minute's charge.

    This test used to assert EUR 1.21 — the Owner's EUR 1.00 floor raised by
    VAT, because a minute was billed with VAT added. VAT is charged once now,
    at top-up, so the minute costs the Owner's EUR 1.00 and the floor he typed
    already covers it exactly.

    The rule is unchanged and still load-bearing: at EUR 5.00/min a EUR 1.00
    floor would let a call start that cannot pay for its own first minute,
    which is what the second half of this suite checks.
    """
    t = tariff.active_tariff(db)
    assert t.min_call_balance_cents == 100, "the owner's stated floor"
    assert t.call_floor_cents == 100, "one minute at the Owner's net price"

    # The boundary is exactly the floor: one cent under is refused.
    _fund(db, "org-1", 1000, "tr_1")
    _drain_to(db, "org-1", 99)
    with pytest.raises(service.NoCredit):
        service.ensure_call_affordable(db, "org-1", "u1")

    _drain_to(db, "org-1", 100)
    assert service.ensure_call_affordable(db, "org-1", "u1").balance_cents == 100


def test_floor_is_independent_of_the_per_minute_price(db):
    """The bug the floor exists to prevent.

    At EUR 0.50/min a EUR 0.60 balance buys one whole minute, so a pure
    minutes test would let the call start — and it would go into debt
    the moment it ran a second past 60.
    """
    tariff.set_tariff(
        db,
        price_cents_per_minute=50,
        commission_percent=30,
        min_topup_cents=1000,
        max_topup_cents=50_000,
        min_call_balance_cents=100,
        vat_percent=21,
    )
    _fund(db, "org-1", 1000, "tr_1")
    _drain_to(db, "org-1", 70)
    t = tariff.active_tariff(db)
    assert (
        t.charge_cents_per_minute == 50
    ), "the minute costs the Owner's price; VAT was taken once at top-up"
    assert tariff.cents_to_minutes(70, t) == 1, "a minute is affordable…"
    with pytest.raises(service.NoCredit):  # …but the EUR 1.00 floor refuses
        service.ensure_call_affordable(db, "org-1", "u1")


def test_floor_never_drops_below_one_minute(db):
    """A floor cheaper than a minute would allow a call that cannot pay
    for its own first minute."""
    tariff.set_tariff(
        db,
        price_cents_per_minute=500,
        commission_percent=30,
        min_topup_cents=1000,
        max_topup_cents=50_000,
        min_call_balance_cents=100,
        vat_percent=21,
    )
    assert (
        tariff.active_tariff(db).call_floor_cents == 500
    ), "the EUR 1.00 floor is raised to one minute at the Owner's price"


def test_floor_above_the_minimum_topup_is_refused(db):
    """A customer who paid the minimum must be able to call."""
    with pytest.raises(ValueError):
        tariff.set_tariff(
            db,
            price_cents_per_minute=100,
            commission_percent=30,
            min_topup_cents=1000,
            max_topup_cents=50_000,
            min_call_balance_cents=2000,
            vat_percent=21,
        )


# ---------------------------------------------------------------------------
# Debt notices
# ---------------------------------------------------------------------------


def test_overrun_raises_a_notice(db):
    _fund(db, "org-1", 1000, "tr_1")  # 579 credit = 5 minutes
    service.charge_for_call(db, org_id="org-1", call_id="c1", seconds=10 * 60, user_id="u1")
    notices = debt.list_notices(db)
    assert len(notices) == 1
    n = notices[0]
    assert n["debt_cents"] == 421
    assert n["balance_after_cents"] == -421
    assert n["charged_cents"] == 1000  # 10 minutes at the net 1.00
    assert n["call_id"] == "c1"
    assert n["resolved"] is False


def test_notice_also_raised_when_balance_lands_exactly_on_zero(db):
    """Zero is the owner's signal too — the customer cannot call again."""
    _fund(db, "org-1", 1000, "tr_1")
    _drain_to(db, "org-1", 500)  # exactly 5 minutes at 1.00
    service.charge_for_call(db, org_id="org-1", call_id="c1", seconds=5 * 60, user_id="u1")
    assert service.owner_view(db, "org-1", "u1")["balance_cents"] == 0
    assert len(debt.list_notices(db)) == 1


def test_no_notice_when_credit_remains(db):
    _fund(db, "org-1", 1000, "tr_1")
    service.charge_for_call(db, org_id="org-1", call_id="c1", seconds=60, user_id="u1")
    assert debt.list_notices(db) == []


def test_one_notice_per_call(db):
    """A retried charge must not produce a second invoice."""
    _fund(db, "org-1", 1000, "tr_1")
    service.charge_for_call(db, org_id="org-1", call_id="c1", seconds=10 * 60, user_id="u1")
    service.charge_for_call(db, org_id="org-1", call_id="c1", seconds=10 * 60, user_id="u1")
    assert len(debt.list_notices(db)) == 1


def test_notice_carries_the_call_snapshot(db):
    _fund(db, "org-1", 1000, "tr_1")
    service.charge_for_call(db, org_id="org-1", call_id="c1", seconds=10 * 60, user_id="u1")
    n = debt.list_notices(db)[0]
    assert n["call"]["call_id"] == "c1"
    assert "user" in n and n["user"]["org_id"] == "org-1"


def test_a_charge_survives_a_failing_notice(db, monkeypatch):
    """A notice is a report; losing one must never lose the money."""
    monkeypatch.setattr(
        service,
        "raise_debt_notice",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    _fund(db, "org-1", 1000, "tr_1")
    tx = service.charge_for_call(db, org_id="org-1", call_id="c1", seconds=10 * 60, user_id="u1")
    assert tx is not None
    assert service.owner_view(db, "org-1", "u1")["balance_cents"] == -421


# ---------------------------------------------------------------------------
# The invoice email
# ---------------------------------------------------------------------------


def test_invoice_is_not_sent_automatically_unless_enabled(db, monkeypatch):
    """Reaching a real customer's inbox is an opt-in, not a default."""
    monkeypatch.delenv("AGENT_CALL_DEBT_INVOICE_EMAIL", raising=False)
    sent: list = []
    monkeypatch.setattr(debt, "send_invoice_for", lambda *a, **k: sent.append(1))
    _fund(db, "org-1", 1000, "tr_1")
    service.charge_for_call(db, org_id="org-1", call_id="c1", seconds=10 * 60, user_id="u1")
    assert sent == []
    assert debt.list_notices(db)[0]["invoice_email_sent"] is False


def test_invoice_without_an_email_address_records_why(db):
    _fund(db, "org-1", 1000, "tr_1")
    service.charge_for_call(db, org_id="org-1", call_id="c1", seconds=10 * 60, user_id="u1")
    notice_id = debt.list_notices(db)[0]["id"]
    assert debt.send_invoice_for(db, notice_id=notice_id) is False
    assert "no email" in (debt.list_notices(db)[0]["invoice_email_error"] or "")


def test_invoice_send_is_idempotent(db, monkeypatch):
    _fund(db, "org-1", 1000, "tr_1")
    service.charge_for_call(db, org_id="org-1", call_id="c1", seconds=10 * 60, user_id="u1")
    notice = db.query(AgentCallDebtNotice).first()
    notice.user_snapshot = {**notice.user_snapshot, "email": "customer@example.com"}
    db.commit()

    calls: list = []
    import app.email.service as email_service

    monkeypatch.setattr(email_service, "send_email", lambda **kw: calls.append(kw))
    assert debt.send_invoice_for(db, notice_id=notice.id) is True
    assert debt.send_invoice_for(db, notice_id=notice.id) is False
    assert len(calls) == 1
    assert "EUR 4.21" in calls[0]["html_body"], "the debt the customer owes"


def test_failed_send_is_recorded_and_not_raised(db, monkeypatch):
    _fund(db, "org-1", 1000, "tr_1")
    service.charge_for_call(db, org_id="org-1", call_id="c1", seconds=10 * 60, user_id="u1")
    notice = db.query(AgentCallDebtNotice).first()
    notice.user_snapshot = {**notice.user_snapshot, "email": "customer@example.com"}
    db.commit()

    import app.email.service as email_service

    def boom(**kw):
        raise RuntimeError("smtp down")

    monkeypatch.setattr(email_service, "send_email", boom)
    assert debt.send_invoice_for(db, notice_id=notice.id) is False
    row = debt.list_notices(db)[0]
    assert row["invoice_email_sent"] is False
    assert "smtp down" in (row["invoice_email_error"] or "")


# ---------------------------------------------------------------------------
# Billing-exempt accounts (the owner's own)
# ---------------------------------------------------------------------------


def _exempt(db, org: str):
    wallet = service.get_or_create_wallet(db, org, "u1")
    wallet.billing_exempt = True
    db.commit()
    return wallet


def test_exempt_account_calls_with_no_credit(db):
    """The owner does not pay themselves — and needs no top-up to call."""
    _exempt(db, "org-owner")
    assert service.ensure_call_affordable(db, "org-owner", "u1").billing_exempt is True


def test_exempt_account_is_never_charged(db):
    _exempt(db, "org-owner")
    service.charge_for_call(db, org_id="org-owner", call_id="c1", seconds=10 * 60, user_id="u1")
    assert service.owner_view(db, "org-owner", "u1")["balance_cents"] == 0
    assert service.owner_view(db, "org-owner", "u1")["in_debt"] is False


def test_exempt_call_is_still_metered_at_the_real_tariff(db):
    """A free call is not a free call for us — the cost must stay visible."""
    _exempt(db, "org-owner")
    tx = service.charge_for_call(
        db, org_id="org-owner", call_id="c1", seconds=10 * 60, user_id="u1"
    )
    assert tx is not None
    assert tx.kind == "exempt_call", "must not count as revenue"
    assert tx.amount_cents == 1000, "recorded at the Owner's real tariff"
    assert tx.billed_seconds == 600


def test_exempt_account_raises_no_debt_notice(db):
    _exempt(db, "org-owner")
    service.charge_for_call(db, org_id="org-owner", call_id="c1", seconds=10 * 60, user_id="u1")
    assert debt.list_notices(db) == []


def test_exempt_view_shows_unlimited_not_zero_minutes(db):
    """Showing "0 minutes" to an exempt account would read as blocked."""
    _exempt(db, "org-owner")
    view = service.wallet_view(db, "org-owner", "u1")
    assert view["unlimited"] is True
    assert view["can_place_call"] is True
    assert view["minutes_available"] is None


def test_exemption_is_per_account_not_global(db):
    _exempt(db, "org-owner")
    with pytest.raises(service.NoCredit):
        service.ensure_call_affordable(db, "org-customer", "u1")


def test_exempt_charge_is_idempotent_per_call(db):
    _exempt(db, "org-owner")
    assert service.charge_for_call(db, org_id="org-owner", call_id="c1", seconds=60, user_id="u1")
    assert (
        service.charge_for_call(db, org_id="org-owner", call_id="c1", seconds=60, user_id="u1")
        is None
    )
