"""A customer who pays gets an invoice; a customer whose payment fails does not.

The distinction is the whole subject. An invoice asserts that something was
supplied, and Dutch bookkeeping requires the issued series to have no holes in
it. So a failed top-up — no money taken, no credit given — must produce a
notice and must not consume a number, or the series ends up either broken or
padded with documents for supplies that never happened.

Run against real ORM tables. The numbering lives in a UNIQUE column, and a
stub cannot tell you a constraint fired.
"""

from __future__ import annotations

import uuid

import pytest
from app.agent_call_wallet import invoices, service, tariff
from app.db.agent_call_wallet_models import (
    AgentCallDebtNotice,
    AgentCallPricing,
    AgentCallWallet,
    AgentCallWalletTransaction,
)
from app.db.user_models import User
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

ORG = "_public"
CUSTOMER_EMAIL = "customer@example.com"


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
        User,
    ):
        model.__table__.create(engine)
    session = sessionmaker(bind=engine)()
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


@pytest.fixture()
def customer(db):
    user = User(
        id=str(uuid.uuid4()),
        org_id=ORG,
        username="customer",
        email=CUSTOMER_EMAIL,
        hashed_password="x",
        role="viewer",
    )
    db.add(user)
    db.commit()
    return str(user.id)


@pytest.fixture(autouse=True)
def sent(monkeypatch):
    """Capture at the mail boundary, not at ours.

    Faking `invoices._deliver` would hide the two things most worth proving —
    that the from-address really reaches the mailer, and that the document is
    the body being sent. Patching `app.email.service.send_email` exercises the
    whole path up to SMTP and stops exactly there.
    """
    import app.email.service as mail

    box: list[dict] = []
    monkeypatch.setattr(mail, "send_email", lambda **kw: box.append(kw) or {"sent": True})
    return box


def _paid_topup(db, customer, gross=1000, payment="tr_1"):
    tx = service.create_pending_topup(db, org_id=ORG, user_id=customer, gross_cents=gross)
    service.credit_topup(
        db,
        provider_payment_id=payment,
        paid_cents=gross,
        paid_currency="EUR",
        transaction_id=tx.id,
    )
    return tx.id


# ---------------------------------------------------------------------------
# The numbering.
# ---------------------------------------------------------------------------


def test_the_series_starts_where_the_owners_books_do(db):
    """3336, not 1 — the Owner has already issued 3335 on paper."""
    assert invoices.next_invoice_number(db) == invoices.INVOICE_NUMBER_START == 3336


def test_numbers_run_consecutively(db, customer):
    first = invoices.send_topup_invoice(db, transaction_id=_paid_topup(db, customer))
    second = invoices.send_topup_invoice(
        db, transaction_id=_paid_topup(db, customer, payment="tr_2")
    )
    assert (first, second) == (3336, 3337)


def test_a_second_delivery_reuses_the_number_it_already_issued(db, customer, sent):
    """Mollie redelivers webhooks by design. That must not spend a number."""
    tx_id = _paid_topup(db, customer)

    first = invoices.send_topup_invoice(db, transaction_id=tx_id)
    second = invoices.send_topup_invoice(db, transaction_id=tx_id)

    assert first == second == 3336
    assert len(sent) == 1, "the customer was invoiced twice for one payment"
    assert invoices.next_invoice_number(db) == 3337


def test_a_failed_payment_consumes_no_invoice_number(db, customer, sent):
    """The rule the whole series depends on."""
    tx = service.create_pending_topup(db, org_id=ORG, user_id=customer, gross_cents=2500)
    service.mark_topup_failed(db, transaction_id=tx.id, status="failed")

    assert invoices.send_topup_failed_notice(db, transaction_id=tx.id) is True

    db.refresh(tx)
    assert tx.invoice_number is None, "a failed payment took an invoice number"
    assert invoices.next_invoice_number(db) == 3336, "the series moved for a non-supply"
    assert len(sent) == 1
    assert sent[0]["email_type"] == "agent_call_payment_failed"


def test_an_unpaid_topup_is_not_invoiced(db, customer, sent):
    tx = service.create_pending_topup(db, org_id=ORG, user_id=customer, gross_cents=1000)
    assert invoices.send_topup_invoice(db, transaction_id=tx.id) is None
    assert sent == []


# ---------------------------------------------------------------------------
# What the document says.
# ---------------------------------------------------------------------------


def test_the_invoice_is_addressed_and_sent_from_support(db, customer, sent):
    invoices.send_topup_invoice(db, transaction_id=_paid_topup(db, customer))

    assert len(sent) == 1
    message = sent[0]
    assert message["to"] == CUSTOMER_EMAIL
    assert "0003336" in message["subject"]
    assert message["from_addr"] == "support@youtabgroup.com"


def test_the_totals_add_up_to_what_the_customer_paid(db, customer, sent):
    """An invoice whose lines miss its total by a cent is one an accountant rejects."""
    invoices.send_topup_invoice(db, transaction_id=_paid_topup(db, customer))
    html = sent[0]["html_body"]

    # EUR 10.00 incl. 21% -> 8.26 + 1.74, and the pair must be exact.
    net, vat = invoices._split_vat(1000, 21)
    assert (net, vat) == (826, 174)
    assert net + vat == 1000
    assert "8.26" in html and "1.74" in html and "10.00" in html


@pytest.mark.parametrize("gross", [1000, 1001, 2500, 3333, 5000, 49_999])
def test_net_and_vat_always_reconstruct_the_total(gross):
    net, vat = invoices._split_vat(gross, 21)
    assert net + vat == gross


def test_the_registration_numbers_are_on_every_document(db, customer, sent):
    """A Dutch invoice without KVK and BTW is not a valid invoice."""
    invoices.send_topup_invoice(db, transaction_id=_paid_topup(db, customer))
    tx = service.create_pending_topup(db, org_id=ORG, user_id=customer, gross_cents=2500)
    invoices.send_topup_failed_notice(db, transaction_id=tx.id)

    assert len(sent) == 2
    for message in sent:
        assert "42109728" in message["html_body"]
        assert "NL869775376B01" in message["html_body"]
        assert "support@youtabgroup.com" in message["html_body"]


def test_the_failure_notice_never_calls_itself_an_invoice(db, customer, sent):
    """It says so in as many words, because the customer will wonder."""
    tx = service.create_pending_topup(db, org_id=ORG, user_id=customer, gross_cents=2500)
    invoices.send_topup_failed_notice(db, transaction_id=tx.id)

    html = sent[0]["html_body"]
    assert "This is not an invoice" in html
    assert "no credit was added" in html
    assert "0003336" not in html, "the failure notice carried an invoice number"


def test_the_customer_is_never_shown_the_commission(db, customer, sent):
    """They bought EUR 10 of credit. The 30% margin is ours and stays ours."""
    invoices.send_topup_invoice(db, transaction_id=_paid_topup(db, customer))
    html = sent[0]["html_body"]
    assert "commission" not in html.lower()
    assert "3.00" not in html, "the margin appeared as a line on a customer document"


def test_the_iban_printed_is_the_one_that_validates(db):
    """A wrong IBAN means a customer's transfer bounces, and they blame us."""
    iban = invoices.company()["iban"].replace(" ", "")
    assert len(iban) == 18, "a Dutch IBAN is 18 characters"

    rearranged = iban[4:] + iban[:4]
    numeric = "".join(str(ord(c) - 55) if c.isalpha() else c for c in rearranged)
    assert int(numeric) % 97 == 1, "the configured IBAN fails its own check digits"


def test_the_overdue_invoice_carries_payment_details(db):
    html = invoices.overdue_invoice_html(
        number=3337,
        date="30-07-2026",
        due_date="13-08-2026",
        days_overdue=14,
        customer="Someone",
        email=CUSTOMER_EMAIL,
        gross_cents=1694,
        vat_percent=21,
        detail="3 calls, 14 minutes",
    )
    assert "NL64 INGB 0118 9183 46" in html, "no IBAN — the customer cannot pay it"
    assert "0003337" in html
    assert "16.94" in html


# ---------------------------------------------------------------------------
# Delivery is never allowed to cost the customer their credit.
# ---------------------------------------------------------------------------


def test_a_broken_mail_server_does_not_lose_the_invoice_number(db, customer, monkeypatch):
    """The number is issued, the send fails, the failure is recorded.

    Silently dropping it would leave a hole in the series that nobody notices
    until year end. The Owner needs to be able to find it and send it by hand.
    """
    import app.email.service as mail

    def explode(**_kw):
        raise RuntimeError("smtp is down")

    monkeypatch.setattr(mail, "send_email", explode)
    tx_id = _paid_topup(db, customer)

    number = invoices.send_topup_invoice(db, transaction_id=tx_id)

    assert number == 3336
    tx = db.get(AgentCallWalletTransaction, tx_id)
    assert tx.invoice_number == 3336
    assert tx.invoice_email_sent_at is None
    assert "smtp is down" in (tx.invoice_email_error or "")


def test_missing_captured_vat_never_invents_a_rate_or_spends_an_invoice_number(db, customer, sent):
    tx_id = _paid_topup(db, customer)
    tx = db.get(AgentCallWalletTransaction, tx_id)
    tx.vat_percent = None
    db.commit()

    assert invoices.send_topup_invoice(db, transaction_id=tx_id) is None

    db.refresh(tx)
    assert tx.invoice_number is None
    assert "no captured VAT policy" in (tx.invoice_email_error or "")
    assert sent == []


def test_an_unsendable_invoice_is_never_recorded_as_sent(db, customer, monkeypatch):
    """The mailer declines quietly; the ledger must not call that a delivery.

    ``send_email`` does not raise when SMTP is unconfigured — it returns this
    exact shape. Nothing left the building, so a row claiming otherwise would
    hide the gap behind a number that looks complete.
    """
    import app.email.service as mail

    monkeypatch.setattr(
        mail,
        "send_email",
        lambda **_kw: {"sent": False, "status": "smtp_not_configured", "log_id": "x"},
    )
    tx_id = _paid_topup(db, customer)

    number = invoices.send_topup_invoice(db, transaction_id=tx_id)

    assert number == 3336, "the invoice exists and is owed; only delivery failed"
    tx = db.get(AgentCallWalletTransaction, tx_id)
    assert tx.invoice_email_sent_at is None, "an unsent invoice was stamped as sent"
    assert "smtp_not_configured" in (
        tx.invoice_email_error or ""
    ), f"the real reason was lost: {tx.invoice_email_error!r}"


def test_an_undelivered_failure_notice_leaves_a_record(db, customer, monkeypatch):
    """A customer who was never told their payment failed must be findable.

    This one used to fail into a log line and nothing else — the worst place
    for it, because the Owner cannot query a log and it rotates away.
    """
    import app.email.service as mail

    monkeypatch.setattr(
        mail,
        "send_email",
        lambda **_kw: {"sent": False, "status": "smtp_not_configured", "log_id": "x"},
    )
    tx = service.create_pending_topup(db, org_id=ORG, user_id=customer, gross_cents=2500)
    service.mark_topup_failed(db, transaction_id=tx.id, status="failed")

    assert invoices.send_topup_failed_notice(db, transaction_id=tx.id) is False

    db.refresh(tx)
    assert "smtp_not_configured" in (
        tx.invoice_email_error or ""
    ), "the customer was not told their payment failed, and nothing recorded it"
    assert tx.invoice_email_sent_at is None
    assert tx.invoice_number is None, "a failed payment still must not take a number"


def test_a_delivered_failure_notice_is_recorded_as_delivered(db, customer, sent):
    tx = service.create_pending_topup(db, org_id=ORG, user_id=customer, gross_cents=2500)
    service.mark_topup_failed(db, transaction_id=tx.id, status="failed")

    assert invoices.send_topup_failed_notice(db, transaction_id=tx.id) is True

    db.refresh(tx)
    assert tx.invoice_email_sent_at is not None
    assert tx.invoice_email_error is None
    assert tx.invoice_number is None
    assert len(sent) == 1


def test_blank_smtp_settings_are_treated_as_unset():
    """A declared-but-empty variable must not be mistaken for a configured one.

    These are named in the compose ``environment:`` block — they have to be, or
    they never reach the container — and an unset one arrives as ``""``. Read
    with a two-argument ``getenv`` default, ``SMTP_USERNAME`` would then be the
    empty string rather than falling back, and ``int(SMTP_PORT)`` would raise
    on ``int("")`` at import time and take the gateway down on boot.
    """
    from app.security import communication_provider_mutations as mutations

    blank = {
        "EMAIL_FROM": "",
        "SMTP_HOST": "",
        "SMTP_PORT": "",
        "SMTP_USERNAME": "",
        "SMTP_PASSWORD": "",
        "SMTP_TLS": "",
    }
    with pytest.MonkeyPatch.context() as mp:
        for name, value in blank.items():
            mp.setenv(name, value)
        config = mutations._smtp_config("legacy")
        assert config["port"] == 587, "an empty port must fall back, never crash"
        assert config["username"] == "direct@youtab.nl"
        assert config["use_tls"] is True, "TLS must not silently turn itself off"
        assert not config["host"] and not config["password"]


def test_a_customer_with_no_email_still_gets_a_numbered_invoice(db, sent):
    """It exists and is owed to them; it just cannot be delivered by machine."""
    user = User(
        id=str(uuid.uuid4()),
        org_id=ORG,
        username="nomail",
        email=None,
        hashed_password="x",
        role="viewer",
    )
    db.add(user)
    db.commit()

    number = invoices.send_topup_invoice(
        db, transaction_id=_paid_topup(db, str(user.id), payment="tr_nomail")
    )

    assert number == 3336
    assert sent == []
    tx = (
        db.query(AgentCallWalletTransaction)
        .filter(AgentCallWalletTransaction.invoice_number == 3336)
        .one()
    )
    assert "no email address" in (tx.invoice_email_error or "")
