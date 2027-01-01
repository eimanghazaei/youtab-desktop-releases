"""Two payments landing in the same instant must not cost anyone money.

The wallet suite next door runs on SQLite with a single session, which is the
right shape for the rules it checks and the wrong shape for these two. SQLite
has no row-level locking — SQLAlchemy's dialect silently ignores
``FOR UPDATE`` — and one session cannot race itself, so on SQLite both
questions below pass without being asked.

Both defects here were real, measured on PostgreSQL 16 before the fix:

  * two customers paying together -> one got invoice 0003336, the other got
    **no invoice at all**, permanently, because the webhook answers 200 and
    Mollie therefore never redelivers it;
  * one payment delivered twice at once -> a EUR 10.00 top-up left the wallet
    holding twice the Owner-configured post-VAT, post-commission credit.

Instrumentation note. Each test parks one worker at a chosen point and starts
the other while it is there. That does not invent a race — Mollie redelivers
webhooks by design, and customers do pay simultaneously — it removes the luck,
so a regression fails the build instead of failing a customer.
"""

from __future__ import annotations

import threading
import time
import uuid

import pytest
from app.agent_call_wallet import invoices, service, tariff
from app.db.agent_call_wallet_models import (
    AgentCallDebtNotice,
    AgentCallPricing,
    AgentCallWallet,
    AgentCallWalletTransaction,
)
from app.db.database import SessionLocal, engine
from app.db.user_models import User

_IS_POSTGRES: bool = engine.dialect.name == "postgresql"
_SKIP_REASON: str = (
    "these prove row-lock and unique-constraint behaviour under real "
    "concurrency; SQLite has neither row-level locking nor a second "
    "connection to race against, so it would pass without testing anything. "
    "CI runs against PostgreSQL, where these MUST pass."
)

pytestmark = pytest.mark.skipif(not _IS_POSTGRES, reason=_SKIP_REASON)

ORG = "_public"
GROSS = 1000  # EUR 10.00
TEST_TARIFF = tariff.Tariff(
    price_cents_per_minute=100,
    commission_percent=30,
    min_topup_cents=1000,
    max_topup_cents=50_000,
    min_call_balance_cents=100,
    vat_percent=21,
)
CREDIT = TEST_TARIFF.credit_for(GROSS)


@pytest.fixture(scope="module", autouse=True)
def _tables():
    for model in (
        AgentCallPricing,
        AgentCallWallet,
        AgentCallWalletTransaction,
        AgentCallDebtNotice,
        User,
    ):
        model.__table__.create(bind=engine, checkfirst=True)
    db = SessionLocal()
    try:
        tariff.set_tariff(
            db,
            price_cents_per_minute=TEST_TARIFF.price_cents_per_minute,
            commission_percent=TEST_TARIFF.commission_percent,
            min_topup_cents=TEST_TARIFF.min_topup_cents,
            max_topup_cents=TEST_TARIFF.max_topup_cents,
            created_by="race-test",
            min_call_balance_cents=TEST_TARIFF.min_call_balance_cents,
            vat_percent=TEST_TARIFF.vat_percent,
        )
    finally:
        db.close()
    yield


@pytest.fixture(autouse=True)
def _no_outbound_mail(monkeypatch):
    """These tests are about numbering and money, never about delivery."""
    import app.email.service as mail

    monkeypatch.setattr(mail, "send_email", lambda **_kw: {"sent": True})


def _customer(db) -> str:
    """A fresh customer per run: these tests commit, so nothing may be reused."""
    user = User(
        id=str(uuid.uuid4()),
        org_id=ORG,
        username=f"race-{uuid.uuid4().hex[:10]}",
        email=f"race-{uuid.uuid4().hex[:10]}@example.com",
        hashed_password="x",
        role="viewer",
    )
    db.add(user)
    db.commit()
    return str(user.id)


def _paid_topup(db, user_id: str) -> str:
    tx = service.create_pending_topup(db, org_id=ORG, user_id=user_id, gross_cents=GROSS)
    service.credit_topup(
        db,
        provider_payment_id=f"tr_{uuid.uuid4().hex[:16]}",
        paid_cents=GROSS,
        paid_currency="EUR",
        transaction_id=tx.id,
    )
    return str(tx.id)


def test_two_customers_paying_together_are_both_invoiced(monkeypatch):
    """Neither may be dropped, and they may not share a number.

    Absolute numbers are not asserted: the series is global and these tests
    commit, so run two and the second starts higher. Consecutive-and-distinct
    is the property that actually matters.
    """
    setup = SessionLocal()
    try:
        rows = [_paid_topup(setup, _customer(setup)) for _ in range(2)]
    finally:
        setup.close()

    barrier = threading.Barrier(2, timeout=30)
    real_next = invoices.next_invoice_number
    once = threading.local()

    def colliding_next(db):
        number = real_next(db)  # the real allocator, unmodified
        # Only each worker's FIRST read is synchronised. A retry has to be free
        # to run alone, or this would deadlock the very fix it exercises.
        if not getattr(once, "done", False):
            once.done = True
            barrier.wait()  # both workers now hold the same number
        return number

    monkeypatch.setattr(invoices, "next_invoice_number", colliding_next)

    issued: dict[int, object] = {}

    def issue(slot: int) -> None:
        db = SessionLocal()
        try:
            issued[slot] = invoices.send_topup_invoice(db, transaction_id=rows[slot])
        finally:
            db.close()

    workers = [threading.Thread(target=issue, args=(i,)) for i in (0, 1)]
    for w in workers:
        w.start()
    for w in workers:
        w.join(timeout=60)

    assert set(issued) == {0, 1}, "a worker never finished"
    assert None not in issued.values(), (
        f"a customer who paid received no invoice: {issued}. Their number was "
        "rolled back and nothing retries, so it is never issued at all."
    )
    first, second = sorted(int(n) for n in issued.values())
    assert first != second, "two customers were given the same invoice number"
    assert second == first + 1, f"the series skipped: {first} then {second}"

    check = SessionLocal()
    try:
        stored = sorted(
            int(r[0])
            for r in check.query(AgentCallWalletTransaction.invoice_number)
            .filter(AgentCallWalletTransaction.id.in_(rows))
            .all()
        )
    finally:
        check.close()
    assert stored == [first, second], "what was returned is not what was stored"


def test_one_payment_delivered_twice_is_credited_once(monkeypatch):
    """Mollie redelivers by design; the wallet must not pay for that."""
    setup = SessionLocal()
    try:
        user_id = _customer(setup)
        tx = service.create_pending_topup(setup, org_id=ORG, user_id=user_id, gross_cents=GROSS)
        tx_id = str(tx.id)
    finally:
        setup.close()

    payment_id = f"tr_{uuid.uuid4().hex[:16]}"

    # No barrier: a correct lock makes it impossible for both workers to stand
    # in the same place, so a barrier would time out on fixed and deadlocked
    # code alike and distinguish nothing. Parking the first delivery just past
    # its read of the ledger row separates the two cleanly — an unlocked read
    # lets the second worker also see 'pending' and credit; a locked one makes
    # it wait and then read 'paid'.
    real_wallet = service.get_or_create_wallet
    parked = threading.Event()

    def slow_wallet(db, org_id, user_id_, **kw):
        if threading.current_thread().name == "first-delivery":
            parked.set()
            time.sleep(1.5)
        return real_wallet(db, org_id, user_id_, **kw)

    monkeypatch.setattr(service, "get_or_create_wallet", slow_wallet)

    def deliver(name: str) -> None:
        db = SessionLocal()
        try:
            service.credit_topup(
                db,
                provider_payment_id=payment_id,
                paid_cents=GROSS,
                paid_currency="EUR",
                transaction_id=tx_id,
            )
        finally:
            db.close()

    first = threading.Thread(target=deliver, args=("first",), name="first-delivery")
    second = threading.Thread(target=deliver, args=("second",), name="second-delivery")
    first.start()
    assert parked.wait(timeout=30), "the first delivery never reached the wallet"
    second.start()
    first.join(timeout=60)
    second.join(timeout=60)

    check = SessionLocal()
    try:
        wallet = (
            check.query(AgentCallWallet)
            .filter(AgentCallWallet.org_id == ORG, AgentCallWallet.user_id == user_id)
            .one()
        )
        balance = int(wallet.balance_cents)
        lifetime = int(wallet.lifetime_topup_cents)
    finally:
        check.close()

    assert balance == CREDIT, (
        f"one EUR {GROSS / 100:.2f} payment credited {balance} cents of call time "
        f"instead of {CREDIT}; a redelivered webhook was counted twice."
    )
    assert lifetime == GROSS, f"lifetime top-up counted the payment twice: {lifetime}"
