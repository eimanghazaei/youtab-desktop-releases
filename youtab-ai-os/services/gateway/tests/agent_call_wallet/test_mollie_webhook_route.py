"""The Mollie webhook endpoint, over real HTTP, against real tables.

``/v1/agent-call/wallet/webhook/mollie`` is the only unauthenticated
route in the wallet, and it is the route that creates money. Mollie
carries no shared secret and no signature: it POSTs ``id=tr_xxxxx`` to a
URL that is public by necessity. So the entire defence is one rule —

    **the body is a hint; the Mollie API is the truth.**

The service layer already has its own suite. What is proven *here* is
the wiring: that the handler really re-fetches over an authenticated
connection, really ignores the body's claims, and really cannot be made
to credit a wallet by anyone who can send a POST.

Requests to Mollie are intercepted at the transport, so the assertions
cover the actual outbound call. Nothing reaches the network.
"""

from __future__ import annotations

import httpx
import pytest
from app.agent_call_wallet import routes, service, tariff
from app.db.agent_call_wallet_models import (
    AgentCallDebtNotice,
    AgentCallPricing,
    AgentCallWallet,
    AgentCallWalletTransaction,
)
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

KEY = "test_ThisIsNotARealKeyItIs35CharsLong"
WEBHOOK = "/v1/agent-call/wallet/webhook/mollie"

_REAL_ASYNC_CLIENT = httpx.AsyncClient


@pytest.fixture()
def Session():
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
    maker = sessionmaker(bind=engine)
    seed = maker()
    # Seed through the owner's own entry point, not by hand-building a row:
    # a literal here would drift from the table and pass while production
    # broke. The tariff is the one the owner set — €1.00/min, 30%, €10 min.
    tariff.set_tariff(
        seed,
        price_cents_per_minute=100,
        commission_percent=30,
        min_topup_cents=1000,
        max_topup_cents=50_000,
        created_by="test",
        min_call_balance_cents=100,
        vat_percent=21,
    )
    seed.close()
    return maker


@pytest.fixture()
def client(Session, monkeypatch):
    monkeypatch.setenv("MOLLIE_API_KEY", KEY)
    monkeypatch.setattr(routes, "SessionLocal", Session)
    app = FastAPI()
    app.include_router(routes.router)
    return TestClient(app)


@pytest.fixture()
def mollie(monkeypatch):
    """Control what the Mollie API says, and record what we asked it."""
    state = {"payload": None, "status": 200, "requests": []}

    def handler(request: httpx.Request) -> httpx.Response:
        state["requests"].append(request)
        if state["status"] >= 400:
            return httpx.Response(state["status"], json={"title": "error"})
        return httpx.Response(200, json=state["payload"])

    def factory(**kwargs):
        kwargs.pop("transport", None)
        return _REAL_ASYNC_CLIENT(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", factory)
    return state


def paid(payment_id="tr_WDqYK6vllg", *, transaction_id, value="10.00", status="paid"):
    return {
        "id": payment_id,
        "status": status,
        "amount": {"currency": "EUR", "value": value},
        "metadata": {"transaction_id": transaction_id, "org_id": "org-1"},
        "_links": {},
    }


def _pending(Session, gross_cents=1000):
    db = Session()
    try:
        tx = service.create_pending_topup(db, org_id="org-1", user_id="u1", gross_cents=gross_cents)
        return tx.id
    finally:
        db.close()


def minutes(Session, org="org-1"):
    db = Session()
    try:
        return service.wallet_view(db, org, "u1")["minutes_available"]
    finally:
        db.close()


# ---------------------------------------------------------------------------
# The rule: the body is a hint, the API is the truth.
# ---------------------------------------------------------------------------


def test_a_paid_payment_credits_the_wallet_in_minutes(client, mollie, Session):
    tx_id = _pending(Session)
    mollie["payload"] = paid(transaction_id=tx_id)

    response = client.post(WEBHOOK, data={"id": "tr_WDqYK6vllg"})

    assert response.status_code == 200
    # €10 → 30% commission → €7 credit → 5 minutes at €1.21/min.
    assert minutes(Session) == 5
    # And it really asked Mollie rather than believing the POST.
    assert len(mollie["requests"]) == 1
    assert str(mollie["requests"][0].url).endswith("/v2/payments/tr_WDqYK6vllg")
    assert mollie["requests"][0].headers["Authorization"] == f"Bearer {KEY}"


def test_the_webhook_body_alone_cannot_create_money(client, mollie, Session):
    """The attack the re-fetch exists to stop.

    Anyone can POST to this URL. Here the poster names a real pending
    transaction, but Mollie says the payment is still open — so not a
    cent may move.
    """
    tx_id = _pending(Session)
    mollie["payload"] = paid(transaction_id=tx_id, status="open")

    assert client.post(WEBHOOK, data={"id": "tr_WDqYK6vllg"}).status_code == 200
    assert minutes(Session) == 0, "an unpaid payment credited a wallet"


def test_a_paid_payment_that_collected_less_credits_nothing(client, mollie, Session):
    """The live-mode case the test key hides.

    Mollie's bank transfer settles at whatever the customer actually
    transferred — they type the amount themselves — so "asked for EUR 500"
    and "received EUR 1" are both ``paid``. The handler used to credit the
    amount *we* recorded, which turned the second into the first.

    Proven through the route rather than only in the service layer: the
    amount Mollie reports has to survive the re-fetch and reach the money,
    and a handler that reads it and drops it looks identical from inside.
    """
    tx_id = _pending(Session, gross_cents=50_000)
    mollie["payload"] = paid(transaction_id=tx_id, value="1.00")

    assert client.post(WEBHOOK, data={"id": "tr_WDqYK6vllg"}).status_code == 200
    assert minutes(Session) == 0, "EUR 1 bought the minutes of a EUR 500 top-up"


def test_a_paid_payment_in_another_currency_credits_nothing(client, mollie, Session):
    tx_id = _pending(Session)
    mollie["payload"] = {
        "id": "tr_WDqYK6vllg",
        "status": "paid",
        "amount": {"currency": "USD", "value": "10.00"},
        "metadata": {"transaction_id": tx_id, "org_id": "org-1"},
        "_links": {},
    }

    assert client.post(WEBHOOK, data={"id": "tr_WDqYK6vllg"}).status_code == 200
    assert minutes(Session) == 0, "a dollar payment was credited as euros"


@pytest.mark.parametrize("status", ["open", "pending", "authorized"])
def test_no_in_flight_status_credits(client, mollie, Session, status):
    tx_id = _pending(Session)
    mollie["payload"] = paid(transaction_id=tx_id, status=status)
    client.post(WEBHOOK, data={"id": "tr_WDqYK6vllg"})
    assert minutes(Session) == 0


@pytest.mark.parametrize("status", ["canceled", "expired", "failed"])
def test_terminal_failure_closes_the_topup_without_crediting(client, mollie, Session, status):
    tx_id = _pending(Session)
    mollie["payload"] = paid(transaction_id=tx_id, status=status)

    assert client.post(WEBHOOK, data={"id": "tr_WDqYK6vllg"}).status_code == 200
    assert minutes(Session) == 0

    db = Session()
    try:
        tx = db.get(AgentCallWalletTransaction, tx_id)
        assert tx.status == status, "the pending top-up was left dangling"
    finally:
        db.close()


def test_a_replayed_webhook_credits_only_once(client, mollie, Session):
    """Mollie re-delivers on purpose, and does so until it gets a 200."""
    tx_id = _pending(Session)
    mollie["payload"] = paid(transaction_id=tx_id)

    for _ in range(5):
        assert client.post(WEBHOOK, data={"id": "tr_WDqYK6vllg"}).status_code == 200

    assert minutes(Session) == 5, "a replayed webhook multiplied the credit"


def test_a_payment_for_an_unknown_transaction_credits_nothing(client, mollie, Session):
    """A real, genuinely paid Mollie payment that is not one of ours."""
    mollie["payload"] = paid(transaction_id="tx_does_not_exist")
    assert client.post(WEBHOOK, data={"id": "tr_WDqYK6vllg"}).status_code == 200
    assert minutes(Session) == 0


# ---------------------------------------------------------------------------
# Hostile input on a public endpoint.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "forged",
    [
        "tr_a/../../v2/customers",
        "tr_a/../../../v2/settlements",
        "tr_a%2f..%2f..%2fv2%2fcustomers",
        "tr_a?embed=x",
        "../../v2/customers",
        "ord_abc",
        "tr_",
        "",
    ],
)
def test_a_forged_id_never_becomes_an_outbound_request(client, mollie, Session, forged):
    """The id is interpolated into a URL path and comes from the public.

    Regression: a `startswith("tr_")` check let `tr_a/../../v2/customers`
    through, and httpx resolved the dot segments, sending our API key to
    a different Mollie endpoint.
    """
    response = client.post(WEBHOOK, data={"id": forged})
    assert response.status_code in (400, 503)
    assert mollie["requests"] == [], f"{forged!r} was sent to Mollie"
    assert minutes(Session) == 0


def test_a_body_with_no_id_is_rejected_without_calling_mollie(client, mollie):
    assert client.post(WEBHOOK, data={}).status_code == 400
    assert mollie["requests"] == []


def test_extra_body_fields_are_ignored(client, mollie, Session):
    """Only `id` is read; a poster cannot smuggle in an amount or a status."""
    tx_id = _pending(Session)
    mollie["payload"] = paid(transaction_id=tx_id)

    client.post(
        WEBHOOK,
        data={
            "id": "tr_WDqYK6vllg",
            "status": "paid",
            "amount": "999.00",
            "org_id": "org-2",
        },
    )
    assert minutes(Session) == 5, "a body field changed the credited amount"
    assert minutes(Session, "org-2") == 0, "the body redirected the credit"


# ---------------------------------------------------------------------------
# Failure modes Mollie will actually produce.
# ---------------------------------------------------------------------------


def test_an_api_failure_asks_mollie_to_retry(client, mollie, Session):
    """503, not 200 — a 200 tells Mollie the notification was handled and
    it stops retrying, losing a real payment forever."""
    _pending(Session)
    mollie["status"] = 500

    assert client.post(WEBHOOK, data={"id": "tr_WDqYK6vllg"}).status_code == 503
    assert minutes(Session) == 0


def test_a_missing_api_key_asks_mollie_to_retry(client, mollie, Session, monkeypatch):
    monkeypatch.delenv("MOLLIE_API_KEY")
    _pending(Session)
    assert client.post(WEBHOOK, data={"id": "tr_WDqYK6vllg"}).status_code == 503
    assert minutes(Session) == 0


def test_the_api_key_is_never_returned_to_the_caller(client, mollie, Session):
    """The poster is anonymous; nothing about our credentials may leak."""
    _pending(Session)
    mollie["status"] = 401
    response = client.post(WEBHOOK, data={"id": "tr_WDqYK6vllg"})
    assert KEY not in response.text
    assert response.text.strip() in ("", "null")


# ---------------------------------------------------------------------------
# Failures on OUR side. These are the ones that lose a real payment.
# ---------------------------------------------------------------------------


def test_a_body_we_cannot_parse_asks_mollie_to_retry_and_says_so(
    client, mollie, Session, monkeypatch, caplog
):
    """The parse can fail because of us, not because of the body.

    Starlette raises here when ``python-multipart`` is missing, which is
    a deployment fault affecting every payment, not one bad request. The
    handler used to answer 400 and log nothing: Mollie treats that as
    handled, stops retrying, and the customer has paid for credit that
    will never arrive — with no trace of why.
    """
    _pending(Session)

    async def boom(self):
        raise AssertionError("The `python-multipart` library must be installed")

    monkeypatch.setattr("starlette.requests.Request.form", boom)

    with caplog.at_level("ERROR"):
        response = client.post(WEBHOOK, data={"id": "tr_WDqYK6vllg"})

    assert response.status_code == 503, "a fault on our side told Mollie to give up"
    assert "could not be parsed" in caplog.text, "the failure was swallowed silently"
    assert mollie["requests"] == []


def test_a_body_with_no_id_is_still_a_400(client, mollie):
    """The one genuine caller error keeps its status — Mollie always sends
    an id, so a body without one will not parse better on the tenth try."""
    assert client.post(WEBHOOK, data={}).status_code == 400
    assert mollie["requests"] == []
