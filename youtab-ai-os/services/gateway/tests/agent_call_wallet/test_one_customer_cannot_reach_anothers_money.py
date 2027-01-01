"""Access control on the money routes, over HTTP, between two real customers.

Why this is not covered by the isolation tests next door
-------------------------------------------------------
`test_wallets_are_isolated_per_tenant` proves two *tenants* cannot see each
other. That is not the shape production has. Every public customer signs up
into the single `_public` tenant — as of today `eiman.ghazaei@gmail.com` and
`frankverhag@gmail.com` share it — so tenant isolation separates nobody, and
the only thing standing between one customer's balance and another's is the
`user_id` filter. This exercises that filter through the router, with the
dependency doing the work it does in production.

The service layer already refuses to build an unowned wallet. These are the
HTTP-layer counterpart: a route that forgot to pass `user_id` would leave every
service-level test green while showing customer A customer B's money.
"""

from __future__ import annotations

import pytest
from app.agent_call_wallet import routes, service, tariff
from app.auth.dependencies import get_current_user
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

ORG = "_public"
ALICE = "user-alice"
BOB = "user-bob"
CONTROL = "user-control"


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
def fund(Session):
    """Give a customer real credit the way a real payment would."""

    def _fund(user_id: str, gross_cents: int, payment: str) -> None:
        db = Session()
        try:
            tx = service.create_pending_topup(
                db, org_id=ORG, user_id=user_id, gross_cents=gross_cents
            )
            service.credit_topup(
                db,
                provider_payment_id=payment,
                paid_cents=gross_cents,
                paid_currency="EUR",
                transaction_id=tx.id,
            )
        finally:
            db.close()

    return _fund


@pytest.fixture()
def as_customer(Session, monkeypatch):
    """A client authenticated as one specific customer inside `_public`."""
    monkeypatch.setattr(routes, "SessionLocal", Session)

    def _client(user_id: str) -> TestClient:
        app = FastAPI()
        app.include_router(routes.router)
        app.dependency_overrides[get_current_user] = lambda: {
            "user_id": user_id,
            "tenant_id": ORG,
            "role": "viewer",
        }
        return TestClient(app)

    return _client


# ---------------------------------------------------------------------------
# One tenant, two customers.
# ---------------------------------------------------------------------------


def test_a_customer_sees_only_their_own_balance(as_customer, fund):
    """EUR 25.00 and EUR 10.00 in one tenant must never read as EUR 35.00.

    Measured against a control rather than against a minute count worked out
    by hand: the tariff is Owner-editable, so a hand-derived number would go
    stale the day the price changes and start failing for the wrong reason.
    The control is the same customer funded with the pooled amount.
    """
    fund(ALICE, 2500, "tr_alice")
    fund(BOB, 1000, "tr_bob")
    fund(CONTROL, 3500, "tr_control")  # what pooling the two would look like

    alice = as_customer(ALICE).get("/v1/agent-call/wallet").json()["minutes_available"]
    bob = as_customer(BOB).get("/v1/agent-call/wallet").json()["minutes_available"]
    pooled = as_customer(CONTROL).get("/v1/agent-call/wallet").json()["minutes_available"]

    assert alice != bob, "both customers were shown the same wallet"
    assert alice > bob, "the larger top-up did not buy more minutes"
    assert alice < pooled and bob < pooled, (
        f"a customer was shown the tenant's pooled balance: "
        f"alice={alice} bob={bob} pooled={pooled}"
    )


def test_a_customer_never_sees_another_customers_payment(as_customer, fund):
    """The history is the payment record; it is per person, not per tenant."""
    fund(ALICE, 2500, "tr_alice")
    fund(BOB, 1000, "tr_bob")

    for user_id, mine, theirs in ((ALICE, "tr_alice", "tr_bob"), (BOB, "tr_bob", "tr_alice")):
        items = as_customer(user_id).get("/v1/agent-call/wallet/history").json()["items"]
        assert len(items) == 1, f"{user_id} was shown {len(items)} payments, not just their own"
        blob = str(items)
        assert theirs not in blob, f"{user_id} could see payment {theirs}"
        del mine  # named for the reader; the count above is the assertion


def test_a_customer_with_no_wallet_sees_nothing_of_anyone_elses(as_customer, fund):
    """A brand-new signup lands in the same tenant as everyone's money."""
    fund(ALICE, 2500, "tr_alice")

    fresh = as_customer("user-newcomer")
    assert fresh.get("/v1/agent-call/wallet").json()["minutes_available"] == 0
    assert fresh.get("/v1/agent-call/wallet/history").json()["items"] == []


def test_the_customer_view_never_carries_cents(as_customer, fund):
    """Minutes are the customer's unit; the margin is not theirs to see."""
    fund(ALICE, 2500, "tr_alice")

    wallet = as_customer(ALICE).get("/v1/agent-call/wallet").json()
    history = as_customer(ALICE).get("/v1/agent-call/wallet/history").json()

    for blob in (str(wallet), str(history)):
        for leaked in ("balance_cents", "commission_cents", "gross_cents", "lifetime"):
            assert leaked not in blob, f"the customer view exposed {leaked}"


# ---------------------------------------------------------------------------
# The owner's routes are the owner's.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/v1/superadmin/agent-call/pricing"),
        ("put", "/v1/superadmin/agent-call/pricing"),
        ("get", f"/v1/superadmin/agent-call/wallets/{ORG}/{ALICE}"),
        ("get", "/v1/superadmin/agent-call/debt-notices"),
        ("put", f"/v1/superadmin/agent-call/wallets/{ORG}/{ALICE}/billing-exempt"),
    ],
)
def test_owner_routes_refuse_a_request_with_no_credentials(Session, monkeypatch, method, path):
    """Pricing, other people's wallets, and the exemption switch.

    `billing-exempt` is the one that matters most: it is the flag that makes
    calls free, so reaching it without credentials would be free service for
    anyone who guessed the URL.
    """
    monkeypatch.setattr(routes, "SessionLocal", Session)
    app = FastAPI()
    app.include_router(routes.owner_router)
    client = TestClient(app)

    kwargs = {"json": {}} if method in {"put", "post"} else {}
    response = getattr(client, method)(path, **kwargs)

    assert (
        response.status_code != 200
    ), f"{method.upper()} {path} answered 200 with no credentials: {response.text[:200]}"
    assert response.status_code in {
        401,
        403,
        422,
    }, f"{method.upper()} {path} failed in an unexpected way: {response.status_code}"


def test_owner_cannot_change_agent_call_price_without_fresh_pricing_step_up(Session, monkeypatch):
    """An access token with the Owner role is necessary but not sufficient."""
    monkeypatch.setattr(routes, "SessionLocal", Session)
    app = FastAPI()
    app.include_router(routes.owner_router)
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "owner-1",
        "tenant_id": "_platform",
        "role": "super_admin",
    }
    client = TestClient(app)

    before_db = Session()
    before = tariff.active_tariff(before_db).price_cents_per_minute
    before_db.close()

    response = client.put(
        "/v1/superadmin/agent-call/pricing",
        json={
            "price_cents_per_minute": before + 1,
            "commission_percent": 30,
            "min_topup_cents": 1000,
            "max_topup_cents": 50_000,
            "min_call_balance_cents": 100,
            "vat_percent": 21,
        },
    )

    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "step_up_required"
    after_db = Session()
    assert tariff.active_tariff(after_db).price_cents_per_minute == before
    assert after_db.query(AgentCallPricing).count() == 1
    after_db.close()


def test_a_customer_cannot_name_the_wallet_their_top_up_credits():
    """Structural, because the alternative is discovering it in the ledger.

    The route reads the owner from the verified token and there is nowhere in
    the request body to say otherwise. A field added here later — `user_id`,
    `org_id`, `wallet_id` — would let a customer buy credit into someone
    else's wallet, or worse, let them name a wallet that is not theirs and
    then spend it.
    """
    fields = set(routes.TopupRequest.model_fields)
    assert fields == {
        "amount_cents"
    }, f"the top-up request grew fields beyond the amount: {fields - {'amount_cents'}}"
