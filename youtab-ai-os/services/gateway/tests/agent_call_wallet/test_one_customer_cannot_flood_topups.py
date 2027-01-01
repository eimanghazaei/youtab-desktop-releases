"""One account must not be able to mint unlimited Mollie payments.

No money is at risk here — nothing credits without a confirmed payment, and
that is proved next door. What is at risk is everyone else. Every start mints
a Mollie payment against the account's API quota and a row in the ledger, and
the global `RateLimitMiddleware` cannot help: it keys on
`request.client.host`, which behind the production proxy is the proxy, so its
own comment records that every caller shares one bucket. An abusive account is
not isolated by that bucket — it drains it, and the customers it starves are
the paying ones.

This route is authenticated, so there is a real identity to count against.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime

import pytest
from app.agent_call_wallet import mollie_client, routes, service, tariff
from app.auth.dependencies import get_current_user
from app.db.agent_call_wallet_models import (
    AgentCallDebtNotice,
    AgentCallPricing,
    AgentCallWallet,
    AgentCallWalletTransaction,
)
from app.db.kill_switch_models import KILL_SWITCH_ROW_ID, PlatformKillSwitch
from app.security import kill_switch_middleware, payment_effect_gate
from app.security.effect_kill_switch import EffectKillSwitchRefused
from app.security.kill_switch_middleware import KillSwitchMiddleware
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

ORG = "_public"
ALICE = "user-alice"
BOB = "user-bob"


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
        PlatformKillSwitch,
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
    seed.add(PlatformKillSwitch(id=KILL_SWITCH_ROW_ID, armed=False, version=1))
    seed.commit()
    seed.close()
    return maker


@pytest.fixture()
def mollie(monkeypatch):
    """Count what reaches the PSP. A refused start must never get this far."""
    created: list[int] = []

    async def _create_payment(*, amount_cents: int, **_kw):
        created.append(amount_cents)
        return mollie_client.MolliePayment(
            payment_id=f"tr_{len(created)}",
            status="open",
            amount_cents=amount_cents,
            currency="EUR",
            checkout_url="https://mollie.test/checkout",
            metadata={},
        )

    monkeypatch.setattr(mollie_client, "create_payment", _create_payment)
    monkeypatch.setattr(mollie_client, "is_configured", lambda: True)
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://api.youtab.io")
    monkeypatch.setenv("AGENT_CALL_TOPUP_REDIRECT_URL", "https://youtab.io/web-os/?app=call")
    return created


@pytest.fixture()
def as_customer(Session, monkeypatch):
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


def _set_switch(Session, *, armed: bool | None) -> None:
    db = Session()
    try:
        row = db.get(PlatformKillSwitch, KILL_SWITCH_ROW_ID)
        if armed is None:
            if row is not None:
                db.delete(row)
        else:
            assert row is not None
            row.armed = armed
            row.version += 1
            if armed:
                row.armed_at = datetime.now(UTC)
                row.armed_by = "owner-test"
        db.commit()
    finally:
        db.close()


def _topup(client) -> int:
    return client.post("/v1/agent-call/wallet/topup", json={"amount_cents": 1000}).status_code


def test_a_customer_is_cut_off_after_the_hourly_ceiling(as_customer, mollie):
    client = as_customer(ALICE)
    cap = service.MAX_TOPUP_STARTS_PER_HOUR

    allowed = [_topup(client) for _ in range(cap)]
    refused = _topup(client)

    assert allowed == [200] * cap, f"a legitimate customer was cut off early: {allowed}"
    assert refused == 429, f"the {cap + 1}th top-up was allowed through: {refused}"


def test_the_refusal_never_reaches_mollie(as_customer, mollie):
    """The whole point: a refused start must cost no PSP quota and no row."""
    client = as_customer(ALICE)
    for _ in range(service.MAX_TOPUP_STARTS_PER_HOUR + 3):
        _topup(client)

    assert len(mollie) == service.MAX_TOPUP_STARTS_PER_HOUR, (
        f"{len(mollie)} payments were created at Mollie for "
        f"{service.MAX_TOPUP_STARTS_PER_HOUR} allowed starts"
    )


def test_armed_db_blocks_topup_even_when_http_cache_says_disarmed(Session, monkeypatch, mollie):
    """The cached availability shield cannot authorize a payment effect."""

    _set_switch(Session, armed=True)
    monkeypatch.setattr(routes, "SessionLocal", Session)
    monkeypatch.setitem(kill_switch_middleware._cache, "armed", False)
    monkeypatch.setitem(kill_switch_middleware._cache, "checked_at", time.monotonic())

    app = FastAPI()
    app.include_router(routes.router)
    app.add_middleware(KillSwitchMiddleware)
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": ALICE,
        "tenant_id": ORG,
        "role": "viewer",
    }

    response = TestClient(app).post("/v1/agent-call/wallet/topup", json={"amount_cents": 1000})

    assert response.status_code == 503
    assert "effect-disabled" in str(response.json())
    assert mollie == []


@pytest.mark.parametrize("switch_state", [True, None], ids=["armed", "missing"])
def test_authority_preflight_creates_no_topup_and_makes_zero_provider_calls(
    as_customer, mollie, Session, switch_state
):
    _set_switch(Session, armed=switch_state)

    response = as_customer(ALICE).post("/v1/agent-call/wallet/topup", json={"amount_cents": 1000})

    assert response.status_code == 503
    assert mollie == []
    db = Session()
    try:
        rows = db.query(AgentCallWalletTransaction).all()
        assert rows == []
        assert service.recent_topup_starts(db, org_id=ORG, user_id=ALICE) == 0
    finally:
        db.close()


def test_authority_query_error_creates_no_topup_and_makes_zero_provider_calls(
    as_customer, mollie, Session, monkeypatch
):
    def fail_query(_db, **_kwargs):
        raise RuntimeError("authority database unavailable")

    monkeypatch.setattr(payment_effect_gate, "require_effect_execution_enabled", fail_query)

    response = as_customer(ALICE).post("/v1/agent-call/wallet/topup", json={"amount_cents": 1000})

    assert response.status_code == 503
    assert mollie == []
    db = Session()
    try:
        assert db.query(AgentCallWalletTransaction).all() == []
        assert service.recent_topup_starts(db, org_id=ORG, user_id=ALICE) == 0
    finally:
        db.close()


def test_final_gate_race_leaves_one_bounded_known_not_applied_row(
    as_customer, mollie, Session, monkeypatch
):
    checks = 0

    class SequencedPermit:
        def __init__(self, _db):
            pass

        def __enter__(self):
            nonlocal checks
            checks += 1
            if checks == 2:
                raise EffectKillSwitchRefused("kill_switch_active")

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(routes, "payment_effect_permit", SequencedPermit)
    response = as_customer(ALICE).post("/v1/agent-call/wallet/topup", json={"amount_cents": 1000})

    assert response.status_code == 503
    assert mollie == []
    db = Session()
    try:
        row = db.query(AgentCallWalletTransaction).one()
        assert row.status == "failed"
        assert row.provider_payment_id is None
        assert service.recent_topup_starts(db, org_id=ORG, user_id=ALICE) == 1
    finally:
        db.close()


def test_provider_transport_failures_still_consume_the_hourly_quota(
    as_customer, mollie, Session, monkeypatch
):
    async def fail_provider(**_kwargs):
        raise mollie_client.MollieError("transport error")

    monkeypatch.setattr(mollie_client, "create_payment", fail_provider)
    client = as_customer(ALICE)
    statuses = [_topup(client) for _ in range(service.MAX_TOPUP_STARTS_PER_HOUR + 1)]

    assert statuses == [502] * service.MAX_TOPUP_STARTS_PER_HOUR + [429]
    db = Session()
    try:
        assert service.recent_topup_starts(db, org_id=ORG, user_id=ALICE) == (
            service.MAX_TOPUP_STARTS_PER_HOUR
        )
    finally:
        db.close()


def test_a_refused_start_leaves_no_ledger_row(as_customer, mollie, Session):
    client = as_customer(ALICE)
    for _ in range(service.MAX_TOPUP_STARTS_PER_HOUR + 3):
        _topup(client)

    db = Session()
    try:
        rows = db.query(AgentCallWalletTransaction).filter_by(kind="topup").count()
    finally:
        db.close()
    assert (
        rows == service.MAX_TOPUP_STARTS_PER_HOUR
    ), f"{rows} ledger rows for {service.MAX_TOPUP_STARTS_PER_HOUR} allowed starts"


def test_one_customer_hitting_the_ceiling_does_not_block_another(as_customer, mollie):
    """The failure the shared bucket has and this does not.

    If the count were global rather than per customer, the abusive account
    would lock out every paying one — which is worse than the abuse.
    """
    alice = as_customer(ALICE)
    for _ in range(service.MAX_TOPUP_STARTS_PER_HOUR + 2):
        _topup(alice)
    assert _topup(alice) == 429, "the setup did not actually exhaust alice's allowance"

    assert _topup(as_customer(BOB)) == 200, "one customer's abuse locked another one out"


def test_the_refusal_tells_the_customer_when_to_come_back(as_customer, mollie):
    """429 without Retry-After is a dead end the customer cannot act on."""
    client = as_customer(ALICE)
    for _ in range(service.MAX_TOPUP_STARTS_PER_HOUR):
        _topup(client)

    response = client.post("/v1/agent-call/wallet/topup", json={"amount_cents": 1000})

    assert response.status_code == 429
    assert response.headers.get("Retry-After") == str(
        int(service.TOPUP_START_WINDOW.total_seconds())
    )
    assert "type_slug" in str(response.json()), "no machine-readable reason on the refusal"


def test_the_ceiling_counts_a_window_and_not_all_of_history(Session):
    """A customer who topped up every month for a year is not an attacker."""
    db = Session()
    try:
        from datetime import datetime, timedelta

        for index in range(20):
            tx = service.create_pending_topup(db, org_id=ORG, user_id=ALICE, gross_cents=1000)
            tx.created_at = datetime.now(UTC) - timedelta(days=index + 1)
        db.commit()

        assert (
            service.recent_topup_starts(db, org_id=ORG, user_id=ALICE) == 0
        ), "top-ups from previous days counted against this hour's allowance"
    finally:
        db.close()
