"""The customer statement reads only the authenticated account's earned ledger."""

import uuid
from datetime import UTC, datetime

import pytest
import sqlalchemy as sa
from app.auth.dependencies import get_current_user
from app.db.usage_ledger_models import UsageCreditFunding
from app.usage import routes
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from .harness import POSTGRES_ONLY, authority_of, new_account
from .test_simorgh_retail_code_settlement import _hold

pytestmark = POSTGRES_ONLY


def _identity(account, role="tenant_admin"):
    return {"tenant_id": account, "user_id": "user-1", "role": role, "session_id": "active"}


def test_http_statement_requires_account_and_uses_server_principal(monkeypatch):
    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(app) as client:
        assert client.get("/v1/usage/simorgh/me").status_code == 401
    principal = _identity("customer")
    app.dependency_overrides[get_current_user] = lambda: principal
    monkeypatch.setattr(routes, "_retail_statement", lambda user: {"account_from_auth": user["tenant_id"]})
    with TestClient(app) as client:
        response = client.get("/v1/usage/simorgh/me?billing_account_id=foreign")
    assert response.status_code == 200
    assert response.json() == {"account_from_auth": "customer"}


@pytest.fixture
def statement_sessions(monkeypatch, sessions):
    monkeypatch.setattr(routes, "SessionLocal", sessions)
    monkeypatch.setattr(routes, "require_active_account_session", lambda db, *, user: "active")
    monkeypatch.setattr(routes, "resolve_authority", lambda db, **kwargs: authority_of(db))


async def test_statement_counts_only_durable_code_charge(db, sessions, statement_sessions):
    account, request, result, hold = await _hold(db, sessions)
    reserved = routes._retail_statement(_identity(account))
    assert reserved["credit"] == {
        "funded_units": "60000", "held_units": "60000",
        "settled_units": "0", "available_units": "0",
    }
    assert reserved["settlements"] == []

    from app.usage.reservation import settle_verified_code
    settle_verified_code(
        db, reservation_id=hold.reservation_id, billing_account_id=account,
        request=request, result=result,
    )
    db.commit()
    statement = routes._retail_statement(_identity(account))
    assert statement["credit"] == {
        "funded_units": "60000", "held_units": "0",
        "settled_units": "60000", "available_units": "0",
    }
    assert len(statement["settlements"]) == 1
    assert statement["settlements"][0]["kind"] == "verified_code_task"
    assert statement["settlements"][0]["charge_units"] == "60000"
    assert statement["rates"]["verified_code_task_units"] == "60000"
    assert "engine_id" not in statement["settlements"][0]
    assert statement["verified_task_count"] == "1"
    assert statement["daily"][-1]["charge_units"] == "60000"
    db.add(UsageCreditFunding(
        id=f"ucf_{uuid.uuid4().hex}", billing_account_id=account, product_id="youtab",
        currency="EUR", units_per_major=1_000_000,
        amount_units=9_007_199_254_740_993, source_kind="owner_grant",
        source_ref=f"owner:{uuid.uuid4().hex}", authorized_by="owner",
        created_at=datetime.now(UTC),
    ))
    db.commit()
    assert routes._retail_statement(_identity(account))["credit"]["available_units"] == "9007199254740993"


async def test_statement_denies_enterprise_viewer_and_foreign_account(db, sessions, statement_sessions):
    account, _, _, _ = await _hold(db, sessions)
    with pytest.raises(HTTPException) as denied:
        routes._retail_statement(_identity(account, "viewer"))
    assert denied.value.status_code == 403
    foreign = routes._retail_statement(_identity(new_account()))
    assert foreign["credit"] == {
        "funded_units": "0", "held_units": "0", "settled_units": "0", "available_units": "0",
    }
    assert foreign["settlements"] == []


async def test_statement_refuses_unknown_charge_or_revoked_session(db, sessions, statement_sessions, monkeypatch):
    account, request, result, hold = await _hold(db, sessions)
    from app.usage.reservation import settle_verified_code
    settle_verified_code(
        db, reservation_id=hold.reservation_id, billing_account_id=account,
        request=request, result=result,
    )
    db.commit()
    db.execute(sa.text("SET session_replication_role = replica"))
    db.execute(sa.text(
        "UPDATE usage_ledger_events SET reason_code = NULL "
        "WHERE reservation_id = :id AND event_type = 'settled'"
    ), {"id": hold.reservation_id})
    db.execute(sa.text("SET session_replication_role = origin"))
    db.commit()
    with pytest.raises(HTTPException) as unknown:
        routes._retail_statement(_identity(account))
    assert unknown.value.status_code == 503
    monkeypatch.setattr(routes, "require_active_account_session",
                        lambda db, *, user: (_ for _ in ()).throw(HTTPException(status_code=401)))
    with pytest.raises(HTTPException) as revoked:
        routes._retail_statement(_identity(account))
    assert revoked.value.status_code == 401


async def test_statement_refuses_unconverted_currency_funding(db, sessions, statement_sessions):
    account, _, _, _ = await _hold(db, sessions)
    db.add(UsageCreditFunding(
        id=f"ucf_{uuid.uuid4().hex}", billing_account_id=account, product_id="youtab",
        currency="USD", units_per_major=1_000_000, amount_units=1,
        source_kind="owner_grant", source_ref=f"owner:{uuid.uuid4().hex}",
        authorized_by="owner", created_at=datetime.now(UTC),
    ))
    db.commit()
    with pytest.raises(HTTPException) as mismatch:
        routes._retail_statement(_identity(account))
    assert mismatch.value.status_code == 503
