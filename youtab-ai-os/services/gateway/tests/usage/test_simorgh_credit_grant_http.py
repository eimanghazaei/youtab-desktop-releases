"""Customer funding is reachable only after Owner auth and fresh financial step-up."""

from types import SimpleNamespace

from app.auth.dependencies import get_current_user
from app.superadmin import usage_pricing_routes as routes
from fastapi import FastAPI
from fastapi.testclient import TestClient


def _client(role):
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "owner", "role": role, "tenant_id": "_platform",
    }
    return TestClient(app)


BODY = {"billing_account_id": "customer", "amount_major": "1.50",
        "grant_ref": "grant_1", "reason": "pilot credit"}
PATH = "/v1/superadmin/usage-pricing/credit-grants"


def test_owner_without_step_up_cannot_post():
    with _client("super_admin") as client:
        response = client.post(PATH, json=BODY)
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "step_up_required"


def test_non_owner_with_step_up_cannot_post(monkeypatch):
    monkeypatch.setattr("app.auth.step_up_dep.verify_step_up_token", lambda *_a, **_kw: None)
    with _client("viewer") as client:
        response = client.post(PATH, json=BODY, headers={"X-Step-Up-Token": "test"})
    assert response.status_code == 403


def test_owner_grant_route_commits_receipt_and_strict_audit(monkeypatch):
    observed = []

    class Session:
        def commit(self):
            observed.append("commit")

        def rollback(self):
            observed.append("rollback")

        def close(self):
            observed.append("close")

    monkeypatch.setattr("app.auth.step_up_dep.verify_step_up_token", lambda *_a, **_kw: None)
    monkeypatch.setattr(routes, "_require_pricing_writer_configured", lambda: None)
    monkeypatch.setattr(routes, "CommerceAdminSessionLocal", Session)
    monkeypatch.setattr(routes, "post_owner_grant", lambda *_a, **_kw: (
        SimpleNamespace(id="receipt", billing_account_id="customer", amount_units=1_500_000,
                        currency="EUR", units_per_major=1_000_000), False,
    ))
    monkeypatch.setattr(routes.audit, "record", lambda *_a, **kw: observed.append(
        (kw["kind"], kw["strict"], kw["commit"]),
    ))
    with _client("super_admin") as client:
        response = client.post(PATH, json=BODY, headers={"X-Step-Up-Token": "test"})
    assert response.status_code == 200
    assert response.json()["amount_units"] == 1_500_000
    assert observed == [("simorgh_credit_owner_granted", True, False), "commit", "close"]
