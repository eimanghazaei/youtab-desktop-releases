"""The publish route fails closed in production when the privileged writer is
unconfigured or misconfigured.

Three production failure modes must refuse rather than fall back to
``DATABASE_URL`` (which could name a privileged identity):

* both ``COMMERCE_ADMIN_DATABASE_URL`` and ``DB_COMMERCE_ADMIN_ROLE`` unset;
* the DSN set but the declared role unset (so the ACL machinery would skip it);
* the DSN's username not matching the declared role (least-privilege bypass).
"""

from __future__ import annotations

import json

from app.auth.dependencies import get_current_user
from app.commerce.routes import router as commerce_router
from app.core.settings import reset_settings
from app.db.user_models import ROLE_SUPER_ADMIN
from fastapi import FastAPI
from fastapi.testclient import TestClient

_BODY = {
    "package_key": "pro",
    "public_name": "Pro",
    "display_name": "Pro",
    "description": "all agents",
    "reason": "test",
    "base_price_eur_cents": 1500,
    "original_price_eur_cents": 2500,
    "price_per_1m_tokens_eur_cents": 200,
}

# DATABASE_URL must pass assert_production_safe (non-placeholder password >= 12).
_PROD_DB_URL = "postgresql://youtab:production_password_123@postgres:5432/youtab_ai"
_CA_DB_URL = "postgresql://youtab_commerce_admin:production_password_123@postgres:5432/youtab_ai"


def _client(monkeypatch, *, dsn: str, role: str) -> TestClient:
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("COMMERCE_ADMIN_DATABASE_URL", dsn)
    monkeypatch.setenv("DB_COMMERCE_ADMIN_ROLE", role)
    monkeypatch.setenv("JWT_SECRET", "c" * 40)
    # Cursor signing is an independent production secret. Supplying it keeps
    # this test focused on the commerce-writer refusal while preserving the
    # global production startup fail-closed contract.
    monkeypatch.setenv("MEMORY_CURSOR_HMAC_KEY", "m" * 40)
    monkeypatch.setenv(
        "LEARNING_ADOPTION_DATABASE_URL",
        "postgresql://youtab_learning_adoption:commerce-adoption-password-42@postgres:5432/youtab_ai",
    )
    monkeypatch.setenv(
        "LEARNING_EVIDENCE_VERIFY_KEYS",
        json.dumps({"commerce-test-v1": "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="}),
    )
    # Configure the unrelated, public-only Learning transport boundary so a
    # Gateway production-safety failure cannot hide the commerce route's typed
    # fail-closed contract.  No producer/verifier DB or signing authority is
    # granted to this process.
    monkeypatch.setenv("LEARNING_PRODUCER_SERVICE_KEY", "p" * 40)
    monkeypatch.setenv("LEARNING_VERIFIER_SERVICE_KEY", "v" * 40)
    monkeypatch.setenv("LEARNING_PRODUCER_SERVICE_URL", "http://learning-producer-authority:8000")
    monkeypatch.setenv("LEARNING_VERIFIER_SERVICE_URL", "http://learning-verifier-authority:8000")
    monkeypatch.delenv("LEARNING_PRODUCER_DATABASE_URL", raising=False)
    monkeypatch.delenv("LEARNING_VERIFIER_DATABASE_URL", raising=False)
    monkeypatch.delenv("LEARNING_AUTHORITY_SERVICE_KEY", raising=False)
    monkeypatch.delenv("LEARNING_EVIDENCE_SIGNING_KEYS", raising=False)
    monkeypatch.setenv("DATABASE_URL", _PROD_DB_URL)
    reset_settings()

    app = FastAPI()
    app.include_router(commerce_router)
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "u1",
        "username": "admin",
        "role": ROLE_SUPER_ADMIN,
        "tenant_id": "t1",
    }
    monkeypatch.setattr("app.auth.step_up_dep.verify_step_up_token", lambda *a, **k: None)
    return TestClient(app, raise_server_exceptions=False)


def _publish(client: TestClient):
    return client.post(
        "/v1/superadmin/commerce/publish", json=_BODY, headers={"X-Step-Up-Token": "fake"}
    )


def test_publish_fails_closed_when_dsn_unset(monkeypatch) -> None:
    client = _client(monkeypatch, dsn="", role="")
    resp = _publish(client)
    assert resp.status_code == 503
    assert resp.json()["detail"]["code"] == "publish_unconfigured"
    reset_settings()


def test_publish_fails_closed_when_role_unset(monkeypatch) -> None:
    client = _client(monkeypatch, dsn=_CA_DB_URL, role="")
    resp = _publish(client)
    assert resp.status_code == 503
    assert resp.json()["detail"]["code"] == "publish_unconfigured"
    reset_settings()


def test_publish_fails_closed_when_dsn_role_mismatches_declared_role(monkeypatch) -> None:
    # DSN connects as `youtab` (the superuser) but the declared role is different.
    client = _client(monkeypatch, dsn=_PROD_DB_URL, role="youtab_commerce_admin")
    resp = _publish(client)
    assert resp.status_code == 503
    assert resp.json()["detail"]["code"] == "publish_misconfigured"
    reset_settings()
