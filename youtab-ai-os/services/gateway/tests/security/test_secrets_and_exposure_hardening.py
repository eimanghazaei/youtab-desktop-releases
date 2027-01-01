"""OWASP A02/A05 hardening — regression proof for the non-A01 fixes.

Covers the three findings that were not route access-control:

* **A02** — ``JWT_SECRET`` no longer falls back to a literal published in
  this repository.
* **A05** — ``/metrics`` can be closed with a token, and is denied at the
  edge by the committed nginx config.
* **A05/abuse** — the unauthenticated OTP-request endpoint is capped per
  RECIPIENT, so it cannot be pointed at a victim's inbox.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from app.core.settings import INSECURE_JWT_PLACEHOLDERS, Settings
from app.db.database import engine
from app.db.email_models import OTPCode
from app.main import app
from fastapi.testclient import TestClient

_REPO_ROOT = Path(__file__).resolve().parents[4]


# ---------------------------------------------------------------------------
# A02 — JWT signing key
# ---------------------------------------------------------------------------


def test_unset_jwt_secret_is_random_not_a_published_constant(monkeypatch):
    """A shipped default is a signing key every reader of the source owns."""
    monkeypatch.delenv("JWT_SECRET", raising=False)

    first = Settings().jwt_secret
    second = Settings().jwt_secret

    assert first not in INSECURE_JWT_PLACEHOLDERS
    assert first != "fallback_secret", "the published placeholder came back"
    assert len(first) >= 32
    assert first != second, "the fallback must be random, not a constant"


def test_production_still_refuses_an_explicit_placeholder(monkeypatch):
    """The random fallback must not weaken the production boot check."""
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET", "fallback_secret")
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:a-long-safe-password@h:5432/d")

    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        Settings().assert_production_safe()


def test_production_requires_a_distinct_memory_cursor_hmac_key(monkeypatch):
    jwt_key = "jwt-production-key-" + "x" * 48
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET", jwt_key)
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:a-long-safe-password@h:5432/d")
    monkeypatch.delenv("MEMORY_CURSOR_HMAC_KEY", raising=False)

    with pytest.raises(RuntimeError, match="MEMORY_CURSOR_HMAC_KEY is unset"):
        Settings().assert_production_safe()

    monkeypatch.setenv("MEMORY_CURSOR_HMAC_KEY", jwt_key)
    with pytest.raises(RuntimeError, match="must be distinct from JWT_SECRET"):
        Settings().assert_production_safe()


# ---------------------------------------------------------------------------
# A05 — /metrics exposure
# ---------------------------------------------------------------------------


@pytest.fixture
def client():
    app.dependency_overrides.clear()
    try:
        yield TestClient(app, raise_server_exceptions=False)
    finally:
        app.dependency_overrides.clear()


def test_metrics_open_when_no_token_configured(client, monkeypatch):
    """Default behaviour is unchanged so Prometheus keeps scraping."""
    monkeypatch.delenv("METRICS_TOKEN", raising=False)
    assert client.get("/metrics").status_code == 200


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong-token"},
        {"Authorization": "Basic s3cr3t"},
        {"Authorization": "s3cr3t"},
    ],
)
def test_metrics_rejects_bad_credentials_when_token_configured(client, monkeypatch, headers):
    monkeypatch.setenv("METRICS_TOKEN", "s3cr3t")
    assert client.get("/metrics", headers=headers).status_code == 401


def test_metrics_accepts_the_configured_token(client, monkeypatch):
    monkeypatch.setenv("METRICS_TOKEN", "s3cr3t")
    resp = client.get("/metrics", headers={"Authorization": "Bearer s3cr3t"})
    assert resp.status_code == 200


def test_edge_config_denies_metrics_publicly():
    """The primary control: nginx must not proxy /metrics to the internet."""
    conf = (_REPO_ROOT / "infrastructure/nginx/nginx.conf").read_text(encoding="utf-8")
    assert "location = /metrics" in conf, "the /metrics deny rule was removed"
    metrics_block = conf.split("location = /metrics", 1)[1].split("}", 1)[0]
    assert "deny all" in metrics_block


# ---------------------------------------------------------------------------
# A05 / abuse — OTP request is capped per recipient
# ---------------------------------------------------------------------------


@pytest.fixture
def _otp_table():
    OTPCode.__table__.create(bind=engine, checkfirst=True)
    yield


def test_otp_requests_are_capped_per_recipient(_otp_table):
    """The endpoint is unauthenticated; without a per-address cap it is an
    email cannon pointed at whoever the attacker names."""
    from app.email import service

    sent: list[str] = []
    with patch.object(service, "send_email", lambda **kw: sent.append(kw["to"])):
        for _ in range(8):
            service.request_otp("victim@example.test", "verify")

    assert len(sent) == 1, f"{len(sent)} emails reached one address; the cap is not holding"


def test_the_cap_is_keyed_on_the_recipient_not_global(_otp_table):
    """Throttling one address must not deny service to everybody else."""
    from app.email import service

    sent: list[str] = []
    with patch.object(service, "send_email", lambda **kw: sent.append(kw["to"])):
        service.request_otp("first@example.test", "verify")
        service.request_otp("first@example.test", "verify")  # throttled
        service.request_otp("second@example.test", "verify")  # unaffected

    assert sent == ["first@example.test", "second@example.test"]


def test_a_throttled_request_does_not_reveal_that_it_was_throttled(_otp_table):
    """A distinct error would tell a prober which addresses are targeted."""
    from app.email import service

    with patch.object(service, "send_email", lambda **kw: None):
        first = service.request_otp("quiet@example.test", "verify")
        throttled = service.request_otp("quiet@example.test", "verify")

    assert first == throttled
