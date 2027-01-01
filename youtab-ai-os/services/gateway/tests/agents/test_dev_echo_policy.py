"""Production-policy test: the in-gateway echo runtime can NEVER run in production.

Pins the AR-PROD-01 architecture correction — the echo/in-gateway executor is a
non-production test adapter only; it must be impossible to activate under a
production environment, and it is never an automatic fallback for /v1/agents.

The gate reads env live (no settings construction), so these tests just set the
environment and assert the decision.
"""

from __future__ import annotations

import pytest
from app.agents.dev_echo_policy import is_dev_echo_enabled


@pytest.mark.parametrize("app_env", ["production", "prod", "PRODUCTION", "Prod"])
def test_echo_never_enabled_in_production_even_with_flag(monkeypatch, app_env):
    monkeypatch.setenv("APP_ENV", app_env)
    monkeypatch.setenv("AGENT_RUNTIME_DEV_ECHO", "1")
    assert is_dev_echo_enabled() is False


def test_echo_disabled_by_default_in_non_production(monkeypatch):
    monkeypatch.setenv("APP_ENV", "local")
    monkeypatch.delenv("AGENT_RUNTIME_DEV_ECHO", raising=False)
    assert is_dev_echo_enabled() is False


def test_echo_requires_explicit_optin_in_non_production(monkeypatch):
    monkeypatch.setenv("APP_ENV", "local")
    monkeypatch.setenv("AGENT_RUNTIME_DEV_ECHO", "0")
    assert is_dev_echo_enabled() is False
    monkeypatch.setenv("AGENT_RUNTIME_DEV_ECHO", "1")
    assert is_dev_echo_enabled() is True
    monkeypatch.setenv("APP_ENV", "staging")
    monkeypatch.setenv("AGENT_RUNTIME_DEV_ECHO", "true")
    assert is_dev_echo_enabled() is True
