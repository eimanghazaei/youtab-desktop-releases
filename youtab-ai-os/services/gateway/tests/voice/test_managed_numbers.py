"""Managed-number tier — unit tests for the entitlement gate.

The full DB-backed flow is exercised in integration; here we stub the
SQLAlchemy session so the test runs without a live Postgres.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.voice.managed_numbers import (
    MANAGED_PLAN_CODES,
    SubscriptionRequired,
    has_managed_caller_id_entitlement,
    resolve_managed_caller_id,
)


class _StubQuery:
    def __init__(self, rows):
        self._rows = rows

    def filter(self, *_args, **_kwargs):
        return self

    def all(self):
        return self._rows

    def first(self):
        return self._rows[0] if self._rows else None


class _StubSession:
    def __init__(self, *, subscriptions=None, getter=None):
        self._subscriptions = subscriptions or []
        self._getter = getter

    def query(self, model):  # noqa: ARG002 — model is unused here
        return _StubQuery(self._subscriptions)

    def get(self, model, _id):  # noqa: ARG002
        return self._getter(_id) if self._getter else None


def test_entitlement_returns_plan_code_when_subscribed():
    sub = SimpleNamespace(org_id="t", plan_code="managed-numbers-pro", status="active")
    db = _StubSession(subscriptions=[sub])
    assert has_managed_caller_id_entitlement(db=db, tenant_id="t") == "managed-numbers-pro"


def test_entitlement_returns_none_when_not_subscribed():
    db = _StubSession(subscriptions=[])
    assert has_managed_caller_id_entitlement(db=db, tenant_id="t") is None


def test_entitlement_ignores_inactive_subscriptions():
    sub = SimpleNamespace(org_id="t", plan_code="managed-numbers-basic", status="cancelled")
    db = _StubSession(subscriptions=[sub])
    assert has_managed_caller_id_entitlement(db=db, tenant_id="t") is None


def test_entitlement_ignores_unrelated_plans():
    sub = SimpleNamespace(org_id="t", plan_code="youtab-ai-os-pro", status="active")
    db = _StubSession(subscriptions=[sub])
    assert has_managed_caller_id_entitlement(db=db, tenant_id="t") is None


def test_entitlement_accepts_legacy_plan_attr_name():
    """Some Subscription rows expose the plan code as ``plan`` rather than
    ``plan_code``. Read both."""
    sub = SimpleNamespace(org_id="t", plan="managed-numbers-basic", status="active")
    db = _StubSession(subscriptions=[sub])
    assert has_managed_caller_id_entitlement(db=db, tenant_id="t") == "managed-numbers-basic"


def test_resolve_raises_subscription_required_when_unentitled():
    db = _StubSession(subscriptions=[])
    with pytest.raises(SubscriptionRequired):
        resolve_managed_caller_id(db=db, tenant_id="t", user_id="u", preferred_display_name=None)


def test_managed_plan_codes_are_a_frozenset_of_strings():
    assert isinstance(MANAGED_PLAN_CODES, frozenset)
    assert all(isinstance(p, str) for p in MANAGED_PLAN_CODES)
    assert "managed-numbers-pro" in MANAGED_PLAN_CODES
