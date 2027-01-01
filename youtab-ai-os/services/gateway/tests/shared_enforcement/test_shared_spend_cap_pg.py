"""The voice daily spend cap is GLOBAL across workers (ADR-0046, money path).

``cost_guard`` guarded its daily caps with a ``threading.Lock`` and a per-process
dict, so ``--workers N`` gave each worker its own daily budget — N times the money
the operator authorised. These tests drive the rewired shared-durable path on
real PostgreSQL: one daily budget, a linearizable check-and-commit, and — the
positive control — the reverted per-process version double-spending under a cap
of one.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from sqlalchemy.exc import OperationalError

from app.voice.verification import cost_guard
from app.voice.verification.cost_guard import (
    PROVIDER_DAILY_SCOPE,
    TENANT_DAILY_SCOPE,
)

from .conftest import POSTGRES_ONLY, counter_value, run_concurrently

pytestmark = POSTGRES_ONLY

_PROVIDER = "sms_at"
_DEST = "+31612345678"


@pytest.fixture(autouse=True)
def _no_real_audit(monkeypatch):
    """Cap-hit audits are logging-only; stub them so the suite needs one table."""
    monkeypatch.setattr(cost_guard, "audit_record", lambda *a, **k: None)


def _today() -> str:
    return cost_guard._utc_date_str()


def test_daily_spend_cap_is_global_and_the_overspend_is_refused(engine, monkeypatch):
    """Two concurrent spenders, tenant cap = 1: exactly one send, total charged = cap."""
    monkeypatch.setenv("SHARED_ENFORCEMENT_BACKEND", "database")
    monkeypatch.setenv("AT_DAILY_SEND_CAP", "1000")  # provider cap does not bind
    monkeypatch.setenv(cost_guard.TENANT_DAILY_CAP_ENV, "1")

    def spend(session):
        return cost_guard.check_and_increment(
            session, provider=_PROVIDER, tenant_id="tenant_x", destination=_DEST
        )

    results = run_concurrently(2, spend)
    decisions = [d for d, _ in results]
    pids = [pid for _, pid in results]

    allowed = [d for d in decisions if d.allowed]
    refused = [d for d in decisions if not d.allowed]
    assert len(allowed) == 1, decisions
    assert len(refused) == 1, decisions
    assert refused[0].reason == "tenant_daily"
    assert len(set(pids)) == 2, pids  # genuinely two backends contended

    # Money invariant: total charged never exceeds the cap, and both-or-neither
    # held — the refused worker's provider increment was rolled back too.
    assert (
        counter_value(
            engine, scope=TENANT_DAILY_SCOPE, resource_key="tenant_x", window_key=_today()
        )
        == 1
    )
    assert (
        counter_value(
            engine, scope=PROVIDER_DAILY_SCOPE, resource_key=_PROVIDER, window_key=_today()
        )
        == 1
    )


def test_positive_control_per_process_version_double_spends(monkeypatch):
    """Reverted behaviour: two processes each grant a send under a global cap of 1."""
    monkeypatch.delenv("SHARED_ENFORCEMENT_BACKEND", raising=False)  # in-process path
    monkeypatch.setenv("AT_DAILY_SEND_CAP", "1000")
    monkeypatch.setenv(cost_guard.TENANT_DAILY_CAP_ENV, "1")

    allowed: list[bool] = []
    for _ in range(2):
        cost_guard._reset_for_tests()  # a fresh process, its own empty counters
        decision = cost_guard.check_and_increment(
            MagicMock(), provider=_PROVIDER, tenant_id="tenant_x", destination=_DEST
        )
        allowed.append(decision.allowed)

    # Both "workers" sent under a daily cap of one: 2× the authorised spend.
    assert allowed == [True, True]


def test_tenant_scoped_cap_cannot_spend_another_tenants_budget(engine, db, monkeypatch):
    """ND-09: one tenant's cap being reached leaves another tenant's intact."""
    monkeypatch.setenv("SHARED_ENFORCEMENT_BACKEND", "database")
    monkeypatch.setenv("AT_DAILY_SEND_CAP", "1000")
    monkeypatch.setenv(cost_guard.TENANT_DAILY_CAP_ENV, "1")

    first = cost_guard.check_and_increment(
        db, provider=_PROVIDER, tenant_id="tenant_A", destination=_DEST
    )
    capped = cost_guard.check_and_increment(
        db, provider=_PROVIDER, tenant_id="tenant_A", destination=_DEST
    )
    other = cost_guard.check_and_increment(
        db, provider=_PROVIDER, tenant_id="tenant_B", destination=_DEST
    )

    assert first.allowed is True
    assert capped.allowed is False and capped.reason == "tenant_daily"
    assert other.allowed is True  # tenant B's budget was never touched by A

    assert (
        counter_value(
            engine, scope=TENANT_DAILY_SCOPE, resource_key="tenant_A", window_key=_today()
        )
        == 1
    )
    assert (
        counter_value(
            engine, scope=TENANT_DAILY_SCOPE, resource_key="tenant_B", window_key=_today()
        )
        == 1
    )


def test_money_path_fails_closed_when_shared_state_is_unavailable(monkeypatch):
    """ND-08: a database error refuses the send; it never falls back to per-process."""
    monkeypatch.setenv("SHARED_ENFORCEMENT_BACKEND", "database")
    monkeypatch.setenv("AT_DAILY_SEND_CAP", "1000")
    monkeypatch.setenv(cost_guard.TENANT_DAILY_CAP_ENV, "5")

    broken = MagicMock()
    broken.begin_nested.side_effect = OperationalError("SAVEPOINT", {}, Exception("down"))

    decision = cost_guard.check_and_increment(
        broken, provider=_PROVIDER, tenant_id="tenant_x", destination=_DEST
    )

    assert decision.allowed is False
    assert decision.reason == "enforcement_unavailable"


def test_provider_cap_binds_and_refuses_without_charging_tenant(engine, db, monkeypatch):
    """The provider layer refuses first; the tenant counter is never touched."""
    monkeypatch.setenv("SHARED_ENFORCEMENT_BACKEND", "database")
    monkeypatch.setenv("AT_DAILY_SEND_CAP", "1")
    monkeypatch.setenv(cost_guard.TENANT_DAILY_CAP_ENV, "1000")

    first = cost_guard.check_and_increment(
        db, provider=_PROVIDER, tenant_id="tenant_z", destination=_DEST
    )
    capped = cost_guard.check_and_increment(
        db, provider=_PROVIDER, tenant_id="tenant_z", destination=_DEST
    )

    assert first.allowed is True
    assert capped.allowed is False and capped.reason == "provider_daily"
    # One send charged to both counters; the refused attempt charged neither.
    assert (
        counter_value(
            engine, scope=PROVIDER_DAILY_SCOPE, resource_key=_PROVIDER, window_key=_today()
        )
        == 1
    )
    assert (
        counter_value(
            engine, scope=TENANT_DAILY_SCOPE, resource_key="tenant_z", window_key=_today()
        )
        == 1
    )
