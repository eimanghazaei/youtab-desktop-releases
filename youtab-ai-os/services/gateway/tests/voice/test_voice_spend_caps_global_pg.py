"""Connecting Voice to the Brain keeps the voice spend caps GLOBAL (ADR-0046/#369).

The task's spend-cap proof: connecting Voice to the one Brain must not
reintroduce a process-local spend counter. Two independent proofs:

* **behavioural (mirrors #369)** — two concurrent voice spenders against a daily
  cap of one: exactly one send is allowed, both workers are genuinely distinct
  PostgreSQL backends, and the shared durable counter never exceeds the cap. This
  is the same money-path proof as ``tests/shared_enforcement/test_shared_spend_cap_pg``,
  re-run here as the Voice regression fence.
* **structural** — the Voice→Brain connection modules
  (:mod:`app.brain.surfaces.voice_bridge`, :mod:`app.voice.streaming.brain_turn`)
  and the engine's changed turn path do not maintain a per-process daily spend
  counter and do not bypass ``cost_guard`` — the cap stays exactly where #369 put
  it, in the shared-durable path.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import sqlalchemy as sa
from app.voice.verification import cost_guard
from app.voice.verification.cost_guard import PROVIDER_DAILY_SCOPE, TENANT_DAILY_SCOPE

from tests.shared_enforcement.conftest import (
    POSTGRES_ONLY,
    URL,
    counter_value,
    run_concurrently,
)

pytestmark = POSTGRES_ONLY

_PROVIDER = "sms_at"
_DEST = "+31612345678"


@pytest.fixture()
def enforcement_engine():
    """A fresh engine on the shared-enforcement DB with an empty counter table."""

    from app.agents.shared_enforcement.db_models import SharedEnforcementCounter

    eng = sa.create_engine(URL, future=True)
    SharedEnforcementCounter.__table__.create(bind=eng, checkfirst=True)
    with eng.begin() as c:
        c.execute(sa.text("DELETE FROM shared_enforcement_counters"))
    cost_guard._reset_for_tests()
    yield eng
    with eng.begin() as c:
        c.execute(sa.text("DELETE FROM shared_enforcement_counters"))
    cost_guard._reset_for_tests()
    eng.dispose()


@pytest.fixture(autouse=True)
def _no_real_audit(monkeypatch):
    monkeypatch.setattr(cost_guard, "audit_record", lambda *a, **k: None)


def _today() -> str:
    return cost_guard._utc_date_str()


def test_voice_daily_spend_cap_stays_global_across_workers(enforcement_engine, monkeypatch):
    """Two concurrent voice spenders, tenant cap = 1: exactly one send, and the
    shared counter is charged exactly once — not once per worker."""

    monkeypatch.setenv("SHARED_ENFORCEMENT_BACKEND", "database")
    monkeypatch.setenv("AT_DAILY_SEND_CAP", "1000")  # provider cap does not bind
    monkeypatch.setenv(cost_guard.TENANT_DAILY_CAP_ENV, "1")

    def spend(session):
        return cost_guard.check_and_increment(
            session, provider=_PROVIDER, tenant_id="tenant_voice", destination=_DEST
        )

    results = run_concurrently(2, spend)
    decisions = [d for d, _ in results]
    pids = [pid for _, pid in results]

    allowed = [d for d in decisions if getattr(d, "allowed", False)]
    refused = [d for d in decisions if not getattr(d, "allowed", True)]
    assert len(allowed) == 1, decisions
    assert len(refused) == 1, decisions
    assert refused[0].reason == "tenant_daily"
    assert len(set(pids)) == 2, pids  # genuinely two backends contended

    # The money invariant: total charged never exceeds the cap, both-or-neither.
    assert (
        counter_value(
            enforcement_engine,
            scope=TENANT_DAILY_SCOPE,
            resource_key="tenant_voice",
            window_key=_today(),
        )
        == 1
    )
    assert (
        counter_value(
            enforcement_engine,
            scope=PROVIDER_DAILY_SCOPE,
            resource_key=_PROVIDER,
            window_key=_today(),
        )
        == 1
    )


def test_the_voice_brain_connection_adds_no_process_local_spend_counter():
    """The regression the task names, guarded structurally.

    The Voice->Brain connection touches memory, identity and engine selection —
    it must not touch the spend path at all. It neither maintains a per-process
    daily counter (the exact ``--workers N`` times-money defect #369 removed) nor
    bypasses ``cost_guard`` to spend without the cap.
    """

    import app.brain.surfaces.voice_bridge as voice_bridge
    import app.voice.streaming.brain_turn as brain_turn

    for module in (voice_bridge, brain_turn):
        src = Path(module.__file__).read_text(encoding="utf-8")
        # No per-process daily-counter machinery.
        assert "defaultdict" not in src, module.__name__
        assert "_provider_daily" not in src and "_tenant_daily" not in src, module.__name__
        assert "DAILY_SEND_CAP" not in src, module.__name__
        # It does not reach into the spend path to increment or bypass it.
        assert "check_and_increment" not in src, module.__name__
