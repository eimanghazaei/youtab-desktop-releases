"""Unit tests for the agent budget tracker.

Pure-function tests; no DB, no LLM, no time.sleep — they assert the
mathematical properties of the tracker. The hard-kill semantics are the
property that matters most: a single overrun must raise immediately so
the runtime can mark the run ``kill_switched`` and stop spending.
"""

from __future__ import annotations

import time

import pytest
from app.agents.budgets import Budget, BudgetExceededError, BudgetTracker


def _budget(token=1000, cost=100, latency=10_000) -> Budget:
    return Budget(token_max=token, cost_cents_max=cost, latency_ms_max=latency)


def test_tracker_accumulates_tokens_until_ceiling():
    t = BudgetTracker(_budget(token=100))
    t.add_tokens(40)
    t.add_tokens(40)
    assert t.tokens_used == 80
    with pytest.raises(BudgetExceededError, match="token budget"):
        t.add_tokens(30)


def test_tracker_accumulates_cost_until_ceiling():
    t = BudgetTracker(_budget(cost=50))
    t.add_cost_cents(10.0)
    t.add_cost_cents(20.5)
    assert t.cost_cents == pytest.approx(30.5)
    with pytest.raises(BudgetExceededError, match="cost budget"):
        t.add_cost_cents(25.0)


def test_tracker_rejects_negative_inputs():
    t = BudgetTracker(_budget())
    with pytest.raises(ValueError):
        t.add_tokens(-1)
    with pytest.raises(ValueError):
        t.add_cost_cents(-0.5)


def test_tracker_latency_check_uses_monotonic_clock():
    # Force the started_at into the past so we cross the latency ceiling.
    t = BudgetTracker(_budget(latency=10), started_at_monotonic=time.monotonic() - 1.0)
    with pytest.raises(BudgetExceededError, match="latency budget"):
        t.check_latency()


def test_tracker_snapshot_is_jsonable_and_complete():
    t = BudgetTracker(_budget())
    t.add_tokens(7)
    t.add_cost_cents(1.234)
    snap = t.snapshot()
    assert set(snap.keys()) == {"tokens_used", "cost_cents", "latency_ms"}
    assert snap["tokens_used"] == 7
    assert snap["cost_cents"] == pytest.approx(1.234)
    assert isinstance(snap["latency_ms"], int)
    assert snap["latency_ms"] >= 0


def test_tracker_kill_switch_is_immediate():
    """A single ceiling-breaching call must raise; the runtime depends on
    this for its kill-switch semantics."""
    t = BudgetTracker(_budget(token=10))
    with pytest.raises(BudgetExceededError):
        t.add_tokens(11)
    # And after raising once, the tracker must stay in the breached state.
    assert t.tokens_used == 11
