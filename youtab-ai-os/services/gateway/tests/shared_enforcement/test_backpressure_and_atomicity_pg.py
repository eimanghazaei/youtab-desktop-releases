"""Backpressure queues (never refuses/fabricates), and the last unit is atomic.

Two ADR-0046 obligations:

* A shared concurrency bound at capacity must signal *retryable backpressure* so
  the durable-execution substrate re-enqueues and resumes — not a 503 refusal and
  not a fabricated success (ND-08/ND-11).
* Two concurrent check-and-commits on the last unit must resolve to exactly one
  winner on real PostgreSQL, reported with the contending backend pids (ND-06).
"""

from __future__ import annotations

from app.agents.shared_enforcement.counters import (
    LIVE_WINDOW,
    Outcome,
    release_slot,
    try_acquire_slot,
    try_consume,
)

from .conftest import POSTGRES_ONLY, counter_value, run_concurrently

pytestmark = POSTGRES_ONLY

_CONC_SCOPE = "concurrency:agent_run"
_POOL = "pool-1"


def test_backpressure_signals_retry_then_resumes_when_a_slot_frees(engine):
    """At capacity the call is retryable backpressure; a later attempt succeeds."""
    limit = 2

    def acquire(session):
        return try_acquire_slot(session, scope=_CONC_SCOPE, resource_key=_POOL, limit=limit)

    results = run_concurrently(limit + 1, acquire)
    outcomes = [r.outcome for r, _ in results]
    pids = [pid for _, pid in results]

    assert outcomes.count(Outcome.GRANTED) == limit, outcomes
    assert outcomes.count(Outcome.AT_CAPACITY) == 1, outcomes

    # The refusal is backpressure, not a limit breach: it is retryable, and it is
    # NOT a fabricated grant.
    backpressured = next(r for r, _ in results if r.outcome is Outcome.AT_CAPACITY)
    assert backpressured.retryable is True
    assert backpressured.granted is False
    assert len(set(pids)) == limit + 1, pids
    # Capacity is exactly full — never over-committed past the shared bound.
    assert (
        counter_value(engine, scope=_CONC_SCOPE, resource_key=_POOL, window_key=LIVE_WINDOW)
        == limit
    )

    # The substrate frees a slot; the previously backpressured work now resumes.
    from sqlalchemy.orm import sessionmaker

    from .conftest import URL
    import sqlalchemy as sa

    resume_engine = sa.create_engine(URL, future=True)
    try:
        session = sessionmaker(bind=resume_engine, future=True)()
        release_slot(session, scope=_CONC_SCOPE, resource_key=_POOL)
        session.commit()
        resumed = try_acquire_slot(session, scope=_CONC_SCOPE, resource_key=_POOL, limit=limit)
        session.commit()
        session.close()
        assert resumed.outcome is Outcome.GRANTED, resumed
    finally:
        resume_engine.dispose()


def test_backpressure_is_not_the_same_outcome_as_a_hard_limit(db):
    """A concurrency slot full is retryable; a rate/spend ceiling reached is not."""
    at_capacity = try_acquire_slot(db, scope=_CONC_SCOPE, resource_key="full", limit=0)
    hard_limit = try_consume(
        db, scope="rate_limit:http", resource_key="ip", window_key="w", limit=0
    )
    db.rollback()

    assert at_capacity.outcome is Outcome.AT_CAPACITY and at_capacity.retryable
    assert hard_limit.outcome is Outcome.LIMIT_EXCEEDED and not hard_limit.retryable


def test_two_concurrent_commits_on_the_last_unit_exactly_one_wins(engine):
    """ND-06 atomicity: limit=1, many workers, exactly one grant; pids reported."""
    workers = 8

    def take_last_unit(session):
        return try_consume(
            session,
            scope="atomicity:last-unit",
            resource_key="single",
            window_key="w",
            limit=1,
        )

    results = run_concurrently(workers, take_last_unit)
    outcomes = [r.outcome for r, _ in results]
    pids = [pid for _, pid in results]

    winners = [pid for (r, pid) in results if r.outcome is Outcome.GRANTED]
    assert outcomes.count(Outcome.GRANTED) == 1, outcomes
    assert outcomes.count(Outcome.LIMIT_EXCEEDED) == workers - 1, outcomes
    assert len(set(pids)) == workers, pids  # every worker was a distinct backend
    # Exactly one backend won the single unit; the counter never exceeded 1.
    assert len(winners) == 1
    assert (
        counter_value(engine, scope="atomicity:last-unit", resource_key="single", window_key="w")
        == 1
    )
