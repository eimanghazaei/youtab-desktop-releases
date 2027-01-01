"""N workers share ONE rate limit (ADR-0046 ND-06/ND-08).

The defect: ``app.security.rate_limit.requests_store`` is a per-process dict, so
``--workers N`` makes the 60/minute ceiling 60/minute *per worker*. These tests
drive the rewired shared-durable path on real PostgreSQL and prove that N
genuinely distinct backends contending for one caller's window share one budget —
and, as a positive control, that the reverted per-process version multiplies the
ceiling by the worker count.
"""

from __future__ import annotations

from app.agents.shared_enforcement.counters import (
    Outcome,
    current_value,
    try_consume,
)
from app.security.rate_limit import RATE_LIMIT_SCOPE

from .conftest import POSTGRES_ONLY, counter_value, run_concurrently

pytestmark = POSTGRES_ONLY

_KEY = "203.0.113.7"
_WINDOW = "w-fixed"


def test_n_workers_share_one_rate_limit_and_the_overflow_is_refused(engine):
    """L+1 workers, limit L: exactly L granted, 1 refused, all distinct backends."""
    limit = 4

    def consume(session):
        return try_consume(
            session,
            scope=RATE_LIMIT_SCOPE,
            resource_key=_KEY,
            window_key=_WINDOW,
            limit=limit,
        )

    results = run_concurrently(limit + 1, consume)
    outcomes = [r.outcome for r, _ in results]
    pids = [pid for _, pid in results]

    assert outcomes.count(Outcome.GRANTED) == limit, outcomes
    assert outcomes.count(Outcome.LIMIT_EXCEEDED) == 1, outcomes
    # Genuinely N+1 distinct worker backends contended — not one pooled
    # connection answering serially.
    assert len(set(pids)) == limit + 1, pids
    # The shared row holds exactly the ceiling; the (L+1)th did not over-count.
    assert (
        counter_value(engine, scope=RATE_LIMIT_SCOPE, resource_key=_KEY, window_key=_WINDOW)
        == limit
    )


def test_positive_control_per_process_version_multiplies_the_ceiling():
    """Reverted behaviour: each worker gets its OWN full allowance.

    Runs the actual in-process limiter, clearing its process-global store between
    workers to stand in for separate processes. Each of the N workers
    independently grants ``limit`` requests, so the effective ceiling is
    ``N × limit`` — the exact multiplication the shared counter removes.
    """
    from app.security import rate_limit

    limit = rate_limit.RATE_LIMIT
    workers = 3
    granted_per_worker: list[int] = []
    for _ in range(workers):
        rate_limit.requests_store.clear()  # a fresh process, its own empty store
        granted = sum(1 for _ in range(limit + 5) if rate_limit._check_in_process(_KEY))
        granted_per_worker.append(granted)

    assert granted_per_worker == [limit] * workers
    # N independent buckets each honoured the full ceiling: the product-wide
    # limit was multiplied by the worker count.
    assert sum(granted_per_worker) == limit * workers


def test_public_check_rate_limit_routes_to_shared_state(engine, monkeypatch):
    """The unchanged public interface enforces via the shared table, not the dict."""
    from app.security import rate_limit

    monkeypatch.setenv("SHARED_ENFORCEMENT_BACKEND", "database")
    monkeypatch.setattr(rate_limit, "RATE_LIMIT", 3)
    rate_limit.requests_store.clear()

    verdicts = [rate_limit.check_rate_limit(_KEY) for _ in range(4)]

    assert verdicts == [True, True, True, False]
    # Accounting lives in the database, not in the in-process store.
    assert rate_limit.requests_store == {}
    # Exactly one row, one window, counted to the ceiling.
    with engine.connect() as c:
        import sqlalchemy as sa

        rows = (
            c.execute(
                sa.text(
                    "SELECT counter FROM shared_enforcement_counters "
                    "WHERE scope = :s AND resource_key = :r"
                ),
                {"s": RATE_LIMIT_SCOPE, "r": _KEY},
            )
            .scalars()
            .all()
        )
    assert rows == [3], rows


def test_counters_are_durable_across_worker_restart(engine, sessions):
    """ND-06: a worker dies mid-window; a restarted worker recovers the exact total."""
    limit = 5

    first = sessions()
    for _ in range(3):
        assert try_consume(
            first,
            scope=RATE_LIMIT_SCOPE,
            resource_key=_KEY,
            window_key=_WINDOW,
            limit=limit,
        ).granted
    first.commit()
    first.close()  # the worker "dies"

    # A brand-new engine/connection stands in for a restarted worker.
    import sqlalchemy as sa
    from sqlalchemy.orm import sessionmaker

    from .conftest import URL

    restarted_engine = sa.create_engine(URL, future=True)
    try:
        restarted = sessionmaker(bind=restarted_engine, future=True)()
        # The prior consumption survived the restart, exactly.
        assert (
            current_value(restarted, scope=RATE_LIMIT_SCOPE, resource_key=_KEY, window_key=_WINDOW)
            == 3
        )
        # It keeps enforcing the SAME budget: only two units remain.
        assert try_consume(
            restarted, scope=RATE_LIMIT_SCOPE, resource_key=_KEY, window_key=_WINDOW, limit=limit
        ).granted
        assert try_consume(
            restarted, scope=RATE_LIMIT_SCOPE, resource_key=_KEY, window_key=_WINDOW, limit=limit
        ).granted
        assert (
            try_consume(
                restarted,
                scope=RATE_LIMIT_SCOPE,
                resource_key=_KEY,
                window_key=_WINDOW,
                limit=limit,
            ).outcome
            is Outcome.LIMIT_EXCEEDED
        )
        restarted.commit()
        restarted.close()
    finally:
        restarted_engine.dispose()
