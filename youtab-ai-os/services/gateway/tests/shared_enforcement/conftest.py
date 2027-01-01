"""Fixtures for the shared-durable-enforcement suites (ADR-0046).

Everything load-bearing here is a property of PostgreSQL, not of the Python: the
atomic ``INSERT … ON CONFLICT DO UPDATE … WHERE … RETURNING`` is linearizable
only because a real backend serializes the row lock across genuinely concurrent
connections. SQLite would run every "worker" on one serialized in-process
connection and report the suite green while proving nothing about workers, so the
suites skip unless ``SHARED_ENFORCEMENT_TEST_DATABASE_URL`` names a PostgreSQL —
and each concurrency proof asserts the workers really were distinct backends
(distinct ``pg_backend_pid()``), so a pool that quietly handed back one
connection cannot pass either.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Callable

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session, sessionmaker


def _resolve_url() -> str:
    """The PostgreSQL DSN these suites run against.

    Prefer a dedicated ``SHARED_ENFORCEMENT_TEST_DATABASE_URL`` (so the suite can
    be pointed at a throwaway database), but fall back to ``DATABASE_URL`` when it
    already names a PostgreSQL — that is what CI's "Backend tests" job sets, so
    the concurrency proofs execute there automatically once the migration chain
    re-linearizes, with no workflow edit. A SQLite ``DATABASE_URL`` is ignored so
    the suite skips rather than pretending to prove cross-worker behaviour on a
    serialized in-process connection.
    """
    dedicated = os.environ.get("SHARED_ENFORCEMENT_TEST_DATABASE_URL", "")
    if dedicated:
        return dedicated
    fallback = os.environ.get("DATABASE_URL", "")
    return fallback if fallback.startswith("postgresql") else ""


URL = _resolve_url()

POSTGRES_ONLY = pytest.mark.skipif(
    not URL.startswith("postgresql"),
    reason="shared-durable enforcement is PostgreSQL-only; set "
    "SHARED_ENFORCEMENT_TEST_DATABASE_URL (or a postgresql:// DATABASE_URL)",
)


@pytest.fixture(scope="session")
def engine():
    eng = sa.create_engine(URL, future=True)
    # The one table these suites need; created from the ORM model so the test
    # schema matches production's create_all path exactly.
    from app.agents.shared_enforcement.db_models import SharedEnforcementCounter

    SharedEnforcementCounter.__table__.create(bind=eng, checkfirst=True)
    yield eng
    eng.dispose()


@pytest.fixture(scope="session")
def sessions(engine) -> Callable[[], Session]:
    return sessionmaker(bind=engine, future=True)


@pytest.fixture(autouse=True)
def _clean(engine):
    """Every test starts with an empty counter table and clean process state."""
    with engine.begin() as c:
        c.execute(sa.text("DELETE FROM shared_enforcement_counters"))
    # The in-process fallbacks/positive-controls share module globals; reset them
    # so one suite's counters never leak into another's assertions.
    from app.security import rate_limit
    from app.voice.verification import cost_guard

    rate_limit.requests_store.clear()
    cost_guard._reset_for_tests()
    yield
    with engine.begin() as c:
        c.execute(sa.text("DELETE FROM shared_enforcement_counters"))
    rate_limit.requests_store.clear()
    cost_guard._reset_for_tests()


@pytest.fixture
def db(sessions) -> Session:
    session = sessions()
    yield session
    session.close()


def backend_pid(session: Session) -> int:
    """The PostgreSQL backend process id serving this session's connection."""
    return int(session.execute(sa.text("SELECT pg_backend_pid()")).scalar())


def run_concurrently(count: int, op: Callable[[Session], Any]) -> list[tuple[Any, int]]:
    """Run ``op(session)`` on ``count`` INDEPENDENT engines, all at once.

    Each simulated worker gets its own engine — hence its own pool, connection,
    and backend process — so this is genuinely N processes contending for one
    shared counter row, not N threads sharing one connection. A ``Barrier``
    releases every worker into ``op`` at the same instant to maximise overlap on
    the contended row. Returns ``[(result_or_exception, backend_pid), …]`` in
    worker order.
    """
    engines = [sa.create_engine(URL, future=True) for _ in range(count)]
    barrier = threading.Barrier(count)
    results: list[tuple[Any, int]] = [(None, -1)] * count

    def worker(index: int) -> None:
        eng = engines[index]
        session = sessionmaker(bind=eng, future=True)()
        pid = backend_pid(session)
        try:
            barrier.wait(timeout=30)
            outcome: Any = op(session)
            session.commit()
        except Exception as exc:  # noqa: BLE001 — recorded and asserted on
            session.rollback()
            outcome = exc
        finally:
            results[index] = (outcome, pid)
            session.close()

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for eng in engines:
        eng.dispose()
    return results


def counter_value(engine, *, scope: str, resource_key: str, window_key: str) -> int:
    """Read a counter straight from the table (bypassing the primitive)."""
    with engine.connect() as c:
        value = c.execute(
            sa.text(
                "SELECT counter FROM shared_enforcement_counters "
                "WHERE scope = :s AND resource_key = :r AND window_key = :w"
            ),
            {"s": scope, "r": resource_key, "w": window_key},
        ).scalar()
    return int(value) if value is not None else 0
