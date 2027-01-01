"""Real-PostgreSQL proof that the queue-depth gauge counts only enqueued
dispatchable-waiting work — never in-flight calls or recovery-reconciliation
rows (SCALE-03, Greptile P1 "Queue depth includes active calls").

The in-process fake in ``test_call_scheduler_bounded.py`` cannot prove the SQL
predicate: its ``.filter()`` is a no-op, so it can only mirror the intended
semantics. This suite executes ``_waiting_depth`` against a REAL PostgreSQL,
seeding one row in every relevant status, so the actual
``AgentCallTask.status.in_(WAITING_STATUSES)`` WHERE clause is exercised. It
skips cleanly (never silently "passes") when no ``postgresql://`` DSN is set;
in CI ``DATABASE_URL`` is PostgreSQL, so it runs.
"""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime, timedelta

import pytest
import sqlalchemy as sa
from app.db.learning_models import AgentCallTask
from app.workers import call_scheduler
from sqlalchemy.orm import sessionmaker

_DSN = os.environ.get("DATABASE_URL", "")
POSTGRES_ONLY = pytest.mark.skipif(
    not _DSN.startswith("postgresql"),
    reason="queue-depth predicate proof requires a real PostgreSQL DATABASE_URL "
    "(the in-process fake cannot exercise the SQL WHERE clause).",
)


@pytest.fixture(scope="module")
def engine():
    eng = sa.create_engine(_DSN, future=True)
    AgentCallTask.__table__.create(bind=eng, checkfirst=True)
    yield eng
    eng.dispose()


@pytest.fixture
def db(engine):
    Session = sessionmaker(bind=engine, future=True)
    session = Session()
    yield session
    session.close()


def _mk(session, *, status: str, schedule_type: str = "now", scheduled_at=None, report=None):
    task = AgentCallTask(
        id=f"qd-{uuid.uuid4().hex}",
        org_id="tenant-qd",
        user_id="user-qd",
        contact_name="Contact",
        phone_number="+10000000000",
        message="hello",
        status=status,
        schedule_type=schedule_type,
        scheduled_at=scheduled_at,
        report=report,
        created_at=datetime.now(UTC).replace(tzinfo=None),
    )
    session.add(task)
    return task


@pytest.fixture(autouse=True)
def _clean(engine):
    with engine.begin() as c:
        c.execute(sa.text("DELETE FROM agent_call_tasks WHERE org_id = 'tenant-qd'"))
    yield
    with engine.begin() as c:
        c.execute(sa.text("DELETE FROM agent_call_tasks WHERE org_id = 'tenant-qd'"))


@POSTGRES_ONLY
def test_waiting_depth_counts_only_queued_and_ready(db):
    """queued + ready (incl. a future-scheduled queued row) are counted; every
    in-flight/active state and the recovery-terminal row are NOT."""
    future = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    _mk(db, status="queued")  # counted
    _mk(db, status="ready")  # counted
    _mk(db, status="queued", schedule_type="scheduled", scheduled_at=future)  # counted (enqueued)
    # None of the below are "waiting": in-flight/active calls being serviced ...
    for active in ("calling", "initiated", "ringing", "in-progress", "answered"):
        _mk(db, status=active)
    # ... and a recovery-terminal row lacking a report (eligible for the SCAN's
    # reconciliation, but not queue depth).
    _mk(db, status="completed", report=None)
    db.commit()

    assert call_scheduler._waiting_depth(db) == 3


@POSTGRES_ONLY
def test_active_calls_alone_yield_zero_waiting_depth(db):
    """A cycle with only in-flight calls has zero waiting backlog — the exact
    false-saturation case the P1 described (the old predicate would count 5)."""
    for active in ("calling", "initiated", "ringing", "in-progress", "answered"):
        _mk(db, status=active)
    db.commit()

    assert call_scheduler._waiting_depth(db) == 0
    # And the broad SCAN predicate still selects them all (reconciliation is
    # unchanged) — proving the two predicates legitimately diverge.
    scan_count = (
        db.query(sa.func.count(AgentCallTask.id))
        .filter(call_scheduler._eligible_predicate())
        .scalar()
    )
    assert scan_count == 5
