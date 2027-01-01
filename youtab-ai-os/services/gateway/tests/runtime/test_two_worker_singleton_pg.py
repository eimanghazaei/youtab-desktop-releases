"""SCALE-02 acceptance item (c): REAL two-worker duplicate-execution proof.

This is the executable evidence that ``claim_one_work_item`` /
``complete_work_item`` (app.runtime.worker_supervisor) give two independent
PostgreSQL connections a genuine singleton claim over a shared pool of work —
no item processed twice, none lost — and that a worker which claims an item
and then crashes before completing it does not permanently strand that item
(lease-based crash recovery).

Everything load-bearing here is a property of PostgreSQL, not of the Python:
``FOR UPDATE SKIP LOCKED`` is only meaningful across genuinely distinct
backend connections, so each "worker" gets its OWN SQLAlchemy engine (own
pool, own connection, own PostgreSQL backend process) and every proof asserts
the workers really were distinct backends (``pg_backend_pid()``) — mirroring
the existing convention in
``services/gateway/tests/scale04/test_shared_enforcement_crossreplica_pg.py``,
so a connection pool that quietly handed back one shared connection cannot
pass. A ``threading.Barrier`` releases both workers onto the same contended
pool of rows at the same instant to maximise overlap.

No migration: the work-item table is created ad hoc by this suite's own
fixture (not Alembic) and dropped again at teardown, using a per-run unique
name so concurrent CI runs cannot collide.

Skips (does not fail) without a PostgreSQL DSN — set
``SCALE02_TEST_DATABASE_URL`` (preferred, a throwaway database) or a
``postgresql://`` ``DATABASE_URL``. A SQLite URL is ignored: SQLite would
serialize every "worker" onto one in-process connection and report the suite
green while proving nothing about cross-connection singleton claiming.
"""

from __future__ import annotations

import os
import threading
import uuid
from dataclasses import dataclass, field

import pytest
import sqlalchemy as sa
from app.runtime.worker_supervisor import claim_one_work_item, complete_work_item


def _resolve_url() -> str:
    dedicated = os.environ.get("SCALE02_TEST_DATABASE_URL", "")
    if dedicated:
        return dedicated
    fallback = os.environ.get("DATABASE_URL", "")
    return fallback if fallback.startswith("postgresql") else ""


URL = _resolve_url()

pytestmark = pytest.mark.skipif(
    not URL.startswith("postgresql"),
    reason="two-worker singleton claim is PostgreSQL-only; set "
    "SCALE02_TEST_DATABASE_URL (or a postgresql:// DATABASE_URL)",
)


@pytest.fixture
def work_table():
    """Create a fresh, uniquely-named work-item table; drop it afterward.

    Ad hoc DDL from the test itself — NOT an Alembic migration — so this
    proof needs no schema change to run. The table shape matches the contract
    documented on ``claim_one_work_item``.
    """

    engine = sa.create_engine(URL, future=True)
    table_name = f"scale02_work_items_{uuid.uuid4().hex[:12]}"
    with engine.begin() as conn:
        conn.execute(
            sa.text(
                f"""
                CREATE TABLE {table_name} (
                    id SERIAL PRIMARY KEY,
                    payload TEXT,
                    claimed_by TEXT,
                    claimed_at TIMESTAMPTZ,
                    completed_by TEXT,
                    completed_at TIMESTAMPTZ
                )
                """
            )
        )
    try:
        yield engine, table_name
    finally:
        with engine.begin() as conn:
            conn.execute(sa.text(f"DROP TABLE IF EXISTS {table_name}"))
        engine.dispose()


def _insert_items(engine: sa.Engine, table: str, count: int) -> list[int]:
    with engine.begin() as conn:
        rows = conn.execute(
            sa.text(
                f"INSERT INTO {table} (payload) SELECT 'item-' || g FROM generate_series(1, :n) g RETURNING id"
            ),
            {"n": count},
        ).all()
    return [r.id for r in rows]


def _backend_pid(conn) -> int:
    return int(conn.execute(sa.text("SELECT pg_backend_pid()")).scalar())


@dataclass
class WorkerReport:
    worker_id: str
    backend_pid: int = -1
    claimed: list[int] = field(default_factory=list)
    completed: list[int] = field(default_factory=list)
    duplicate_attempts: list[int] = field(default_factory=list)
    error: BaseException | None = None


def _run_claim_loop(
    *,
    url: str,
    table: str,
    worker_id: str,
    report: WorkerReport,
    barrier: threading.Barrier,
    lease_seconds: float,
    max_empty_polls: int = 3,
) -> None:
    """One independent worker: its own engine/pool/connection/backend process.

    Loops claim -> (simulated processing) -> complete until it observes
    ``max_empty_polls`` consecutive empty claims (the queue looks drained),
    then exits. Every outcome (claim, completion, or a caught duplicate
    completion attempt) is recorded on ``report`` for the test to assert on.
    """

    engine = sa.create_engine(url, future=True)
    try:
        with engine.connect() as conn:
            report.backend_pid = _backend_pid(conn)
        barrier.wait(timeout=30)
        empty_polls = 0
        while empty_polls < max_empty_polls:
            with engine.begin() as conn:
                claimed = claim_one_work_item(
                    conn, table=table, worker_id=worker_id, lease_seconds=lease_seconds
                )
            if claimed is None:
                empty_polls += 1
                continue
            empty_polls = 0
            report.claimed.append(claimed.item_id)
            # Simulated processing work happens OUTSIDE the claim transaction,
            # exactly like the durable queues elsewhere in this codebase.
            with engine.begin() as conn:
                ok = complete_work_item(
                    conn, table=table, item_id=claimed.item_id, worker_id=worker_id
                )
            if ok:
                report.completed.append(claimed.item_id)
            else:
                report.duplicate_attempts.append(claimed.item_id)
    except BaseException as exc:  # recorded, asserted on by the caller
        report.error = exc
    finally:
        engine.dispose()


@pytest.mark.integration
def test_two_workers_process_every_item_exactly_once_no_duplicates_no_loss(work_table):
    engine, table = work_table
    n_items = 200
    inserted_ids = _insert_items(engine, table, n_items)

    barrier = threading.Barrier(2)
    report_a = WorkerReport(worker_id="worker-a")
    report_b = WorkerReport(worker_id="worker-b")
    threads = [
        threading.Thread(
            target=_run_claim_loop,
            kwargs={
                "url": URL,
                "table": table,
                "worker_id": "worker-a",
                "report": report_a,
                "barrier": barrier,
                "lease_seconds": 60.0,
            },
        ),
        threading.Thread(
            target=_run_claim_loop,
            kwargs={
                "url": URL,
                "table": table,
                "worker_id": "worker-b",
                "report": report_b,
                "barrier": barrier,
                "lease_seconds": 60.0,
            },
        ),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)

    assert report_a.error is None, f"worker-a raised: {report_a.error!r}"
    assert report_b.error is None, f"worker-b raised: {report_b.error!r}"
    # Distinct PostgreSQL backend processes -> genuinely two independent
    # connections contending, not one pool handing back the same connection.
    assert report_a.backend_pid != -1 and report_b.backend_pid != -1
    assert report_a.backend_pid != report_b.backend_pid

    completed_a = set(report_a.completed)
    completed_b = set(report_b.completed)
    duplicate_executions = len(completed_a & completed_b)
    all_completed = completed_a | completed_b
    lost = set(inserted_ids) - all_completed
    with engine.connect() as conn:
        db_completed_count = conn.execute(
            sa.text(f"SELECT COUNT(*) FROM {table} WHERE completed_at IS NOT NULL")
        ).scalar()
        db_uncompleted_count = conn.execute(
            sa.text(f"SELECT COUNT(*) FROM {table} WHERE completed_at IS NULL")
        ).scalar()

    counts = {
        "work_items_inserted": n_items,
        "claimed": len(report_a.claimed) + len(report_b.claimed),
        "completed": len(all_completed),
        "duplicate_executions": duplicate_executions,
        "lost_work_items": len(lost),
        "recovered_work_items": 0,  # no crash in this scenario
        "duplicate_completion_attempts_caught": len(report_a.duplicate_attempts)
        + len(report_b.duplicate_attempts),
        "db_completed_count": db_completed_count,
        "db_uncompleted_count": db_uncompleted_count,
    }
    print(f"SCALE02_TWO_WORKER_PROOF {counts!r}")

    # The required safety result.
    assert duplicate_executions == 0, counts
    assert len(lost) == 0, counts
    assert len(all_completed) == n_items, counts
    assert db_completed_count == n_items, counts
    assert db_uncompleted_count == 0, counts
    # SKIP LOCKED means no worker should ever even ATTEMPT a duplicate
    # completion under normal (non-crash) contention — the claim already
    # made the rows disjoint, so this is expected to be zero too.
    assert counts["duplicate_completion_attempts_caught"] == 0, counts


@pytest.mark.integration
def test_crashed_worker_claim_is_recovered_by_the_other_worker_after_lease_expiry(work_table):
    """Worker A claims one item, then "crashes" (exits without completing).

    A short lease means the claim goes stale quickly; worker B must then be
    able to reclaim and complete the SAME item exactly once — proof the claim
    mechanism recovers abandoned work rather than losing it, and that the
    eventual completion is not also a duplicate (worker A never completes it,
    having crashed).
    """

    engine, table = work_table
    (item_id,) = _insert_items(engine, table, 1)
    lease_seconds = 0.5

    # Worker A "crashes" after claiming: claim, then simply stop (own engine,
    # own connection — a real, separate backend that goes away).
    crashed_engine = sa.create_engine(URL, future=True)
    with crashed_engine.connect() as conn:
        a_pid = _backend_pid(conn)
    with crashed_engine.begin() as conn:
        claimed = claim_one_work_item(
            conn, table=table, worker_id="worker-a-crashed", lease_seconds=lease_seconds
        )
    assert claimed is not None
    assert claimed.item_id == item_id
    crashed_engine.dispose()  # the crash: connection gone, item never completed

    import time

    time.sleep(lease_seconds + 0.5)  # let the lease go stale

    recovering_engine = sa.create_engine(URL, future=True)
    try:
        with recovering_engine.connect() as conn:
            b_pid = _backend_pid(conn)
        assert b_pid != a_pid
        with recovering_engine.begin() as conn:
            reclaimed = claim_one_work_item(
                conn, table=table, worker_id="worker-b-recovers", lease_seconds=lease_seconds
            )
        assert reclaimed is not None, "the stale claim was not recovered — item is stranded"
        assert reclaimed.item_id == item_id
        with recovering_engine.begin() as conn:
            ok = complete_work_item(
                conn, table=table, item_id=item_id, worker_id="worker-b-recovers"
            )
        assert ok is True

        with recovering_engine.connect() as conn:
            row = conn.execute(
                sa.text(f"SELECT completed_by, completed_at FROM {table} WHERE id = :id"),
                {"id": item_id},
            ).one()
        counts = {
            "work_items_inserted": 1,
            "claimed": 2,  # original claim by A + recovery claim by B
            "completed": 1,
            "duplicate_executions": 0,
            "lost_work_items": 0,
            "recovered_work_items": 1,
        }
        print(f"SCALE02_CRASH_RECOVERY_PROOF {counts!r}")
        assert row.completed_by == "worker-b-recovers"
        assert row.completed_at is not None
    finally:
        recovering_engine.dispose()


@pytest.mark.integration
def test_recovery_does_not_produce_a_duplicate_if_the_original_worker_had_completed(work_table):
    """Negative control: an item completed BEFORE the lease expires must never
    be reclaimed — ``completed_at IS NULL`` is part of the claim predicate, so
    a slow-but-alive worker's completed work is never re-executed."""

    engine, table = work_table
    (item_id,) = _insert_items(engine, table, 1)
    lease_seconds = 60.0  # long lease; nothing should go stale in this test

    with engine.begin() as conn:
        claimed = claim_one_work_item(
            conn, table=table, worker_id="worker-a", lease_seconds=lease_seconds
        )
    assert claimed is not None
    with engine.begin() as conn:
        assert complete_work_item(conn, table=table, item_id=item_id, worker_id="worker-a") is True

    with engine.begin() as conn:
        second_claim = claim_one_work_item(
            conn, table=table, worker_id="worker-b", lease_seconds=lease_seconds
        )
    assert second_claim is None, "a completed item must never be claimable again"
