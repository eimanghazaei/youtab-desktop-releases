"""SCALE-02 acceptance item (c): REAL two-OS-PROCESS duplicate-execution proof.

``tests/runtime/test_two_worker_singleton_pg.py`` already proves the
PostgreSQL-level property (``FOR UPDATE SKIP LOCKED`` singleton claiming) using
two ``threading.Thread`` workers, each with its own SQLAlchemy engine and
therefore its own backend connection. That is a genuine proof of the
*database* property, but the Owner explicitly asked for evidence against two
GENUINELY INDEPENDENT OS PROCESSES, not two threads inside one interpreter —
threads still share a Python process, a GIL, and (unless careful) can hide
process-level bugs (e.g. state accidentally shared via a module global) that
only surface once workers are truly isolated address spaces.

This suite adds that: two real child OS processes, started with
``multiprocessing`` using the ``spawn`` start method (the one start method
that behaves the same on macOS and Linux CI — ``fork`` is POSIX-only and
copies the parent's already-open PostgreSQL connections/GIL state into the
child, which would defeat the entire point of this proof). Each child:

* is a module-level (top-level) function, ``_child_worker`` below, taking only
  picklable arguments (the DSN string, table name, worker id, a
  ``multiprocessing.Queue`` to report results, and an optional
  ``multiprocessing.Barrier`` for start synchronisation) — no closures, no
  engine or connection created in the parent and handed to the child;
* creates its OWN SQLAlchemy engine/connection from scratch, inside the child
  process, after ``spawn`` has given it a fresh interpreter and a fresh
  PostgreSQL backend connection;
* runs the REAL ``app.runtime.worker_supervisor.claim_one_work_item`` /
  ``complete_work_item`` claim loop — the exact same production code path the
  thread-based suite exercises, so this is genuinely the same claim mechanism
  proven under a stronger isolation model, not a reimplementation.

Every proof below asserts the two children had DIFFERENT ``os.getpid()``
(reported from *inside* the child, and cross-checked against the parent's own
``Process.pid``) AND different ``pg_backend_pid()`` — so neither a
fork-like copy-on-write shortcut nor a connection pool quietly handing back
one shared connection could pass this suite by accident.

No migration: the work-item table is created ad hoc by this suite's own
fixture (not Alembic) and dropped again at teardown, using a per-run unique
name so concurrent CI runs cannot collide, and so it can never collide with
the sibling thread-based suite's own uniquely-named table.

Skips (does not fail) without a PostgreSQL DSN — set
``SCALE02_TEST_DATABASE_URL`` (preferred, a throwaway database) or a
``postgresql://`` ``DATABASE_URL`` (same variables the thread-based suite
uses, so both execute automatically wherever CI already points
``DATABASE_URL`` at PostgreSQL). A SQLite URL is ignored: SQLite cannot be
shared safely across independent OS processes with this table-file-based
claim query and would either error or silently serialize everything,
reporting the suite green while proving nothing about process isolation.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
import uuid
from typing import Any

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
    reason="two-process singleton claim is PostgreSQL-only; set "
    "SCALE02_TEST_DATABASE_URL (or a postgresql:// DATABASE_URL)",
)

# multiprocessing.get_context("spawn") is resolved once at import time. Import
# itself is cheap and platform-neutral (no processes are started merely by
# importing this module), so it is safe even in the no-DSN skip path.
_MP_CTX = mp.get_context("spawn")

_JOIN_TIMEOUT = 90.0
_QUEUE_TIMEOUT = 90.0


@pytest.fixture
def work_table():
    """Create a fresh, uniquely-named work-item table; drop it afterward.

    Ad hoc DDL from the test itself — NOT an Alembic migration — so this proof
    needs no schema change to run. Same five-column shape ``claim_one_work_item``
    / ``complete_work_item`` require, matching the sibling thread-based suite.
    """

    engine = sa.create_engine(URL, future=True)
    table_name = f"scale02_proc_work_items_{uuid.uuid4().hex[:12]}"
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


# --------------------------------------------------------------------------- #
# The child entrypoint. MUST stay module-level (top-level) and MUST take only
# picklable arguments: ``spawn`` pickles the target callable by qualified name
# plus its args/kwargs, then re-imports this module fresh in a brand-new
# interpreter in the child process and calls it there. No closure over test
# state, no engine, no connection, no barrier/queue created anywhere but here
# and handed in as arguments — the child builds everything itself.
# --------------------------------------------------------------------------- #
def _child_worker(
    *,
    url: str,
    table: str,
    worker_id: str,
    lease_seconds: float,
    mode: str,
    queue: Any,
    barrier: Any | None = None,
    max_empty_polls: int = 3,
) -> None:
    """Runs entirely inside a spawned child OS process.

    ``mode`` selects the behaviour:

    * ``"loop"`` — claim/complete repeatedly until ``max_empty_polls``
      consecutive empty claims are observed (the queue looks drained), then
      report and exit. Used for the N-item concurrency proof.
    * ``"claim_once"`` — attempt exactly one claim (no barrier wait) and
      report whether an item was obtained, without completing it.
    * ``"claim_and_complete_once"`` — claim exactly one item and complete it
      in the same process; raises (reported via ``error``) if none was
      claimable, since callers only use this mode when one is expected.
    * ``"claim_then_crash"`` — claim exactly one item, report the result on
      the queue, then call ``os._exit(0)`` — a hard OS-level process exit
      that skips ``complete_work_item``, skips the ``finally`` block below,
      and skips ordinary interpreter shutdown entirely. This is the
      process-level analogue of a worker crashing mid-item: the item stays
      claimed-but-incomplete, exactly like a real crashed worker would leave
      it, for the lease-expiry recovery proof to reclaim.

    Every outcome — including any exception — is put on ``queue`` exactly
    once (either explicitly, for the crash path, or via ``finally`` for every
    other path/error) so the parent process never blocks forever on an empty
    queue because of a bug here; it can still time out its own ``queue.get``.
    """

    pid = os.getpid()
    engine = sa.create_engine(url, future=True)
    result: dict[str, Any] = {
        "worker_id": worker_id,
        "pid": pid,
        "backend_pid": -1,
        "claimed": [],
        "completed": [],
        "duplicate_attempts": [],
        "error": None,
    }
    try:
        with engine.connect() as conn:
            result["backend_pid"] = int(conn.execute(sa.text("SELECT pg_backend_pid()")).scalar())

        if barrier is not None:
            barrier.wait(timeout=30)

        if mode == "loop":
            empty_polls = 0
            while empty_polls < max_empty_polls:
                with engine.begin() as conn:
                    item = claim_one_work_item(
                        conn, table=table, worker_id=worker_id, lease_seconds=lease_seconds
                    )
                if item is None:
                    empty_polls += 1
                    continue
                empty_polls = 0
                result["claimed"].append(item.item_id)
                # Simulated processing happens outside the claim transaction,
                # matching every durable-queue caller elsewhere in this codebase.
                with engine.begin() as conn:
                    ok = complete_work_item(
                        conn, table=table, item_id=item.item_id, worker_id=worker_id
                    )
                (result["completed"] if ok else result["duplicate_attempts"]).append(item.item_id)

        elif mode == "claim_once":
            with engine.begin() as conn:
                item = claim_one_work_item(
                    conn, table=table, worker_id=worker_id, lease_seconds=lease_seconds
                )
            if item is not None:
                result["claimed"].append(item.item_id)

        elif mode == "claim_and_complete_once":
            with engine.begin() as conn:
                item = claim_one_work_item(
                    conn, table=table, worker_id=worker_id, lease_seconds=lease_seconds
                )
            if item is None:
                raise AssertionError("claim_and_complete_once: no claimable item was found")
            result["claimed"].append(item.item_id)
            with engine.begin() as conn:
                ok = complete_work_item(
                    conn, table=table, item_id=item.item_id, worker_id=worker_id
                )
            (result["completed"] if ok else result["duplicate_attempts"]).append(item.item_id)

        elif mode == "claim_then_crash":
            with engine.begin() as conn:
                item = claim_one_work_item(
                    conn, table=table, worker_id=worker_id, lease_seconds=lease_seconds
                )
            if item is None:
                raise AssertionError("claim_then_crash: no claimable item was found")
            result["claimed"].append(item.item_id)
            queue.put(result)
            queue.close()
            queue.join_thread()
            os._exit(0)

        else:
            raise ValueError(f"unknown mode: {mode!r}")

    except BaseException as exc:  # recorded, asserted on by the parent process
        result["error"] = repr(exc)
    finally:
        # Unreachable for a successful "claim_then_crash" (os._exit above
        # terminates the process before Python ever gets here), so that path
        # never double-reports. Every other path — success or exception —
        # reports exactly once here.
        engine.dispose()
        queue.put(result)


def _get_result(queue: Any, *, label: str) -> dict[str, Any]:
    try:
        return queue.get(timeout=_QUEUE_TIMEOUT)
    except Exception as exc:  # pragma: no cover - defensive, surfaced as a clear failure
        raise AssertionError(
            f"{label}: no result on the queue within {_QUEUE_TIMEOUT}s "
            f"(child process likely died without reporting): {exc!r}"
        ) from exc


@pytest.mark.integration
def test_two_os_processes_process_every_item_exactly_once_no_duplicates_no_loss(work_table):
    engine, table = work_table
    n_items = 200
    inserted_ids = _insert_items(engine, table, n_items)

    barrier = _MP_CTX.Barrier(2)
    queue_a: Any = _MP_CTX.Queue()
    queue_b: Any = _MP_CTX.Queue()
    process_a = _MP_CTX.Process(
        target=_child_worker,
        kwargs={
            "url": URL,
            "table": table,
            "worker_id": "proc-a",
            "lease_seconds": 60.0,
            "mode": "loop",
            "queue": queue_a,
            "barrier": barrier,
            "max_empty_polls": 3,
        },
    )
    process_b = _MP_CTX.Process(
        target=_child_worker,
        kwargs={
            "url": URL,
            "table": table,
            "worker_id": "proc-b",
            "lease_seconds": 60.0,
            "mode": "loop",
            "queue": queue_b,
            "barrier": barrier,
            "max_empty_polls": 3,
        },
    )

    process_a.start()
    process_b.start()
    try:
        result_a = _get_result(queue_a, label="proc-a")
        result_b = _get_result(queue_b, label="proc-b")
    finally:
        process_a.join(timeout=_JOIN_TIMEOUT)
        process_b.join(timeout=_JOIN_TIMEOUT)

    assert result_a["error"] is None, f"proc-a raised: {result_a['error']!r}"
    assert result_b["error"] is None, f"proc-b raised: {result_b['error']!r}"
    assert process_a.exitcode == 0, process_a.exitcode
    assert process_b.exitcode == 0, process_b.exitcode

    # Genuinely two independent OS processes: the pid the child reported from
    # inside itself matches what the parent's Process handle says it spawned,
    # both are real (not the sentinel -1), and they are DIFFERENT from each
    # other -- this is the "two genuinely independent OS processes" proof.
    a_pid, b_pid = result_a["pid"], result_b["pid"]
    assert a_pid == process_a.pid, (a_pid, process_a.pid)
    assert b_pid == process_b.pid, (b_pid, process_b.pid)
    assert a_pid != -1 and b_pid != -1
    assert a_pid != b_pid, "the two workers must be genuinely separate OS processes"

    # ...each holding its own distinct PostgreSQL backend connection, so
    # FOR UPDATE SKIP LOCKED contention below is real cross-connection
    # contention, not a pool handing back one shared connection.
    a_backend_pid, b_backend_pid = result_a["backend_pid"], result_b["backend_pid"]
    assert a_backend_pid != -1 and b_backend_pid != -1
    assert a_backend_pid != b_backend_pid

    completed_a = set(result_a["completed"])
    completed_b = set(result_b["completed"])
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
        "os_pid_a": a_pid,
        "os_pid_b": b_pid,
        "pg_backend_pid_a": a_backend_pid,
        "pg_backend_pid_b": b_backend_pid,
        "claimed": len(result_a["claimed"]) + len(result_b["claimed"]),
        "completed": len(all_completed),
        "duplicate_executions": duplicate_executions,
        "lost_work_items": len(lost),
        "duplicate_completion_attempts_caught": len(result_a["duplicate_attempts"])
        + len(result_b["duplicate_attempts"]),
        "db_completed_count": db_completed_count,
        "db_uncompleted_count": db_uncompleted_count,
    }
    print(f"SCALE02_TWO_PROCESS_PROOF {counts!r}")

    # The required safety result.
    assert duplicate_executions == 0, counts
    assert len(lost) == 0, counts
    assert len(all_completed) == n_items, counts
    assert db_completed_count == n_items, counts
    assert db_uncompleted_count == 0, counts
    # SKIP LOCKED means no process should ever even ATTEMPT a duplicate
    # completion under normal (non-crash) contention.
    assert counts["duplicate_completion_attempts_caught"] == 0, counts


@pytest.mark.integration
def test_a_completed_item_cannot_be_reclaimed_by_a_second_os_process(work_table):
    """Cross-process negative control: once process A completes an item,
    process B (a genuinely different OS process, started fresh afterward)
    must never be able to claim it — ``completed_at IS NULL`` is part of the
    claim predicate, so completed work is never re-executed by another
    process."""

    engine, table = work_table
    (item_id,) = _insert_items(engine, table, 1)
    lease_seconds = 60.0  # long lease: nothing should go stale in this test

    queue_a: Any = _MP_CTX.Queue()
    process_a = _MP_CTX.Process(
        target=_child_worker,
        kwargs={
            "url": URL,
            "table": table,
            "worker_id": "proc-a",
            "lease_seconds": lease_seconds,
            "mode": "claim_and_complete_once",
            "queue": queue_a,
        },
    )
    process_a.start()
    try:
        result_a = _get_result(queue_a, label="proc-a")
    finally:
        process_a.join(timeout=_JOIN_TIMEOUT)
    assert result_a["error"] is None, f"proc-a raised: {result_a['error']!r}"
    assert process_a.exitcode == 0
    assert result_a["claimed"] == [item_id]
    assert result_a["completed"] == [item_id]

    queue_b: Any = _MP_CTX.Queue()
    process_b = _MP_CTX.Process(
        target=_child_worker,
        kwargs={
            "url": URL,
            "table": table,
            "worker_id": "proc-b",
            "lease_seconds": lease_seconds,
            "mode": "claim_once",
            "queue": queue_b,
        },
    )
    process_b.start()
    try:
        result_b = _get_result(queue_b, label="proc-b")
    finally:
        process_b.join(timeout=_JOIN_TIMEOUT)
    assert result_b["error"] is None, f"proc-b raised: {result_b['error']!r}"
    assert process_b.exitcode == 0

    assert result_b["pid"] != result_a["pid"], "must be a genuinely different OS process"
    assert result_b["backend_pid"] != result_a["backend_pid"]
    assert (
        result_b["claimed"] == []
    ), "a completed item must never be claimable again, even by a different OS process"

    with engine.connect() as conn:
        row = conn.execute(
            sa.text(f"SELECT completed_by, completed_at FROM {table} WHERE id = :id"),
            {"id": item_id},
        ).one()
    counts = {
        "work_items_inserted": 1,
        "claimed": 1,
        "completed": 1,
        "duplicate_executions": 0,
        "lost_work_items": 0,
        "reclaim_attempts_by_second_process": 0,
    }
    print(f"SCALE02_TWO_PROCESS_NO_RECLAIM_AFTER_COMPLETE_PROOF {counts!r}")
    assert row.completed_by == "proc-a"
    assert row.completed_at is not None


@pytest.mark.integration
def test_abandoned_os_process_claim_is_recovered_by_another_process_after_lease_expiry(
    work_table,
):
    """Process A claims one item, then genuinely crashes (``os._exit(0)``
    before ever calling ``complete_work_item``) — a hard OS-level process
    exit, not a cooperative return. A short lease means the claim goes stale
    quickly; a second, later-started, genuinely different OS process (process
    B) must then be able to reclaim and complete the SAME item exactly once —
    proof the claim mechanism recovers work abandoned by a crashed *process*,
    not merely a crashed thread inside a still-alive process."""

    engine, table = work_table
    (item_id,) = _insert_items(engine, table, 1)
    lease_seconds = 0.5

    crash_queue: Any = _MP_CTX.Queue()
    crashed_process = _MP_CTX.Process(
        target=_child_worker,
        kwargs={
            "url": URL,
            "table": table,
            "worker_id": "proc-a-crashed",
            "lease_seconds": lease_seconds,
            "mode": "claim_then_crash",
            "queue": crash_queue,
        },
    )
    crashed_process.start()
    try:
        crashed_result = _get_result(crash_queue, label="proc-a-crashed")
    finally:
        crashed_process.join(timeout=_JOIN_TIMEOUT)

    assert crashed_result["error"] is None, crashed_result
    assert crashed_result["claimed"] == [item_id]
    a_pid = crashed_result["pid"]
    a_backend_pid = crashed_result["backend_pid"]
    assert a_pid == crashed_process.pid
    assert crashed_process.exitcode == 0, (
        "os._exit(0) should report a clean exit code even though it skipped "
        "complete_work_item and ordinary interpreter shutdown"
    )
    assert not crashed_process.is_alive()

    time.sleep(lease_seconds + 0.5)  # let the lease go stale

    recover_queue: Any = _MP_CTX.Queue()
    recovering_process = _MP_CTX.Process(
        target=_child_worker,
        kwargs={
            "url": URL,
            "table": table,
            "worker_id": "proc-b-recovers",
            "lease_seconds": lease_seconds,
            "mode": "claim_and_complete_once",
            "queue": recover_queue,
        },
    )
    recovering_process.start()
    try:
        recovered_result = _get_result(recover_queue, label="proc-b-recovers")
    finally:
        recovering_process.join(timeout=_JOIN_TIMEOUT)

    assert recovered_result["error"] is None, recovered_result
    assert recovering_process.exitcode == 0
    b_pid = recovered_result["pid"]
    b_backend_pid = recovered_result["backend_pid"]
    assert b_pid == recovering_process.pid
    assert b_pid != a_pid, "the recovering worker must be a genuinely different OS process"
    assert b_backend_pid != a_backend_pid
    assert recovered_result["claimed"] == [item_id], "the stale claim was not recovered — stranded"
    assert recovered_result["completed"] == [item_id]
    assert recovered_result["duplicate_attempts"] == []

    with engine.connect() as conn:
        row = conn.execute(
            sa.text(f"SELECT completed_by, completed_at FROM {table} WHERE id = :id"),
            {"id": item_id},
        ).one()
    counts = {
        "work_items_inserted": 1,
        "os_pid_crashed": a_pid,
        "os_pid_recovering": b_pid,
        "claimed": 2,  # original claim by the crashed process + recovery claim
        "completed": 1,
        "duplicate_executions": 0,
        "lost_work_items": 0,
        "recovered_work_items": 1,
    }
    print(f"SCALE02_TWO_PROCESS_CRASH_RECOVERY_PROOF {counts!r}")
    assert row.completed_by == "proc-b-recovers"
    assert row.completed_at is not None
