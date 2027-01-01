"""Cap 7.U.4 — concurrent-insert probe for the row-lock race mitigation.

Operator-locked Q1 (a) + Q5 (a): row-lock via ``SELECT FOR UPDATE`` on
the parent thread. Default CI probe is N=10 concurrent inserts on the
same thread; the stronger N=20 x 5 probe is marked ``@pytest.mark.stress``
for daily/nightly runs only.

Defensive note on SQLite: the test backend may be SQLite (per the
existing test infra). SQLite serializes writes at the file level,
which inadvertently passes the probe even without an explicit row
lock — the real proof of the mitigation runs against Postgres in
production. The probe's value here is to catch the OPPOSITE failure
mode: a regression that introduces a race-unsafe shape but ALSO
serializes accidentally would not be caught here. The
production-Postgres race smoke is the operator-side promotion path.

What the probe asserts:

1. **No row loss.** N threads each append; final history length = N.
2. **No sequence duplicates.** ``UNIQUE (thread_id, sequence)`` would
   raise IntegrityError if any insert collided; the test would fail.
3. **Sequences are 0..N-1.** Confirms monotonic assignment under
   contention.
"""

from __future__ import annotations

import threading
import uuid

import pytest
from app.db.database import SessionLocal, engine
from app.youtab_chat.orm import (
    YoutabChatLifecycleEvent,
    YoutabChatMessage,
    YoutabChatMessageFile,
    YoutabChatStreamEvent,
    YoutabChatThread,
)
from app.youtab_chat.repositories import MessageRepository, ThreadRepository

# ---------------------------------------------------------------------------
# Dialect gating (operator-locked 2026-06-10, Option A).
#
# The race-mitigation tests SEMANTICALLY validate PostgreSQL row-level
# locking via ``SELECT ... FOR UPDATE`` on the parent thread. SQLite has
# no row-level locking: it serializes the entire database at the
# rollback-journal / WAL layer, and SQLAlchemy's SQLite dialect silently
# ignores the ``FOR UPDATE`` clause. Concurrent INSERTs therefore surface
# as ``sqlite3.IntegrityError`` on the UNIQUE index safety net rather
# than serializing per-thread.
#
# Forcing SQLite to pass would be testing the wrong thing — the lock
# mechanism literally does not exist there. CI runs against PostgreSQL
# where this test MUST pass. ``skipif`` is structurally honest: the skip
# reason renders in pytest output, so a Postgres CI job that
# accidentally connects to SQLite would show the skip in the log rather
# than silently false-pass.
# ---------------------------------------------------------------------------


_IS_POSTGRES: bool = engine.dialect.name == "postgresql"
_SKIP_REASON: str = (
    "row-lock semantics (.with_for_update()) are PostgreSQL-only; "
    "SQLite has no row-level locking — it serializes the entire DB "
    "and surfaces IntegrityError on the UNIQUE index safety net "
    "instead. CI runs against PostgreSQL where this test MUST pass."
)


@pytest.fixture(scope="module")
def _ensure_youtab_chat_tables():
    for model in (
        YoutabChatThread,
        YoutabChatStreamEvent,
        YoutabChatLifecycleEvent,
        YoutabChatMessage,
        YoutabChatMessageFile,
    ):
        model.__table__.create(bind=engine, checkfirst=True)
    yield


def _ct_hermetic_thread_id(label: str) -> str:
    """Return a unique thread id per pytest invocation.

    Race tests ``db.commit()`` so the rows persist across the test
    process. A fixed id (e.g. ``"ct_thread_race_n10"``) collides on the
    second pytest run via the composite
    ``UNIQUE (id, tenant_id)`` constraint. The uuid suffix makes each
    invocation hermetic without giving up the ability to grep logs for
    the test label."""
    return f"ct_thread_race_{label}_{uuid.uuid4().hex[:12]}"


def _worker(*, tenant_id: str, thread_id: str, content: str, results: list) -> None:
    """Per-thread append worker — opens its own session."""
    db = SessionLocal()
    try:
        repo = MessageRepository(db)
        try:
            msg = repo.append_user_message(
                tenant_id=tenant_id, thread_id=thread_id, content=content
            )
            db.commit()
            results.append(("ok", msg.sequence))
        except Exception as exc:
            db.rollback()
            results.append(("err", type(exc).__name__))
    finally:
        db.close()


def _spawn_and_await(
    *,
    n_threads: int,
    inserts_per_thread: int,
    tenant_id: str,
    thread_id: str,
) -> list:
    """Spawn workers, collect per-thread results."""
    results: list = []
    lock = threading.Lock()

    def safe_append(_results, idx) -> None:
        local: list = []
        for k in range(inserts_per_thread):
            _worker(
                tenant_id=tenant_id,
                thread_id=thread_id,
                content=f"ct_msg_t{idx}_k{k}",
                results=local,
            )
        with lock:
            _results.extend(local)

    threads = [threading.Thread(target=safe_append, args=(results, i)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


# ---------------------------------------------------------------------------
# Default CI probe — N=10 concurrent inserts (Q5 (a)).
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _IS_POSTGRES, reason=_SKIP_REASON)
def test_ct_concurrent_insert_n10_no_loss_no_duplicate(
    _ensure_youtab_chat_tables,
) -> None:
    """10 threads x 1 insert = 10 messages, sequences 0..9, no errors.

    PostgreSQL-only: row-lock semantics. Skipped on SQLite."""
    thread_id = _ct_hermetic_thread_id("n10")
    # Bootstrap: one thread to receive all concurrent inserts.
    db = SessionLocal()
    try:
        ThreadRepository(db).create_thread(
            tenant_id="ct_tenant_race_n10",
            thread_id=thread_id,
        )
        db.commit()
    finally:
        db.close()

    results = _spawn_and_await(
        n_threads=10,
        inserts_per_thread=1,
        tenant_id="ct_tenant_race_n10",
        thread_id=thread_id,
    )

    statuses = [r[0] for r in results]
    sequences = sorted(r[1] for r in results if r[0] == "ok")

    assert statuses.count("err") == 0, f"errors surfaced: {results!r}"
    assert len(sequences) == 10, f"expected 10 rows, got {len(sequences)}"
    assert sequences == list(range(10)), f"sequence gap or duplicate: {sequences!r}"


@pytest.mark.skipif(not _IS_POSTGRES, reason=_SKIP_REASON)
def test_ct_concurrent_insert_n10_history_load_after_returns_all(
    _ensure_youtab_chat_tables,
) -> None:
    """After the concurrent burst, load_thread_history sees every row.

    PostgreSQL-only: row-lock semantics. Skipped on SQLite."""
    thread_id = _ct_hermetic_thread_id("load")
    db = SessionLocal()
    try:
        ThreadRepository(db).create_thread(
            tenant_id="ct_tenant_race_load",
            thread_id=thread_id,
        )
        db.commit()
    finally:
        db.close()

    _spawn_and_await(
        n_threads=10,
        inserts_per_thread=1,
        tenant_id="ct_tenant_race_load",
        thread_id=thread_id,
    )

    db = SessionLocal()
    try:
        history = MessageRepository(db).load_thread_history(
            tenant_id="ct_tenant_race_load",
            thread_id=thread_id,
        )
    finally:
        db.close()

    assert len(history) == 10
    assert [m.sequence for m in history] == list(range(10))


# ---------------------------------------------------------------------------
# Stress probe — N=20 x 5 inserts = 100 total. Daily/nightly run only.
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _IS_POSTGRES, reason=_SKIP_REASON)
@pytest.mark.stress
def test_ct_concurrent_insert_n20_x5_no_loss_no_duplicate(
    _ensure_youtab_chat_tables,
) -> None:
    """20 threads x 5 inserts = 100 messages, sequences 0..99.

    Marked ``@pytest.mark.stress`` per operator Q5 (a) addendum —
    runs on the daily/nightly job, not default CI. PostgreSQL-only:
    row-lock semantics. Skipped on SQLite.
    """
    thread_id = _ct_hermetic_thread_id("stress")
    db = SessionLocal()
    try:
        ThreadRepository(db).create_thread(
            tenant_id="ct_tenant_race_stress",
            thread_id=thread_id,
        )
        db.commit()
    finally:
        db.close()

    results = _spawn_and_await(
        n_threads=20,
        inserts_per_thread=5,
        tenant_id="ct_tenant_race_stress",
        thread_id=thread_id,
    )

    statuses = [r[0] for r in results]
    sequences = sorted(r[1] for r in results if r[0] == "ok")

    assert statuses.count("err") == 0, f"errors surfaced: {results[:20]!r}..."
    assert len(sequences) == 100
    assert sequences == list(range(100))
