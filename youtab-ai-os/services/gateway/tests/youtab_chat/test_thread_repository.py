"""Cap 7.U.4 — ThreadRepository smoke matrix.

Per YOUTAB_TEST_FIXTURE_DECISION.md (operator-locked 2026-06-08):
explicit-param fixture creates the 3 ORM tables via
``model.__table__.create(bind=engine, checkfirst=True)``; **NO**
``Base.metadata.create_all``; **NO** ``autouse=True``. Pure-unit tests
in this repo (Cap 1 / Cap 2 / Cap 3) stay DB-free.

OWASP coverage:

* **A01 cross-tenant.** :func:`test_ct_cross_tenant_thread_returns_404`
  proves a request for another tenant's thread raises ThreadNotFound
  (mapped to 404 — never 403, never any code distinguishing
  "exists elsewhere" from "does not exist").
* **A03 injection.** Pydantic + SQLAlchemy parameterised queries; no
  raw SQL in the repo. No direct test needed; covered by other rows.
"""

from __future__ import annotations

import pytest
from app.db.database import SessionLocal, engine
from app.youtab_chat.orm import (
    YoutabChatLifecycleEvent,
    YoutabChatMessage,
    YoutabChatMessageFile,
    YoutabChatStreamEvent,
    YoutabChatThread,
)
from app.youtab_chat.repositories import ThreadNotFound, ThreadRepository


@pytest.fixture(scope="module")
def _ensure_youtab_chat_tables():
    """Create the 3 youtab_chat tables on the test engine.

    Operator-locked pattern per YOUTAB_TEST_FIXTURE_DECISION.md:
    explicit-param, NOT autouse; ``checkfirst=True`` for idempotence.
    """
    for model in (
        YoutabChatThread,
        YoutabChatStreamEvent,
        YoutabChatLifecycleEvent,
        YoutabChatMessage,
        YoutabChatMessageFile,
    ):
        model.__table__.create(bind=engine, checkfirst=True)
    yield


@pytest.fixture
def ct_db_session(_ensure_youtab_chat_tables):
    """Yield a transactional :class:`Session` and roll back on teardown.

    Each test starts with a clean slate — no row leaks between tests.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.rollback()
        db.close()


@pytest.fixture
def ct_thread_repo(ct_db_session) -> ThreadRepository:
    return ThreadRepository(ct_db_session)


# ---------------------------------------------------------------------------
# create_thread.
# ---------------------------------------------------------------------------


def test_ct_create_thread_returns_persisted_row(ct_thread_repo) -> None:
    thread = ct_thread_repo.create_thread(
        tenant_id="ct_tenant_thread_test", title="ct_thread_title"
    )
    assert thread.id is not None
    assert thread.tenant_id == "ct_tenant_thread_test"
    assert thread.title == "ct_thread_title"


def test_ct_create_thread_with_explicit_id_uses_supplied_id(
    ct_thread_repo,
) -> None:
    thread = ct_thread_repo.create_thread(
        tenant_id="ct_tenant_thread_test",
        thread_id="ct_explicit_thread_id",
    )
    assert thread.id == "ct_explicit_thread_id"


def test_ct_create_thread_with_null_title_is_allowed(ct_thread_repo) -> None:
    """Title is optional per ORM (``title = Column(String, nullable=True)``)."""
    thread = ct_thread_repo.create_thread(tenant_id="ct_tenant_thread_test")
    assert thread.title is None


# ---------------------------------------------------------------------------
# get_thread_or_404.
# ---------------------------------------------------------------------------


def test_ct_get_thread_returns_row_when_found(ct_thread_repo) -> None:
    created = ct_thread_repo.create_thread(tenant_id="ct_tenant_get", thread_id="ct_get_thread_1")
    fetched = ct_thread_repo.get_thread_or_404(
        tenant_id="ct_tenant_get", thread_id="ct_get_thread_1"
    )
    assert fetched.id == created.id
    assert fetched.tenant_id == created.tenant_id


def test_ct_get_thread_raises_thread_not_found_when_absent(ct_thread_repo) -> None:
    with pytest.raises(ThreadNotFound) as exc_info:
        ct_thread_repo.get_thread_or_404(tenant_id="ct_tenant_get", thread_id="ct_does_not_exist")
    assert exc_info.value.thread_id == "ct_does_not_exist"


def test_ct_cross_tenant_thread_returns_404_not_403(ct_thread_repo) -> None:
    """OWASP A01: another tenant's thread = 404, NEVER 403.

    The repository raises ThreadNotFound — the endpoint maps that to
    HTTP 404 — so the cross-tenant existence question never leaks.
    """
    ct_thread_repo.create_thread(tenant_id="ct_tenant_A", thread_id="ct_thread_owned_by_A")
    with pytest.raises(ThreadNotFound):
        ct_thread_repo.get_thread_or_404(
            tenant_id="ct_tenant_B",  # different tenant — must 404
            thread_id="ct_thread_owned_by_A",
        )


# ---------------------------------------------------------------------------
# list_threads_for_tenant.
# ---------------------------------------------------------------------------


def test_ct_list_threads_returns_only_requesting_tenants_threads(
    ct_thread_repo,
) -> None:
    ct_thread_repo.create_thread(tenant_id="ct_tenant_list_A", thread_id="ct_t_A1")
    ct_thread_repo.create_thread(tenant_id="ct_tenant_list_A", thread_id="ct_t_A2")
    ct_thread_repo.create_thread(tenant_id="ct_tenant_list_B", thread_id="ct_t_B1")
    a_threads = ct_thread_repo.list_threads_for_tenant(tenant_id="ct_tenant_list_A")
    a_ids = {t.id for t in a_threads}
    assert "ct_t_A1" in a_ids
    assert "ct_t_A2" in a_ids
    assert "ct_t_B1" not in a_ids


def test_ct_list_threads_orders_newest_first(ct_thread_repo) -> None:
    from datetime import UTC, datetime, timedelta

    # Explicit, distinct timestamps — NOT a wall-clock sleep. Under SQLite the
    # CURRENT_TIMESTAMP default has 1-second resolution, so a sub-second sleep
    # left both rows tied and the order flaky; pinning created_at removes the
    # timing dependency entirely.
    base = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    t1 = ct_thread_repo.create_thread(tenant_id="ct_tenant_order", thread_id="ct_t_order_1")
    t2 = ct_thread_repo.create_thread(tenant_id="ct_tenant_order", thread_id="ct_t_order_2")
    t1.created_at = base
    t2.created_at = base + timedelta(minutes=5)  # order_2 is genuinely newer
    ct_thread_repo._db.flush()

    threads = ct_thread_repo.list_threads_for_tenant(tenant_id="ct_tenant_order")
    assert [t.id for t in threads] == ["ct_t_order_2", "ct_t_order_1"]  # newest first


def test_ct_list_threads_deterministic_on_timestamp_tie(ct_thread_repo) -> None:
    """Same-instant ``created_at`` must still yield a STABLE, deterministic order.

    Regression guard for the flaky ordering: SQLite ``CURRENT_TIMESTAMP`` has
    1-second resolution, so threads created within the same second tie on
    ``created_at``. With only ``created_at.desc()`` the row order was
    engine-dependent and nondeterministic; the repository now breaks ties by
    ``id.desc()``. This proves ties resolve the same way every call — not by
    luck of a single run.
    """
    from datetime import UTC, datetime

    tie = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    ids = ["ct_t_tie_a", "ct_t_tie_c", "ct_t_tie_b"]  # deliberately unsorted
    for tid in ids:
        row = ct_thread_repo.create_thread(tenant_id="ct_tenant_tie", thread_id=tid)
        row.created_at = tie  # identical instant for every row
    ct_thread_repo._db.flush()

    expected = sorted(ids, reverse=True)  # id.desc(): c, b, a
    first = [t.id for t in ct_thread_repo.list_threads_for_tenant(tenant_id="ct_tenant_tie")]
    assert first == expected
    # Stable across repeated queries — true determinism, not a one-shot pass.
    for _ in range(5):
        again = [t.id for t in ct_thread_repo.list_threads_for_tenant(tenant_id="ct_tenant_tie")]
        assert again == first


def test_ct_list_threads_respects_limit(ct_thread_repo) -> None:
    for i in range(5):
        ct_thread_repo.create_thread(tenant_id="ct_tenant_limit", thread_id=f"ct_t_lim_{i}")
    threads = ct_thread_repo.list_threads_for_tenant(tenant_id="ct_tenant_limit", limit=3)
    assert len(threads) == 3


def test_ct_list_threads_respects_offset(ct_thread_repo) -> None:
    for i in range(5):
        ct_thread_repo.create_thread(tenant_id="ct_tenant_offset", thread_id=f"ct_t_off_{i}")
    threads = ct_thread_repo.list_threads_for_tenant(
        tenant_id="ct_tenant_offset", limit=10, offset=2
    )
    assert len(threads) == 3


def test_ct_list_threads_invalid_limit_raises_value_error(ct_thread_repo) -> None:
    with pytest.raises(ValueError):
        ct_thread_repo.list_threads_for_tenant(tenant_id="ct_tenant_x", limit=0)
    with pytest.raises(ValueError):
        ct_thread_repo.list_threads_for_tenant(tenant_id="ct_tenant_x", limit=201)


def test_ct_list_threads_invalid_offset_raises_value_error(ct_thread_repo) -> None:
    with pytest.raises(ValueError):
        ct_thread_repo.list_threads_for_tenant(tenant_id="ct_tenant_x", offset=-1)
