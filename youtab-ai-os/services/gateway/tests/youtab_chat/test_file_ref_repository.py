"""Cap 7.U.4 — FileRefRepository three-way validation smoke matrix.

Closes the ``TODO(7.U.4)`` markers from Cap 1
(``app/youtab_chat/schemas.py:155-163``).

OWASP coverage:

* **A01 cross-tenant.** Tenant A cannot reference tenant B's file
  even if it knows the ``file_id`` value
  (:func:`test_ct_wrong_tenant_file_ref_collapses_to_not_found`).
* **A01 cross-thread.** A file attached to thread X cannot be
  referenced from thread Y
  (:func:`test_ct_wrong_thread_file_ref_is_rejected`).
* **A09 information leak.** Per operator OWASP A01 (2026-06-10) the
  repository COLLAPSES "row does not exist" and "row exists in
  another tenant" into a single ``kind="not_found"`` outcome — the
  lookup filters by ``tenant_id`` at the SQL boundary so the
  cross-tenant existence question never leaks. ``"wrong_thread"``
  remains distinct (same-tenant, caller already knows the data).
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
from app.youtab_chat.repositories import (
    FileRefNotValid,
    FileRefRepository,
    MessageRepository,
    ThreadRepository,
)
from app.youtab_chat.schemas import FileRef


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


@pytest.fixture
def ct_db_session(_ensure_youtab_chat_tables):
    db = SessionLocal()
    try:
        yield db
    finally:
        db.rollback()
        db.close()


@pytest.fixture
def ct_seeded_file_refs(ct_db_session) -> dict:
    """Seed two tenants' worth of threads + messages + file rows.

    Returns a dict carrying the ids the tests assert against.
    """
    thread_repo = ThreadRepository(ct_db_session)
    message_repo = MessageRepository(ct_db_session)

    # Tenant A — thread + message + file (the "owned" reference).
    thread_repo.create_thread(tenant_id="ct_tenant_A_files", thread_id="ct_thread_A_files")
    msg_A = message_repo.append_user_message(
        tenant_id="ct_tenant_A_files",
        thread_id="ct_thread_A_files",
        content=None,
        file_refs=[FileRef(file_id="ct_file_A_owned")],
    )

    # Tenant A — second thread (sibling) for the cross-thread test.
    thread_repo.create_thread(
        tenant_id="ct_tenant_A_files",
        thread_id="ct_thread_A_files_sibling",
    )

    # Tenant B — thread + message + file (the "other tenant" reference).
    thread_repo.create_thread(tenant_id="ct_tenant_B_files", thread_id="ct_thread_B_files")
    message_repo.append_user_message(
        tenant_id="ct_tenant_B_files",
        thread_id="ct_thread_B_files",
        content=None,
        file_refs=[FileRef(file_id="ct_file_B_owned")],
    )

    return {
        "tenant_A": "ct_tenant_A_files",
        "tenant_B": "ct_tenant_B_files",
        "thread_A": "ct_thread_A_files",
        "thread_A_sibling": "ct_thread_A_files_sibling",
        "thread_B": "ct_thread_B_files",
        "file_A": "ct_file_A_owned",
        "file_B": "ct_file_B_owned",
        "msg_A_id": msg_A.id,
    }


@pytest.fixture
def ct_file_ref_repo(ct_db_session) -> FileRefRepository:
    return FileRefRepository(ct_db_session)


# ---------------------------------------------------------------------------
# Happy paths.
# ---------------------------------------------------------------------------


def test_ct_empty_file_refs_list_passes_silently(ct_file_ref_repo) -> None:
    """An empty list is the no-op base case — no DB hit, no exception."""
    ct_file_ref_repo.validate_for_thread(
        tenant_id="ct_tenant_A_files",
        thread_id="ct_thread_A_files",
        file_refs=[],
    )


def test_ct_valid_ref_passes(ct_file_ref_repo, ct_seeded_file_refs) -> None:
    """A file owned by the requesting tenant + same thread passes."""
    ct_file_ref_repo.validate_for_thread(
        tenant_id=ct_seeded_file_refs["tenant_A"],
        thread_id=ct_seeded_file_refs["thread_A"],
        file_refs=[FileRef(file_id=ct_seeded_file_refs["file_A"])],
    )


# ---------------------------------------------------------------------------
# OWASP A01 — three rejection paths.
# ---------------------------------------------------------------------------


def test_ct_nonexistent_file_ref_is_rejected(ct_file_ref_repo, ct_seeded_file_refs) -> None:
    with pytest.raises(FileRefNotValid) as exc_info:
        ct_file_ref_repo.validate_for_thread(
            tenant_id=ct_seeded_file_refs["tenant_A"],
            thread_id=ct_seeded_file_refs["thread_A"],
            file_refs=[FileRef(file_id="ct_file_does_not_exist")],
        )
    assert exc_info.value.kind == "not_found"


def test_ct_wrong_tenant_file_ref_collapses_to_not_found(
    ct_file_ref_repo, ct_seeded_file_refs
) -> None:
    """Tenant A asking for tenant B's file → ``not_found`` per OWASP A01.

    Operator-locked 2026-06-10: the cross-tenant existence question
    must not leak through the rejection ``kind``. The repository
    filters by ``tenant_id`` at the SQL boundary so a misrouted
    request is structurally indistinguishable from a typo."""
    with pytest.raises(FileRefNotValid) as exc_info:
        ct_file_ref_repo.validate_for_thread(
            tenant_id=ct_seeded_file_refs["tenant_A"],
            thread_id=ct_seeded_file_refs["thread_A"],
            file_refs=[FileRef(file_id=ct_seeded_file_refs["file_B"])],
        )
    assert exc_info.value.kind == "not_found"
    assert exc_info.value.file_id == ct_seeded_file_refs["file_B"]


def test_ct_wrong_thread_file_ref_is_rejected(ct_file_ref_repo, ct_seeded_file_refs) -> None:
    """File attached to thread X, requested from thread Y (same tenant)."""
    with pytest.raises(FileRefNotValid) as exc_info:
        ct_file_ref_repo.validate_for_thread(
            tenant_id=ct_seeded_file_refs["tenant_A"],
            thread_id=ct_seeded_file_refs["thread_A_sibling"],
            file_refs=[FileRef(file_id=ct_seeded_file_refs["file_A"])],
        )
    assert exc_info.value.kind == "wrong_thread"


# ---------------------------------------------------------------------------
# Fail-fast — first offending ref triggers the raise.
# ---------------------------------------------------------------------------


def test_ct_fail_fast_on_first_invalid_ref(ct_file_ref_repo, ct_seeded_file_refs) -> None:
    """List with [valid, invalid, valid] — raises at the second item."""
    refs = [
        FileRef(file_id=ct_seeded_file_refs["file_A"]),  # valid
        FileRef(file_id="ct_file_no_such_id"),  # invalid
        FileRef(file_id=ct_seeded_file_refs["file_A"]),  # would-be valid
    ]
    with pytest.raises(FileRefNotValid) as exc_info:
        ct_file_ref_repo.validate_for_thread(
            tenant_id=ct_seeded_file_refs["tenant_A"],
            thread_id=ct_seeded_file_refs["thread_A"],
            file_refs=refs,
        )
    assert exc_info.value.file_id == "ct_file_no_such_id"
