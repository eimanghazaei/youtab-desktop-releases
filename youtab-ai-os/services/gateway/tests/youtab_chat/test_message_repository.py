"""Cap 7.U.4 — MessageRepository smoke matrix.

Operator-locked test pattern per YOUTAB_TEST_FIXTURE_DECISION.md:
explicit-param fixture, ``checkfirst=True``, no autouse, no
``Base.metadata.create_all``.

OWASP coverage:

* **A01 tenant scope.** :func:`test_ct_load_history_filters_by_tenant`
  proves a misrouted read returns ``[]``, never another tenant's
  messages.
* **A03 role CHECK defense in depth.** :func:`test_ct_invalid_role_raises_typed_error`
  proves the ``IntegrityError`` from the ``ck_youtab_chat_message_role``
  constraint is surfaced as a typed :class:`InvalidRoleError`.
* **A04 race condition.** Sequence monotonicity is verified for
  sequential inserts here; concurrent-insert probe lives in
  :mod:`test_race_mitigation`.
* **A08 integrity.** ``ContentOrFileRequired`` is raised
  BEFORE any DB write when both content and files are empty.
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
    ContentOrFileRequired,
    InvalidRoleError,
    MessageRepository,
    ThreadNotFound,
    ThreadRepository,
)
from app.youtab_chat.schemas import FileRef


@pytest.fixture(scope="module")
def _ensure_youtab_chat_tables():
    """YOUTAB_TEST_FIXTURE_DECISION.md pattern."""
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
def ct_thread_repo(ct_db_session) -> ThreadRepository:
    return ThreadRepository(ct_db_session)


@pytest.fixture
def ct_message_repo(ct_db_session) -> MessageRepository:
    return MessageRepository(ct_db_session)


@pytest.fixture
def ct_thread_for_msg_tests(ct_thread_repo) -> str:
    """Create a thread and return its id for message-append tests."""
    thread = ct_thread_repo.create_thread(
        tenant_id="ct_tenant_msg_test", thread_id="ct_thread_msg_test"
    )
    return thread.id


# ---------------------------------------------------------------------------
# append_user_message — basic shape.
# ---------------------------------------------------------------------------


def test_ct_append_user_message_assigns_sequence_zero_on_first(
    ct_message_repo, ct_thread_for_msg_tests
) -> None:
    msg = ct_message_repo.append_user_message(
        tenant_id="ct_tenant_msg_test",
        thread_id=ct_thread_for_msg_tests,
        content="ct_first_user_message",
    )
    assert msg.sequence == 0
    assert msg.role == "user"
    assert msg.content == "ct_first_user_message"


def test_ct_append_user_message_sequence_monotonic(
    ct_message_repo, ct_thread_for_msg_tests
) -> None:
    """Sequential appends produce 0, 1, 2, ... in order."""
    for i in range(3):
        msg = ct_message_repo.append_user_message(
            tenant_id="ct_tenant_msg_test",
            thread_id=ct_thread_for_msg_tests,
            content=f"ct_msg_{i}",
        )
        assert msg.sequence == i


def test_ct_append_user_message_assistant_metadata_columns_are_null(
    ct_message_repo, ct_thread_for_msg_tests
) -> None:
    """User rows leave model_* columns NULL (assistant-only fields)."""
    msg = ct_message_repo.append_user_message(
        tenant_id="ct_tenant_msg_test",
        thread_id=ct_thread_for_msg_tests,
        content="ct_user_msg",
    )
    assert msg.model_provider is None
    assert msg.model_name is None
    assert msg.model_sovereignty_class is None


def test_ct_append_to_nonexistent_thread_raises_thread_not_found(
    ct_message_repo,
) -> None:
    with pytest.raises(ThreadNotFound):
        ct_message_repo.append_user_message(
            tenant_id="ct_tenant_msg_test",
            thread_id="ct_does_not_exist",
            content="ct_orphan_msg",
        )


# ---------------------------------------------------------------------------
# append_user_message — content-or-file invariant (Q3 (a)).
# ---------------------------------------------------------------------------


def test_ct_append_with_empty_content_and_no_files_raises_content_or_file(
    ct_message_repo, ct_thread_for_msg_tests
) -> None:
    """The "content OR file" invariant — validate-before-insert (Q3 (a))."""
    with pytest.raises(ContentOrFileRequired):
        ct_message_repo.append_user_message(
            tenant_id="ct_tenant_msg_test",
            thread_id=ct_thread_for_msg_tests,
            content=None,
            file_refs=[],
        )


def test_ct_append_with_whitespace_only_content_and_no_files_raises(
    ct_message_repo, ct_thread_for_msg_tests
) -> None:
    """Whitespace-only content is treated as empty for the invariant."""
    with pytest.raises(ContentOrFileRequired):
        ct_message_repo.append_user_message(
            tenant_id="ct_tenant_msg_test",
            thread_id=ct_thread_for_msg_tests,
            content="   \n\t  ",
            file_refs=[],
        )


def test_ct_append_with_null_content_but_one_file_is_allowed(
    ct_message_repo, ct_thread_for_msg_tests
) -> None:
    """File-only message (multimodal C1 slot)."""
    msg = ct_message_repo.append_user_message(
        tenant_id="ct_tenant_msg_test",
        thread_id=ct_thread_for_msg_tests,
        content=None,
        file_refs=[FileRef(file_id="ct_file_alpha")],
    )
    assert msg.content is None


# ---------------------------------------------------------------------------
# append_assistant_message — model identity persisted (SLOT-L1 #1).
# ---------------------------------------------------------------------------


def test_ct_append_assistant_persists_model_identity_triplet(
    ct_message_repo, ct_thread_for_msg_tests
) -> None:
    msg = ct_message_repo.append_assistant_message(
        tenant_id="ct_tenant_msg_test",
        thread_id=ct_thread_for_msg_tests,
        content="ct_assistant_reply",
        model_provider="ollama",
        model_name="qwen2.5-coder:14b",
        model_sovereignty_class="LOCAL",
    )
    assert msg.role == "assistant"
    assert msg.model_provider == "ollama"
    assert msg.model_name == "qwen2.5-coder:14b"
    assert msg.model_sovereignty_class == "LOCAL"


def test_ct_append_assistant_with_empty_content_raises(
    ct_message_repo, ct_thread_for_msg_tests
) -> None:
    """Assistant rows must always carry content (no file-only assistant)."""
    with pytest.raises(ContentOrFileRequired):
        ct_message_repo.append_assistant_message(
            tenant_id="ct_tenant_msg_test",
            thread_id=ct_thread_for_msg_tests,
            content="",
            model_provider="ollama",
            model_name="qwen2.5-coder:14b",
            model_sovereignty_class="LOCAL",
        )


# ---------------------------------------------------------------------------
# load_thread_history — replaces 7.U.3 stub.
# ---------------------------------------------------------------------------


def test_ct_load_history_empty_thread_returns_empty_list(
    ct_message_repo, ct_thread_for_msg_tests
) -> None:
    history = ct_message_repo.load_thread_history(
        tenant_id="ct_tenant_msg_test", thread_id=ct_thread_for_msg_tests
    )
    assert history == []


def test_ct_load_history_returns_messages_ordered_by_sequence(
    ct_message_repo, ct_thread_for_msg_tests
) -> None:
    for i in range(4):
        ct_message_repo.append_user_message(
            tenant_id="ct_tenant_msg_test",
            thread_id=ct_thread_for_msg_tests,
            content=f"ct_seq_{i}",
        )
    history = ct_message_repo.load_thread_history(
        tenant_id="ct_tenant_msg_test", thread_id=ct_thread_for_msg_tests
    )
    assert len(history) == 4
    assert [m.sequence for m in history] == [0, 1, 2, 3]
    assert [m.content for m in history] == [f"ct_seq_{i}" for i in range(4)]


def test_ct_load_history_filters_by_tenant_id_OWASP_A01(ct_thread_repo, ct_message_repo) -> None:
    """A01: a misrouted read returns []; never another tenant's data."""
    ct_thread_repo.create_thread(tenant_id="ct_tenant_C", thread_id="ct_thread_owned_by_C")
    ct_message_repo.append_user_message(
        tenant_id="ct_tenant_C",
        thread_id="ct_thread_owned_by_C",
        content="ct_C_secret_message",
    )
    # Tenant D requesting C's thread → no rows.
    history = ct_message_repo.load_thread_history(
        tenant_id="ct_tenant_D", thread_id="ct_thread_owned_by_C"
    )
    assert history == []


def test_ct_load_history_returned_shapes_are_chat_message_out(
    ct_message_repo, ct_thread_for_msg_tests
) -> None:
    """ADD-2 invariant: every returned row has schema_version='1.0'."""
    from app.youtab_chat.schemas import ChatMessageOut

    ct_message_repo.append_user_message(
        tenant_id="ct_tenant_msg_test",
        thread_id=ct_thread_for_msg_tests,
        content="ct_for_shape",
    )
    history = ct_message_repo.load_thread_history(
        tenant_id="ct_tenant_msg_test", thread_id=ct_thread_for_msg_tests
    )
    assert all(isinstance(m, ChatMessageOut) for m in history)
    assert all(m.schema_version == "1.0" for m in history)


def test_ct_load_history_preserves_file_refs_for_file_only_message(
    ct_message_repo, ct_thread_for_msg_tests
) -> None:
    """File-only message round-trips with file refs visible in history."""
    ct_message_repo.append_user_message(
        tenant_id="ct_tenant_msg_test",
        thread_id=ct_thread_for_msg_tests,
        content=None,
        file_refs=[FileRef(file_id="ct_file_history_test")],
    )
    history = ct_message_repo.load_thread_history(
        tenant_id="ct_tenant_msg_test", thread_id=ct_thread_for_msg_tests
    )
    assert len(history) == 1
    assert history[0].content is None
    assert len(history[0].files) == 1


# ---------------------------------------------------------------------------
# Role CHECK defense in depth.
# ---------------------------------------------------------------------------


def test_ct_invalid_role_raises_typed_error(
    ct_message_repo, ct_db_session, ct_thread_for_msg_tests
) -> None:
    """Role CHECK at DB level rejects bad values; repo surfaces typed error.

    We bypass the public ``append_user_message`` path (which only sends
    role='user') and exercise the private ``_append`` with a bad role
    to verify the defense-in-depth IntegrityError catcher.
    """
    with pytest.raises(InvalidRoleError) as exc_info:
        ct_message_repo._append(
            tenant_id="ct_tenant_msg_test",
            thread_id=ct_thread_for_msg_tests,
            role="root",  # NOT in ('assistant', 'system', 'user')
            content="ct_bad_role_attempt",
            file_refs=(),
            model_provider=None,
            model_name=None,
            model_sovereignty_class=None,
        )
    assert exc_info.value.role == "root"
