"""Cap 7.U.5 — persistence + durability semantics for the chat endpoint.

Operator-locked durability contract (Q2(a) + Q3(a) at GO, 2026-06-10):

1. Chats SURVIVE page close — user_message persisted BEFORE stream.
2. The persisted user row can serve as a "draft hint" on reconnect.
3. Assistant row persisted ONLY after a final ``TokenFrame.done == True``.
4. CASCADE DELETE on FKs — files persist as long as the thread exists;
   deletion only happens when the thread is explicitly deleted.

Operator-required test names (verbatim):

* :func:`test_ct_user_message_persisted_before_executor_invoked`
* :func:`test_ct_user_message_survives_mid_stream_executor_failure`
* :func:`test_ct_assistant_message_only_persisted_on_done_true`
* :func:`test_ct_thread_delete_cascades_to_messages_and_files`

Per Q6(a): the first three use the recording-mock factory so they're
fast (no DB round-trip). The fourth needs a real DB to exercise the
``ON DELETE CASCADE`` from migration 0032 — uses the operator-locked
YOUTAB_TEST_FIXTURE_DECISION explicit-param pattern.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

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
from app.youtab_chat.schemas import FileRef


def _ct_minimal_payload(content: str = "ct_user_question") -> dict:
    return {"schema_version": "1.0", "content": content, "files": []}


@pytest.mark.parametrize(("completed", "durable"), [(True, False), (False, True)])
async def test_code_stream_rejects_unverified_terminal(completed: bool, durable: bool) -> None:
    from app.brain.contracts import BrainOutcome
    from app.youtab_chat.endpoint import _sse_code_stream

    outcome = BrainOutcome.COMPLETED if completed else BrainOutcome.DEGRADED
    turn = SimpleNamespace(
        request=SimpleNamespace(utterance="/calc 19*23"),
        complete=AsyncMock(return_value=SimpleNamespace(outcome=outcome)),
        is_durably_closed=durable,
        close_if_open_sync=Mock(),
    )
    repository = SimpleNamespace(persist_assistant_message=AsyncMock())
    admission = Mock()

    frames = [frame async for frame in _sse_code_stream(
        response="437", turn=turn, repo_factory=repository, tenant_id="test-tenant",
        thread_id="test-thread", actor_user_id="test-user", admit_explanation_model=admission,
    )]

    admission.assert_not_called()
    turn.complete.assert_awaited_once_with("437", persist_memory=False)
    assert len(frames) == 1
    assert frames[0].startswith(b"event: error\n")
    assert b"youtab_chat/code-persistence-error" in frames[0]
    assert b"437" not in frames[0]
    assert b'"done"' not in frames[0]


# ---------------------------------------------------------------------------
# Operator-required test #1 — user persisted BEFORE executor invocation.
# ---------------------------------------------------------------------------


def test_ct_user_message_persisted_before_executor_invoked(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """Q2(a): user data is structurally never coupled to AI success.

    The factory's ``persist_user_message`` is called BEFORE the
    executor's ``stream`` method runs. Asserted by comparing call
    counts after the response is returned.
    """
    _ = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_q2a/messages",
        json=_ct_minimal_payload("ct_q2a_question"),
    )
    # User persisted exactly once.
    assert len(ct_mock_message_repo_resolver.user_calls) == 1
    user_call = ct_mock_message_repo_resolver.user_calls[0]
    assert user_call["thread_id"] == "ct_thread_q2a"
    assert user_call["content"] == "ct_q2a_question"
    # Executor saw the persisted user shape (id starts with "ct_persisted_user_").
    last_req = ct_mock_executor_resolver.last_request
    assert last_req is not None
    user_msg_in_request = last_req.messages[-1]
    assert user_msg_in_request.role == "user"
    assert user_msg_in_request.id.startswith("ct_persisted_user_")


# ---------------------------------------------------------------------------
# Operator-required test #2 — user row survives mid-stream failure.
# ---------------------------------------------------------------------------


def test_ct_user_message_survives_mid_stream_executor_failure(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_message_repo_resolver,
) -> None:
    """A04/A08 durability: mid-stream executor failure does NOT roll back
    the user row. The user can still see their question on reconnect."""
    from app.main import app
    from app.youtab_chat.deps import get_executor_resolver
    from app.youtab_chat.executors.protocol import ExecutorRuntimeError

    class _MidStreamFailingExecutor:
        async def execute(self, request):
            raise NotImplementedError

        async def stream(self, request):
            # Yield one good frame, then raise mid-stream.
            from app.youtab_chat.executors.protocol import TokenFrame

            yield TokenFrame(delta="ct_partial_", done=False)
            raise ExecutorRuntimeError(
                provider="ollama",
                variant="qwen2.5-coder:14b",
                kind="ct_simulated_mid_stream_failure",
            )

    app.dependency_overrides[get_executor_resolver] = (
        lambda: lambda model_identity: _MidStreamFailingExecutor()
    )
    try:
        response = ct_test_client.post(
            "/v1/youtab_chat/threads/ct_thread_failure/messages",
            json=_ct_minimal_payload("ct_failure_question"),
        )
    finally:
        app.dependency_overrides.pop(get_executor_resolver, None)

    # User persisted; assistant NOT persisted; an error frame surfaced.
    assert len(ct_mock_message_repo_resolver.user_calls) == 1
    assert ct_mock_message_repo_resolver.user_calls[0]["content"] == "ct_failure_question"
    assert len(ct_mock_message_repo_resolver.assistant_calls) == 0
    assert response.status_code == 200  # stream opened with 200, error mid-flight
    assert "event: error" in response.text


# ---------------------------------------------------------------------------
# Operator-required test #3 — assistant persisted only on done=True.
# ---------------------------------------------------------------------------


def test_ct_assistant_message_only_persisted_on_done_true(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """Q3(a) + §7.5: assistant row only created after final done=True frame.

    The default MockOllamaExecutor emits 3 content frames + 1 terminator
    with ``done=True``. Assistant should be persisted exactly once with
    the concatenated content."""
    _ = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_done/messages",
        json=_ct_minimal_payload("ct_done_question"),
    )
    # User persisted once, assistant persisted once.
    assert len(ct_mock_message_repo_resolver.user_calls) == 1
    assert len(ct_mock_message_repo_resolver.assistant_calls) == 1
    assistant_call = ct_mock_message_repo_resolver.assistant_calls[0]
    assert assistant_call["thread_id"] == "ct_thread_done"
    # Content is the concatenation of the 3 mock deltas.
    assert "ct_token_1" in assistant_call["content"]
    assert "ct_token_2" in assistant_call["content"]
    assert "ct_token_3" in assistant_call["content"]
    # Model identity triplet preserved (SLOT-L1 #1).
    assert assistant_call["model_provider"] == "ollama"
    assert assistant_call["model_name"] == "qwen2.5-coder:14b"
    assert assistant_call["model_sovereignty_class"] == "local"


# ---------------------------------------------------------------------------
# Operator-required test #4 — CASCADE DELETE invariant (real DB).
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _ensure_youtab_chat_tables_for_cascade():
    """YOUTAB_TEST_FIXTURE_DECISION pattern — explicit-param, checkfirst.

    SQLite FK enforcement note: ``PRAGMA foreign_keys=ON`` MUST be set
    on the actual session's connection inside the test body — not via
    the ``"connect"`` event on the global engine. The pool retains
    pre-listener DBAPI connections from earlier test files (substrate
    tests outside ``tests/youtab_chat/`` open ``SessionLocal()``);
    those recycled connections do NOT see a later ``"connect"`` event
    listener. Setting PRAGMA locally in the test body (operator-locked
    Option B 2026-06-10) guarantees FK enforcement on the exact
    connection being used, regardless of pool order. PostgreSQL
    enforces FKs unconditionally — the dialect check in the test
    skips the PRAGMA call there."""
    for model in (
        YoutabChatThread,
        YoutabChatStreamEvent,
        YoutabChatLifecycleEvent,
        YoutabChatMessage,
        YoutabChatMessageFile,
    ):
        model.__table__.create(bind=engine, checkfirst=True)
    yield


def test_ct_thread_delete_cascades_to_messages_and_files(
    _ensure_youtab_chat_tables_for_cascade,
) -> None:
    """Migration 0032's ``ON DELETE CASCADE`` on both FKs guarantees:
    deleting a thread deletes its messages, deleting messages deletes
    their files. Operator-required durability proof.

    Hermetic IDs (operator-locked 2026-06-10 — same pattern as
    test_race_mitigation._ct_hermetic_thread_id): the test commits
    rows so they persist on disk between pytest runs. A partial
    cascade failure on a previous run (or an aborted assertion mid-
    test) could leave the file/message row on disk; a fixed id then
    collides via UNIQUE on the second run. The uuid suffix makes each
    pytest invocation hermetic without giving up grep-ability."""
    import uuid

    suffix = uuid.uuid4().hex[:12]
    tenant_id = f"ct_tenant_cascade_{suffix}"
    thread_id = f"ct_thread_cascade_{suffix}"
    file_id = f"ct_file_cascade_{suffix}"

    db = SessionLocal()
    try:
        # Enforce FK on THIS connection (operator-locked Option B, 2026-06-10).
        # The fixture cannot reliably enable PRAGMA via the engine ``connect``
        # event because the pool retains pre-listener connections from earlier
        # tests. PostgreSQL ignores this branch — FKs are always enforced.
        if engine.dialect.name == "sqlite":
            from sqlalchemy import text

            db.execute(text("PRAGMA foreign_keys=ON"))

        # Seed: thread + message + file.
        thread_repo = ThreadRepository(db)
        thread_repo.create_thread(tenant_id=tenant_id, thread_id=thread_id)
        message_repo = MessageRepository(db)
        msg = message_repo.append_user_message(
            tenant_id=tenant_id,
            thread_id=thread_id,
            content=None,
            file_refs=[FileRef(file_id=file_id)],
        )
        db.commit()
        # Confirm seed.
        assert msg.thread_id == thread_id
        msg_count_before = (
            db.query(YoutabChatMessage).filter(YoutabChatMessage.thread_id == thread_id).count()
        )
        file_count_before = (
            db.query(YoutabChatMessageFile)
            .filter(
                YoutabChatMessageFile.tenant_id == tenant_id,
                YoutabChatMessageFile.id == file_id,
            )
            .count()
        )
        assert msg_count_before >= 1
        assert file_count_before == 1

        # Delete the thread directly.
        thread_row = (
            db.query(YoutabChatThread)
            .filter(
                YoutabChatThread.id == thread_id,
                YoutabChatThread.tenant_id == tenant_id,
            )
            .one()
        )
        db.delete(thread_row)
        db.commit()

        # Verify cascade reaped messages + files.
        msg_count_after = (
            db.query(YoutabChatMessage).filter(YoutabChatMessage.thread_id == thread_id).count()
        )
        file_count_after = (
            db.query(YoutabChatMessageFile)
            .filter(
                YoutabChatMessageFile.id == file_id,
            )
            .count()
        )
        assert msg_count_after == 0, "message rows survived thread CASCADE"
        assert file_count_after == 0, "file rows survived message CASCADE"
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Supporting tests — fine-grained durability invariants.
# ---------------------------------------------------------------------------


def test_ct_assistant_content_accumulates_full_concatenation(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """Persisted assistant content == concatenation of all delta frames."""
    _ = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_acc/messages",
        json=_ct_minimal_payload(),
    )
    persisted = ct_mock_message_repo_resolver.assistant_calls[0]["content"]
    # The 3 default mock deltas concatenated.
    assert persisted == "ct_token_1 ct_token_2 ct_token_3"


def test_ct_no_assistant_persisted_when_stream_exhausts_without_done(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_message_repo_resolver,
) -> None:
    """Defensive: executor that never emits done=True → no assistant row."""
    from app.main import app
    from app.youtab_chat.deps import get_executor_resolver
    from app.youtab_chat.executors.protocol import TokenFrame

    class _NeverDoneExecutor:
        async def execute(self, request):
            raise NotImplementedError

        async def stream(self, request):
            for i in range(2):
                yield TokenFrame(delta=f"ct_no_done_{i}", done=False)
            # Generator exits without ever emitting done=True.

    app.dependency_overrides[get_executor_resolver] = (
        lambda: lambda model_identity: _NeverDoneExecutor()
    )
    try:
        _ = ct_test_client.post(
            "/v1/youtab_chat/threads/ct_thread_nodone/messages",
            json=_ct_minimal_payload(),
        )
    finally:
        app.dependency_overrides.pop(get_executor_resolver, None)
    assert len(ct_mock_message_repo_resolver.user_calls) == 1
    assert len(ct_mock_message_repo_resolver.assistant_calls) == 0


def test_ct_user_persistence_carries_file_refs(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """File-only or content+files messages preserve FileRef list at persist."""
    payload = {
        "schema_version": "1.0",
        "content": "ct_with_file",
        "files": [{"file_id": "ct_file_alpha"}, {"file_id": "ct_file_beta"}],
    }
    _ = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_files/messages",
        json=payload,
    )
    user_call = ct_mock_message_repo_resolver.user_calls[0]
    assert len(user_call["file_refs"]) == 2
    assert user_call["file_refs"][0].file_id == "ct_file_alpha"
    assert user_call["file_refs"][1].file_id == "ct_file_beta"


def test_ct_user_persistence_passes_tenant_id_from_jwt(
    ct_test_client,
    ct_test_user_dict,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """A01: tenant_id in the persistence call equals the JWT-claimed value,
    never a default or fallback."""
    _ = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_tenant/messages",
        json=_ct_minimal_payload(),
    )
    assert (
        ct_mock_message_repo_resolver.user_calls[0]["tenant_id"] == ct_test_user_dict["tenant_id"]
    )
