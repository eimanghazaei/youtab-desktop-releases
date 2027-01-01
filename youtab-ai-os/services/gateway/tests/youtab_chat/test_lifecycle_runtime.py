"""Runtime correction tests for conversation lifecycle, erasure, and sync.

These tests execute the real SQLAlchemy repositories and the canonical FastAPI
router against an isolated relational database.  They deliberately avoid the
frontend and any model executor because corrective WP-A-04 owns neither.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from app.auth.dependencies import get_current_user
from app.youtab_chat.deps import ConversationRepoFactory, get_conversation_repo_factory
from app.youtab_chat.endpoint import router
from app.youtab_chat.orm import (
    YoutabChatLifecycleEvent,
    YoutabChatMessage,
    YoutabChatMessageFile,
    YoutabChatStreamEvent,
    YoutabChatThread,
)
from app.youtab_chat.repositories import (
    ConversationLifecycleRepository,
    LifecycleTransitionError,
    MessageRepository,
    StreamIntegrityError,
    SyncCursorAhead,
    ThreadNotFound,
    ThreadNotWritable,
    ThreadOwnershipRequired,
    ThreadRepository,
)
from app.youtab_chat.schemas import FileRef
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

_TABLES = (
    YoutabChatThread.__table__,
    YoutabChatMessage.__table__,
    YoutabChatStreamEvent.__table__,
    YoutabChatLifecycleEvent.__table__,
    YoutabChatMessageFile.__table__,
)


@pytest.fixture
def ct_runtime_session_factory() -> Iterator[sessionmaker]:
    """Yield a foreign-key-enforcing in-memory database shared by sessions."""

    engine = create_engine(
        "sqlite+pysqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_foreign_keys(dbapi_connection, connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    YoutabChatThread.metadata.create_all(engine, tables=list(_TABLES))
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    try:
        yield factory
    finally:
        YoutabChatThread.metadata.drop_all(engine, tables=list(reversed(_TABLES)))
        engine.dispose()


def _create_owned_thread(
    factory: sessionmaker,
    *,
    tenant_id: str = "tenant-a",
    owner_user_id: str = "user-a",
    thread_id: str = "thread-a",
) -> None:
    with factory() as db:
        ConversationLifecycleRepository(db).create_owned_thread(
            tenant_id=tenant_id,
            owner_user_id=owner_user_id,
            thread_id=thread_id,
            title="private title",
        )
        db.commit()


def test_runtime_shared_stream_replays_messages_and_lifecycle(
    ct_runtime_session_factory: sessionmaker,
) -> None:
    """Messages and lifecycle actions occupy one contiguous persisted stream."""

    factory = ct_runtime_session_factory
    _create_owned_thread(factory)
    with factory() as db:
        messages = MessageRepository(db)
        messages.append_user_message(
            tenant_id="tenant-a",
            thread_id="thread-a",
            actor_user_id="user-a",
            content="hello",
        )
        messages.append_assistant_message(
            tenant_id="tenant-a",
            thread_id="thread-a",
            actor_user_id="user-a",
            content="answer",
            model_provider="ollama",
            model_name="local-test",
            model_sovereignty_class="local",
        )
        lifecycle = ConversationLifecycleRepository(db)
        lifecycle.apply_action(
            tenant_id="tenant-a",
            owner_user_id="user-a",
            thread_id="thread-a",
            action="archive",
        )
        lifecycle.apply_action(
            tenant_id="tenant-a",
            owner_user_id="user-a",
            thread_id="thread-a",
            action="unarchive",
        )
        db.commit()

        sync = lifecycle.sync(
            tenant_id="tenant-a",
            owner_user_id="user-a",
            thread_id="thread-a",
            after_sequence=-1,
        )
        assert [event.sequence for event in sync.events] == [0, 1, 2, 3]
        assert [event.kind for event in sync.events] == [
            "chat.message",
            "chat.message",
            "chat.lifecycle",
            "chat.lifecycle",
        ]
        assert sync.lifecycle_state == "active"
        assert sync.next_after_sequence == 3


def test_runtime_delete_erases_content_but_preserves_continuity_metadata(
    ct_runtime_session_factory: sessionmaker,
) -> None:
    """Sovereign delete removes retrievable content and retains ordered shells."""

    factory = ct_runtime_session_factory
    _create_owned_thread(factory)
    with factory() as db:
        message = MessageRepository(db).append_user_message(
            tenant_id="tenant-a",
            thread_id="thread-a",
            actor_user_id="user-a",
            content="erase this private body",
            file_refs=[FileRef(file_id="private-file-ref")],
        )
        message_id = message.id
        db.commit()

    with factory() as db:
        result = ConversationLifecycleRepository(db).apply_action(
            tenant_id="tenant-a",
            owner_user_id="user-a",
            thread_id="thread-a",
            action="delete",
            deletion_request_id="delete-request-0001",
        )
        db.commit()
        assert result.lifecycle_state == "deleted"
        assert result.content_erased is True
        assert result.tombstone_id

    with factory() as db:
        thread = db.get(YoutabChatThread, "thread-a")
        message = db.get(YoutabChatMessage, message_id)
        assert thread is not None and thread.title is None
        assert message is not None and message.content is None
        assert message.content_erased_at is not None
        assert db.query(YoutabChatMessageFile).count() == 0
        assert db.query(YoutabChatMessage).count() == 1
        assert db.query(YoutabChatStreamEvent).count() == 2
        assert db.query(YoutabChatLifecycleEvent).count() == 1

        sync = ConversationLifecycleRepository(db).sync(
            tenant_id="tenant-a",
            owner_user_id="user-a",
            thread_id="thread-a",
            after_sequence=-1,
        )
        message_event, delete_event = sync.events
        assert message_event.kind == "chat.message"
        assert message_event.message.content is None
        assert message_event.message.files == []
        assert message_event.message.content_erased is True
        assert delete_event.kind == "chat.lifecycle"
        assert delete_event.action == "delete"
        assert delete_event.content_erased is True


def test_runtime_delete_is_idempotent_for_same_authorization(
    ct_runtime_session_factory: sessionmaker,
) -> None:
    """Retrying the same authorized erasure request does not add an event."""

    factory = ct_runtime_session_factory
    _create_owned_thread(factory)
    with factory() as db:
        repository = ConversationLifecycleRepository(db)
        first = repository.apply_action(
            tenant_id="tenant-a",
            owner_user_id="user-a",
            thread_id="thread-a",
            action="delete",
            deletion_request_id="delete-request-0001",
        )
        second = repository.apply_action(
            tenant_id="tenant-a",
            owner_user_id="user-a",
            thread_id="thread-a",
            action="delete",
            deletion_request_id="delete-request-0001",
        )
        db.commit()
        assert first.tombstone_id == second.tombstone_id
        assert db.query(YoutabChatLifecycleEvent).count() == 1
        assert db.query(YoutabChatStreamEvent).count() == 1


def test_runtime_delete_failure_rolls_back_erasure_atomically(
    ct_runtime_session_factory: sessionmaker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed lifecycle write cannot leave content erased without evidence."""

    factory = ct_runtime_session_factory
    _create_owned_thread(factory)
    with factory() as db:
        MessageRepository(db).append_user_message(
            tenant_id="tenant-a",
            thread_id="thread-a",
            actor_user_id="user-a",
            content="must survive failed transaction",
        )
        db.commit()

    with factory() as db:

        def _raise_on_flush() -> None:
            raise RuntimeError("forced")

        monkeypatch.setattr(db, "flush", _raise_on_flush)
        with pytest.raises(RuntimeError, match="forced"):
            ConversationLifecycleRepository(db).apply_action(
                tenant_id="tenant-a",
                owner_user_id="user-a",
                thread_id="thread-a",
                action="delete",
                deletion_request_id="delete-request-0001",
            )
        db.rollback()

    with factory() as db:
        thread = db.get(YoutabChatThread, "thread-a")
        message = db.query(YoutabChatMessage).one()
        assert thread is not None and thread.lifecycle_state == "active"
        assert thread.title == "private title"
        assert message.content == "must survive failed transaction"
        assert message.content_erased_at is None
        assert db.query(YoutabChatLifecycleEvent).count() == 0


def test_runtime_owner_and_tenant_are_enforced_at_database_ingress(
    ct_runtime_session_factory: sessionmaker,
) -> None:
    """Authenticated context, not client payload equality, controls access."""

    factory = ct_runtime_session_factory
    _create_owned_thread(factory)
    with factory() as db:
        repository = ConversationLifecycleRepository(db)
        with pytest.raises(ThreadNotFound):
            repository.sync(
                tenant_id="tenant-a",
                owner_user_id="attacker",
                thread_id="thread-a",
                after_sequence=-1,
            )
        with pytest.raises(ThreadNotFound):
            repository.sync(
                tenant_id="tenant-b",
                owner_user_id="user-a",
                thread_id="thread-a",
                after_sequence=-1,
            )
        with pytest.raises(ThreadNotFound):
            MessageRepository(db).load_thread_history(
                tenant_id="tenant-a",
                thread_id="thread-a",
                actor_user_id="attacker",
            )


def test_runtime_legacy_unowned_thread_fails_closed(
    ct_runtime_session_factory: sessionmaker,
) -> None:
    """Pre-owner rows cannot be claimed implicitly by the first caller."""

    factory = ct_runtime_session_factory
    with factory() as db:
        ThreadRepository(db).create_thread(tenant_id="tenant-a", thread_id="legacy-thread")
        db.commit()
    with factory() as db, pytest.raises(ThreadOwnershipRequired):
        ConversationLifecycleRepository(db).sync(
            tenant_id="tenant-a",
            owner_user_id="user-a",
            thread_id="legacy-thread",
            after_sequence=-1,
        )


def test_runtime_archived_and_deleted_threads_reject_messages(
    ct_runtime_session_factory: sessionmaker,
) -> None:
    """Lifecycle state is enforced by the existing message repository."""

    factory = ct_runtime_session_factory
    _create_owned_thread(factory)
    with factory() as db:
        lifecycle = ConversationLifecycleRepository(db)
        lifecycle.apply_action(
            tenant_id="tenant-a",
            owner_user_id="user-a",
            thread_id="thread-a",
            action="archive",
        )
        with pytest.raises(ThreadNotWritable):
            MessageRepository(db).append_user_message(
                tenant_id="tenant-a",
                thread_id="thread-a",
                actor_user_id="user-a",
                content="blocked while archived",
            )
        lifecycle.apply_action(
            tenant_id="tenant-a",
            owner_user_id="user-a",
            thread_id="thread-a",
            action="delete",
            deletion_request_id="delete-request-0001",
        )
        with pytest.raises(ThreadNotWritable):
            MessageRepository(db).append_user_message(
                tenant_id="tenant-a",
                thread_id="thread-a",
                actor_user_id="user-a",
                content="blocked after delete",
            )


def test_runtime_illegal_transition_and_cursor_ahead_fail(
    ct_runtime_session_factory: sessionmaker,
) -> None:
    """Failure paths reject illegal state edges and fabricated cursors."""

    factory = ct_runtime_session_factory
    _create_owned_thread(factory)
    with factory() as db:
        repository = ConversationLifecycleRepository(db)
        with pytest.raises(LifecycleTransitionError):
            repository.apply_action(
                tenant_id="tenant-a",
                owner_user_id="user-a",
                thread_id="thread-a",
                action="unarchive",
            )
        with pytest.raises(SyncCursorAhead):
            repository.sync(
                tenant_id="tenant-a",
                owner_user_id="user-a",
                thread_id="thread-a",
                after_sequence=0,
            )


def test_runtime_sync_fails_closed_on_persisted_sequence_gap(
    ct_runtime_session_factory: sessionmaker,
) -> None:
    """A corrupt shared stream cannot be presented as successful device sync."""

    factory = ct_runtime_session_factory
    _create_owned_thread(factory)
    with factory() as db:
        MessageRepository(db).append_user_message(
            tenant_id="tenant-a",
            thread_id="thread-a",
            actor_user_id="user-a",
            content="position zero",
        )
        ConversationLifecycleRepository(db).apply_action(
            tenant_id="tenant-a",
            owner_user_id="user-a",
            thread_id="thread-a",
            action="archive",
        )
        db.query(YoutabChatStreamEvent).filter(
            YoutabChatStreamEvent.thread_id == "thread-a",
            YoutabChatStreamEvent.sequence == 0,
        ).delete()
        db.commit()

    with factory() as db, pytest.raises(StreamIntegrityError):
        ConversationLifecycleRepository(db).sync(
            tenant_id="tenant-a",
            owner_user_id="user-a",
            thread_id="thread-a",
            after_sequence=-1,
        )


@pytest.fixture
def ct_runtime_api(
    ct_runtime_session_factory: sessionmaker, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[TestClient, dict]]:
    """Expose the canonical router with real DB repositories and fake auth only."""

    user = {
        "user_id": "user-a",
        "tenant_id": "tenant-a",
        "username": "runtime-test",
        "role": "member",
        "must_change_password": False,
        "mfa_enabled": False,
    }
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_current_user] = lambda: user
    app.dependency_overrides[get_conversation_repo_factory] = lambda: ConversationRepoFactory(
        ct_runtime_session_factory
    )
    monkeypatch.setattr("app.youtab_chat.flag_gate.is_flag_enabled", lambda *args, **kwargs: True)
    with TestClient(app) as client:
        yield client, user


def test_runtime_api_create_archive_sync_delete_round_trip(
    ct_runtime_api: tuple[TestClient, dict],
) -> None:
    """Canonical HTTP routes commit lifecycle state and return it via sync."""

    client, _ = ct_runtime_api
    created = client.post(
        "/v1/youtab_chat/threads",
        json={"title": "api title"},
    )
    assert created.status_code == 201
    assert created.json()["lifecycle_state"] == "active"
    thread_id = created.json()["thread_id"]

    archived = client.post(
        f"/v1/youtab_chat/threads/{thread_id}/lifecycle", json={"action": "archive"}
    )
    assert archived.status_code == 200
    assert archived.json()["lifecycle_state"] == "archived"

    synced = client.get(f"/v1/youtab_chat/threads/{thread_id}/sync", params={"after_sequence": -1})
    assert synced.status_code == 200
    assert synced.json()["events"][0]["action"] == "archive"

    deleted = client.post(
        f"/v1/youtab_chat/threads/{thread_id}/lifecycle",
        json={
            "action": "delete",
            "confirm_erasure": True,
            "deletion_request_id": "api-delete-request-0001",
        },
    )
    assert deleted.status_code == 200
    assert deleted.json()["content_erased"] is True


def test_runtime_api_resume_is_retry_safe_and_list_is_owner_scoped(
    ct_runtime_api: tuple[TestClient, dict],
) -> None:
    """Repeated resume returns one active thread and discovery leaks no owner data."""

    client, _ = ct_runtime_api
    first = client.post("/v1/youtab_chat/threads/resume", json={})
    second = client.post("/v1/youtab_chat/threads/resume", json={})
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["thread_id"] == second.json()["thread_id"]

    listed = client.get("/v1/youtab_chat/threads")
    assert listed.status_code == 200
    assert [item["thread_id"] for item in listed.json()] == [first.json()["thread_id"]]
    assert "owner_user_id" not in listed.text
    assert "tenant_id" not in listed.text


def test_runtime_api_resume_preserves_archived_history_without_duplication(
    ct_runtime_api: tuple[TestClient, dict],
) -> None:
    """An archived canonical history remains authoritative across resume retries."""

    client, _ = ct_runtime_api
    original = client.post("/v1/youtab_chat/threads/resume", json={}).json()
    archived = client.post(
        f"/v1/youtab_chat/threads/{original['thread_id']}/lifecycle",
        json={"action": "archive"},
    )
    assert archived.status_code == 200

    resumed = client.post("/v1/youtab_chat/threads/resume", json={})
    assert resumed.status_code == 200
    assert resumed.json()["thread_id"] == original["thread_id"]
    assert resumed.json()["lifecycle_state"] == "archived"
    listed = client.get("/v1/youtab_chat/threads").json()
    assert [(item["thread_id"], item["lifecycle_state"]) for item in listed] == [
        (original["thread_id"], "archived")
    ]


def test_runtime_api_resume_after_erasure_creates_one_new_generation(
    ct_runtime_api: tuple[TestClient, dict],
) -> None:
    """Erasure never resurrects a tombstone and retries converge on one successor."""

    client, _ = ct_runtime_api
    original = client.post("/v1/youtab_chat/threads/resume", json={}).json()
    deleted = client.post(
        f"/v1/youtab_chat/threads/{original['thread_id']}/lifecycle",
        json={
            "action": "delete",
            "confirm_erasure": True,
            "deletion_request_id": "resume-delete-request-0001",
        },
    )
    assert deleted.status_code == 200

    first = client.post("/v1/youtab_chat/threads/resume", json={}).json()
    replay = client.post("/v1/youtab_chat/threads/resume", json={}).json()
    assert first["thread_id"] == replay["thread_id"]
    assert first["thread_id"] != original["thread_id"]
    assert first["lifecycle_state"] == "active"


def test_runtime_api_rejects_unconfirmed_delete_and_wrong_owner(
    ct_runtime_api: tuple[TestClient, dict],
) -> None:
    """HTTP validation requires explicit erasure intent and JWT ownership."""

    client, user = ct_runtime_api
    created = client.post("/v1/youtab_chat/threads", json={})
    assert created.status_code == 201
    thread_id = created.json()["thread_id"]
    unconfirmed = client.post(
        f"/v1/youtab_chat/threads/{thread_id}/lifecycle",
        json={"action": "delete"},
    )
    assert unconfirmed.status_code == 422

    user["user_id"] = "attacker"
    not_found = client.get(f"/v1/youtab_chat/threads/{thread_id}/sync")
    assert not_found.status_code == 404
    assert not_found.json()["detail"] == "thread_not_found"


def test_runtime_api_rejects_client_supplied_authority_properties(
    ct_runtime_api: tuple[TestClient, dict],
) -> None:
    """Tenant, owner, and thread identity cannot be chosen through JSON fields."""

    client, _ = ct_runtime_api
    rejected = client.post(
        "/v1/youtab_chat/threads",
        json={
            "thread_id": "attacker-chosen-id",
            "owner_user_id": "victim",
            "tenant_id": "victim-tenant",
        },
    )
    assert rejected.status_code == 422

    created = client.post("/v1/youtab_chat/threads", json={})
    thread_id = created.json()["thread_id"]
    rejected_lifecycle = client.post(
        f"/v1/youtab_chat/threads/{thread_id}/lifecycle",
        json={"action": "archive", "owner_user_id": "victim"},
    )
    assert rejected_lifecycle.status_code == 422
