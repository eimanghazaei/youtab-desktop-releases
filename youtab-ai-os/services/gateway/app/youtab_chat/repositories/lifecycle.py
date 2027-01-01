"""Runtime lifecycle, erasure, and multi-device sync over canonical Chat.

All writes lock the existing ``youtab_chat_thread`` row and allocate from its
single ``last_sequence`` counter.  Deletion removes retrievable content while
leaving only ordered message shells and a minimal tombstone, so continuity and
GDPR-style erasure are both preserved.
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime

from app.youtab_chat.orm import (
    YoutabChatLifecycleEvent,
    YoutabChatMessage,
    YoutabChatMessageFile,
    YoutabChatStreamEvent,
    YoutabChatThread,
)
from app.youtab_chat.schemas import (
    ChatMessageOut,
    ChatThreadOut,
    ConversationLifecycleEventOut,
    ConversationMessageEventOut,
    ConversationSyncOut,
    FileRef,
)
from sqlalchemy.orm import Session

from .threads import ThreadRepository


class LifecycleTransitionError(RuntimeError):
    """A requested archive, restore, or delete edge is not legal."""


class SyncCursorAhead(ValueError):  # noqa: N818 - stable domain exception name
    """A client cursor claims a position beyond the authoritative stream."""


class StreamIntegrityError(RuntimeError):
    """A shared stream position points to a missing typed event row."""


_TRANSITIONS: dict[tuple[str, str], str] = {
    ("active", "archive"): "archived",
    ("archived", "unarchive"): "active",
    ("active", "delete"): "deleted",
    ("archived", "delete"): "deleted",
}


class ConversationLifecycleRepository:
    """Owner-scoped lifecycle and sync repository for existing Layer-1 Chat."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def create_owned_thread(
        self,
        *,
        tenant_id: str,
        owner_user_id: str,
        title: str | None = None,
        thread_id: str | None = None,
    ) -> ChatThreadOut:
        """Create a thread whose destructive authority belongs to one user."""

        row = ThreadRepository(self._db).create_thread(
            tenant_id=tenant_id,
            owner_user_id=owner_user_id,
            title=title,
            thread_id=thread_id,
        )
        row.schema_version = 2
        self._db.flush()
        return thread_out(row)

    def apply_action(
        self,
        *,
        tenant_id: str,
        owner_user_id: str,
        thread_id: str,
        action: str,
        deletion_request_id: str | None = None,
    ) -> ChatThreadOut:
        """Persist one ordered lifecycle action and erase content on delete."""

        thread = ThreadRepository(self._db).get_owned_thread_or_404(
            tenant_id=tenant_id,
            owner_user_id=owner_user_id,
            thread_id=thread_id,
            lock=True,
        )
        authorization_ref = f"user_request:{deletion_request_id}" if deletion_request_id else None
        if thread.lifecycle_state == "deleted" and action == "delete":
            existing = (
                self._db.query(YoutabChatLifecycleEvent)
                .filter(
                    YoutabChatLifecycleEvent.tenant_id == tenant_id,
                    YoutabChatLifecycleEvent.thread_id == thread_id,
                    YoutabChatLifecycleEvent.authorization_ref == authorization_ref,
                )
                .one_or_none()
            )
            if existing is not None:
                return thread_out(thread)

        target = _TRANSITIONS.get((str(thread.lifecycle_state), action))
        if target is None:
            raise LifecycleTransitionError(
                f"illegal conversation transition: {thread.lifecycle_state!r} -> {action!r}"
            )
        if action == "delete" and deletion_request_id is None:
            raise LifecycleTransitionError("delete requires explicit user authorization")

        sequence = int(thread.last_sequence) + 1
        event_id = uuid.uuid4().hex
        tombstone_id: str | None = None
        now = datetime.now(UTC)
        content_erased = 0

        if action == "delete":
            tombstone_id = hashlib.sha256(
                f"{tenant_id}:{thread_id}:{deletion_request_id}".encode()
            ).hexdigest()[:32]
            event_id = f"life-{tombstone_id}"
            content_erased = 1
            self._erase_retrievable_content(tenant_id=tenant_id, thread_id=thread_id, erased_at=now)
            thread.title = None
            thread.deleted_at = now
            thread.content_erased_at = now
            thread.tombstone_id = tombstone_id
            thread.archived_at = None
        elif action == "archive":
            thread.archived_at = now
        else:
            thread.archived_at = None

        self._db.add(
            YoutabChatStreamEvent(
                id=f"life-{event_id}" if not event_id.startswith("life-") else event_id,
                thread_id=thread_id,
                tenant_id=tenant_id,
                sequence=sequence,
                event_kind="chat.lifecycle",
                event_ref=event_id,
            )
        )
        self._db.add(
            YoutabChatLifecycleEvent(
                id=event_id,
                thread_id=thread_id,
                tenant_id=tenant_id,
                sequence=sequence,
                action=action,
                from_state=thread.lifecycle_state,
                to_state=target,
                reason="user_request" if action == "delete" else None,
                authorization_ref=authorization_ref,
                actor_user_id=owner_user_id,
                tombstone_id=tombstone_id,
                content_erased=content_erased,
            )
        )
        thread.lifecycle_state = target
        thread.last_sequence = sequence
        thread.schema_version = 2
        self._db.flush()
        return thread_out(thread)

    def read_language(
        self,
        *,
        tenant_id: str,
        owner_user_id: str,
        thread_id: str,
    ) -> str | None:
        """Return the thread's explicit language preference, or ``None``.

        Owner-scoped like every other read here. A missing or non-owned thread
        yields ``None`` instead of raising: this is a preference lookup feeding
        language resolution, and the message path has already established
        ownership by the time it runs. Raising a second time would convert a
        soft signal into a hard failure and could turn a resolvable turn into a
        500 for no security benefit.
        """

        try:
            thread = ThreadRepository(self._db).get_owned_thread_or_404(
                tenant_id=tenant_id,
                owner_user_id=owner_user_id,
                thread_id=thread_id,
            )
        except Exception:
            return None
        value = getattr(thread, "language", None)
        return str(value) if value else None

    def write_language(
        self,
        *,
        tenant_id: str,
        owner_user_id: str,
        thread_id: str,
        language: str | None,
    ) -> str | None:
        """Set or clear this thread's language preference; return what was stored.

        Unlike :meth:`read_language` this raises on a missing or non-owned
        thread. A read is a soft signal feeding resolution, but a write is the
        user stating a choice — silently discarding it would leave the UI
        showing a preference the platform never recorded.
        """

        thread = ThreadRepository(self._db).get_owned_thread_or_404(
            tenant_id=tenant_id,
            owner_user_id=owner_user_id,
            thread_id=thread_id,
            lock=True,
        )
        thread.language = language
        self._db.flush()
        return language

    def sync(
        self,
        *,
        tenant_id: str,
        owner_user_id: str,
        thread_id: str,
        after_sequence: int,
        limit: int = 100,
    ) -> ConversationSyncOut:
        """Read a contiguous owner-scoped page from the shared event spine."""

        if limit < 1 or limit > 200:
            raise ValueError("sync limit must be in [1, 200]")
        thread = ThreadRepository(self._db).get_owned_thread_or_404(
            tenant_id=tenant_id,
            owner_user_id=owner_user_id,
            thread_id=thread_id,
        )
        if after_sequence > int(thread.last_sequence):
            raise SyncCursorAhead("sync cursor is ahead of the authoritative stream")

        rows = (
            self._db.query(YoutabChatStreamEvent)
            .filter(
                YoutabChatStreamEvent.tenant_id == tenant_id,
                YoutabChatStreamEvent.thread_id == thread_id,
                YoutabChatStreamEvent.sequence > after_sequence,
            )
            .order_by(YoutabChatStreamEvent.sequence.asc())
            .limit(limit + 1)
            .all()
        )
        if after_sequence < int(thread.last_sequence) and not rows:
            raise StreamIntegrityError("conversation stream has a missing tail")
        expected = after_sequence + 1
        for row in rows:
            if row.sequence != expected:
                raise StreamIntegrityError("conversation stream has a sequence gap")
            expected += 1
        has_more = len(rows) > limit
        page = rows[:limit]
        events = [self._render_stream_event(row) for row in page]
        next_after = page[-1].sequence if page else after_sequence
        return ConversationSyncOut(
            thread_id=thread_id,
            lifecycle_state=thread.lifecycle_state,
            requested_after_sequence=after_sequence,
            last_sequence=thread.last_sequence,
            next_after_sequence=next_after,
            has_more=has_more,
            events=events,
        )

    def _erase_retrievable_content(
        self, *, tenant_id: str, thread_id: str, erased_at: datetime
    ) -> None:
        """Erase bodies and file references while retaining ordered shells."""

        message_ids = [
            row[0]
            for row in self._db.query(YoutabChatMessage.id)
            .filter(
                YoutabChatMessage.tenant_id == tenant_id,
                YoutabChatMessage.thread_id == thread_id,
            )
            .all()
        ]
        if message_ids:
            self._db.query(YoutabChatMessageFile).filter(
                YoutabChatMessageFile.tenant_id == tenant_id,
                YoutabChatMessageFile.message_id.in_(message_ids),
            ).delete(synchronize_session=False)
        self._db.query(YoutabChatMessage).filter(
            YoutabChatMessage.tenant_id == tenant_id,
            YoutabChatMessage.thread_id == thread_id,
        ).update(
            {
                YoutabChatMessage.content: None,
                YoutabChatMessage.model_provider: None,
                YoutabChatMessage.model_name: None,
                YoutabChatMessage.model_sovereignty_class: None,
                YoutabChatMessage.content_erased_at: erased_at,
            },
            synchronize_session=False,
        )

    def _render_stream_event(self, row: YoutabChatStreamEvent):
        """Resolve a shared position to its typed message or lifecycle shape."""

        if row.event_kind == "chat.message":
            message = (
                self._db.query(YoutabChatMessage)
                .filter(
                    YoutabChatMessage.id == row.event_ref,
                    YoutabChatMessage.tenant_id == row.tenant_id,
                    YoutabChatMessage.thread_id == row.thread_id,
                    YoutabChatMessage.sequence == row.sequence,
                )
                .one_or_none()
            )
            if message is None:
                raise StreamIntegrityError("message stream reference is missing")
            erased = message.content_erased_at is not None
            files = (
                []
                if erased
                else [
                    FileRef(file_id=file_row.id)
                    for file_row in self._db.query(YoutabChatMessageFile)
                    .filter(
                        YoutabChatMessageFile.tenant_id == row.tenant_id,
                        YoutabChatMessageFile.message_id == message.id,
                    )
                    .all()
                ]
            )
            return ConversationMessageEventOut(
                sequence=row.sequence,
                message=ChatMessageOut(
                    id=message.id,
                    thread_id=message.thread_id,
                    sequence=message.sequence,
                    role=message.role,
                    content=None if erased else message.content,
                    files=files,
                    content_erased=erased,
                    model_provider=None if erased else message.model_provider,
                    model_name=None if erased else message.model_name,
                    model_sovereignty_class=(None if erased else message.model_sovereignty_class),
                ),
            )

        lifecycle = (
            self._db.query(YoutabChatLifecycleEvent)
            .filter(
                YoutabChatLifecycleEvent.id == row.event_ref,
                YoutabChatLifecycleEvent.tenant_id == row.tenant_id,
                YoutabChatLifecycleEvent.thread_id == row.thread_id,
                YoutabChatLifecycleEvent.sequence == row.sequence,
            )
            .one_or_none()
        )
        if lifecycle is None:
            raise StreamIntegrityError("lifecycle stream reference is missing")
        return ConversationLifecycleEventOut(
            sequence=row.sequence,
            action=lifecycle.action,
            from_state=lifecycle.from_state,
            to_state=lifecycle.to_state,
            tombstone_id=lifecycle.tombstone_id,
            content_erased=bool(lifecycle.content_erased),
        )


def thread_out(row: YoutabChatThread) -> ChatThreadOut:
    """Convert an internal owner-bound row without exposing owner identity."""

    return ChatThreadOut(
        thread_id=row.id,
        title=row.title,
        lifecycle_state=row.lifecycle_state,
        last_sequence=row.last_sequence,
        tombstone_id=row.tombstone_id,
        content_erased=row.content_erased_at is not None,
    )


__all__ = [
    "ConversationLifecycleRepository",
    "LifecycleTransitionError",
    "StreamIntegrityError",
    "SyncCursorAhead",
    "thread_out",
]
