"""FastAPI dependency providers for the Layer-1 chat endpoint.

Per operator H2 (history) + H3 (executor) + H4 (selector) decisions
2026-06-10: every off-endpoint collaborator (history loader, model
selector, executor resolver, **message-repo factory** added 7.U.5) is
injected via ``Depends`` so tests substitute them without touching
production singletons.

7.U.4 update: :func:`get_history_loader` returns a real loader that
reads ``youtab_chat_message`` via :class:`MessageRepository`.

7.U.5 update (2026-06-10): adds :func:`get_message_repo_factory` so the
endpoint can persist (a) the inbound user message **before** invoking
the executor (operator Q2(a) durability lock — user data is never
coupled to AI success), and (b) the assistant message **after** the
final ``TokenFrame.done == True`` (operator Q3(a) — no partial-message
corruption per PHASE_07_U_DESIGN §7.5).

Four deps:

1. :func:`get_history_loader` — async ``(thread_id, tenant_id) ->
   list[ChatMessageOut]``. 7.U.4 swap.
2. :func:`get_model_selector` — process-level :class:`DefaultModelSelector`.
3. :func:`get_executor_resolver` — ``(model_identity) -> ExecutorProtocol``.
4. :func:`get_message_repo_factory` — yields a
   :class:`MessageRepoFactory` whose two methods open + commit + close
   their own DB session.

OWASP coverage:

* **A05 Security Misconfiguration.** Deps return real production
  collaborators by default; tests OPT-IN to mocks via
  ``app.dependency_overrides``.
* **A01 Access Control.** All persistence helpers take ``tenant_id``
  as a required argument; 7.U.4 repositories enforce the composite-FK
  tenant invariant structurally at the SQL boundary.
"""

from __future__ import annotations

import hashlib
from collections.abc import Awaitable, Callable, Sequence

from app.cognitive.model_router.models import ModelIdentity
from app.cognitive.model_router.protocols import DefaultModelSelector

from .executors.protocol import ExecutorProtocol
from .executors.registry import lookup as _registry_lookup
from .schemas import (
    ChatMessageOut,
    ChatThreadOut,
    ConversationSyncOut,
    FileRef,
)

# ---------------------------------------------------------------------------
# History loader (7.U.4 swap — real ``youtab_chat_message`` reads).
# ---------------------------------------------------------------------------


HistoryLoader = Callable[[str, str, str], Awaitable[list[ChatMessageOut]]]
"""Type alias: ``(thread_id, tenant_id, user_id) -> message history``.

7.U.4 default reads against ``youtab_chat_message`` with mandatory
``tenant_id`` + ``thread_id`` SQL filtering.
"""


async def _default_history_loader(
    thread_id: str, tenant_id: str, actor_user_id: str
) -> list[ChatMessageOut]:
    """Layer-1 default: read the real ``youtab_chat_message`` table."""
    from app.db.database import SessionLocal

    from .repositories import MessageRepository

    db = SessionLocal()
    try:
        return MessageRepository(db).load_thread_history(
            tenant_id=tenant_id,
            thread_id=thread_id,
            actor_user_id=actor_user_id,
        )
    finally:
        db.close()


def get_history_loader() -> HistoryLoader:
    """Return the production history loader.

    Tests override via:

        app.dependency_overrides[get_history_loader] = lambda: my_loader
    """
    return _default_history_loader


# ---------------------------------------------------------------------------
# Model selector singleton.
# ---------------------------------------------------------------------------


_SELECTOR_SINGLETON: DefaultModelSelector | None = None


def get_model_selector() -> DefaultModelSelector:
    """Return the process-level :class:`DefaultModelSelector` singleton."""
    global _SELECTOR_SINGLETON
    if _SELECTOR_SINGLETON is None:
        _SELECTOR_SINGLETON = DefaultModelSelector()
    return _SELECTOR_SINGLETON


# ---------------------------------------------------------------------------
# Executor resolver.
# ---------------------------------------------------------------------------


ExecutorResolver = Callable[[ModelIdentity], ExecutorProtocol]
"""Type alias: ``(model_identity) -> ExecutorProtocol``."""


def _default_executor_resolver(model_identity: ModelIdentity) -> ExecutorProtocol:
    """Default: delegate to the Cap-2 registry ``lookup``."""
    return _registry_lookup(model_identity)


def get_executor_resolver() -> ExecutorResolver:
    """Return a callable resolving ``ModelIdentity`` to an executor.

    Tests override via:

        app.dependency_overrides[get_executor_resolver] = lambda: my_resolver
    """
    return _default_executor_resolver


# ---------------------------------------------------------------------------
# Message-repo factory (7.U.5 — durability layer).
# ---------------------------------------------------------------------------


class MessageRepoFactory:
    """Persistence facade for the Layer-1 chat endpoint.

    Operator-locked durability semantics (Q2(a) + Q3(a) at 7.U.5 GO,
    2026-06-10):

    * :meth:`persist_user_message` is called BEFORE the executor is
      invoked. The user's question survives executor failure, page
      close, or browser crash — user data is structurally never
      coupled to AI success.
    * :meth:`persist_assistant_message` is called ONLY after a
      ``TokenFrame.done == True`` frame is observed. Mid-stream
      failure leaves the assistant row uncreated. PHASE_07_U_DESIGN
      §7.5 invariant.

    Each method opens and closes its own :class:`Session` so the
    endpoint code is session-agnostic and the SSE generator can call
    :meth:`persist_assistant_message` from inside the async stream
    without sharing a long-lived session.

    OWASP coverage:

    * **A01 cross-tenant insertion** — 7.U.4 ``MessageRepository``
      composite-FK enforcement applies; ``tenant_id`` is required on
      every method.
    * **A04 race condition** — 7.U.4 row-lock on the parent thread
      serializes concurrent appends.
    * **A08 partial-message integrity** — the assistant row is only
      committed after ``done=True`` is observed in the caller.
    """

    def __init__(self, session_factory=None) -> None:
        """Allow deterministic integration tests to inject an isolated DB."""

        if session_factory is None:
            from app.db.database import SessionLocal

            session_factory = SessionLocal
        self._session_factory = session_factory

    async def persist_user_message(
        self,
        *,
        tenant_id: str,
        thread_id: str,
        content: str | None,
        file_refs: Sequence[FileRef] = (),
        actor_user_id: str,
        require_first: bool = False,
    ) -> ChatMessageOut:
        """Insert the inbound user message + commit; return the persisted shape."""
        from .repositories import MessageRepository

        db = self._session_factory()
        try:
            row = MessageRepository(db).append_user_message(
                tenant_id=tenant_id,
                thread_id=thread_id,
                content=content,
                file_refs=file_refs,
                actor_user_id=actor_user_id,
                require_first=require_first,
            )
            db.commit()
            return ChatMessageOut(
                id=row.id,
                thread_id=row.thread_id,
                sequence=row.sequence,
                role=row.role,
                content=row.content,
                files=list(file_refs),
                model_provider=None,
                model_name=None,
                model_sovereignty_class=None,
                content_erased=False,
            )
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    async def persist_assistant_message(
        self,
        *,
        tenant_id: str,
        thread_id: str,
        content: str,
        model_provider: str,
        model_name: str,
        model_sovereignty_class: str,
        actor_user_id: str,
    ) -> ChatMessageOut:
        """Insert the assistant message + commit; return the persisted shape.

        Called only after ``TokenFrame.done == True`` per Q3(a).
        """
        from .repositories import MessageRepository

        db = self._session_factory()
        try:
            row = MessageRepository(db).append_assistant_message(
                tenant_id=tenant_id,
                thread_id=thread_id,
                content=content,
                model_provider=model_provider,
                model_name=model_name,
                model_sovereignty_class=model_sovereignty_class,
                actor_user_id=actor_user_id,
            )
            db.commit()
            return ChatMessageOut(
                id=row.id,
                thread_id=row.thread_id,
                sequence=row.sequence,
                role=row.role,
                content=row.content,
                files=[],
                model_provider=row.model_provider,
                model_name=row.model_name,
                model_sovereignty_class=row.model_sovereignty_class,
                content_erased=False,
            )
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()


_MESSAGE_REPO_FACTORY_SINGLETON: MessageRepoFactory | None = None


def get_message_repo_factory() -> MessageRepoFactory:
    """Return the process-level :class:`MessageRepoFactory` singleton.

    Stateless (no per-instance fields) so reuse is safe. Tests override
    via:

        app.dependency_overrides[get_message_repo_factory] = lambda: my_stub
    """
    global _MESSAGE_REPO_FACTORY_SINGLETON
    if _MESSAGE_REPO_FACTORY_SINGLETON is None:
        _MESSAGE_REPO_FACTORY_SINGLETON = MessageRepoFactory()
    return _MESSAGE_REPO_FACTORY_SINGLETON


class ConversationRepoFactory:
    """Transactional facade for owner-bound lifecycle and sync operations."""

    def __init__(self, session_factory=None) -> None:
        """Use production sessions by default and isolated sessions in tests."""

        if session_factory is None:
            from app.db.database import SessionLocal

            session_factory = SessionLocal
        self._session_factory = session_factory

    async def create_thread(
        self,
        *,
        tenant_id: str,
        owner_user_id: str,
        title: str | None,
        thread_id: str | None,
    ) -> ChatThreadOut:
        """Create and commit one owner-bound canonical Chat thread."""

        from .repositories import ConversationLifecycleRepository

        db = self._session_factory()
        try:
            result = ConversationLifecycleRepository(db).create_owned_thread(
                tenant_id=tenant_id,
                owner_user_id=owner_user_id,
                title=title,
                thread_id=thread_id,
            )
            db.commit()
            return result
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    async def list_threads(
        self,
        *,
        tenant_id: str,
        owner_user_id: str,
        include_deleted: bool,
        limit: int,
        offset: int,
    ) -> list[ChatThreadOut]:
        """Return only owner-scoped canonical threads."""
        from .repositories import ThreadRepository
        from .repositories.lifecycle import thread_out

        db = self._session_factory()
        try:
            rows = ThreadRepository(db).list_owned_threads(
                tenant_id=tenant_id,
                owner_user_id=owner_user_id,
                include_deleted=include_deleted,
                limit=limit,
                offset=offset,
            )
            return [thread_out(row) for row in rows]
        finally:
            db.close()

    async def resume_thread(
        self, *, tenant_id: str, owner_user_id: str, title: str | None
    ) -> ChatThreadOut:
        """Atomically resume the newest active thread or create exactly one.

        A deterministic owner key plus the thread primary key makes concurrent
        first-use and response-loss retries converge without host-model imports.
        """
        from sqlalchemy.exc import IntegrityError

        from .repositories import ConversationLifecycleRepository, ThreadRepository
        from .repositories.lifecycle import thread_out

        db = self._session_factory()
        try:
            rows = ThreadRepository(db).list_owned_threads(
                tenant_id=tenant_id,
                owner_user_id=owner_user_id,
                include_deleted=True,
                limit=200,
                offset=0,
            )
            candidate = next(
                (row for row in rows if row.lifecycle_state == "active"),
                next((row for row in rows if row.lifecycle_state == "archived"), None),
            )
            if candidate is not None:
                return thread_out(candidate)

            generation = sum(row.lifecycle_state == "deleted" for row in rows)
            canonical_id = (
                "home-"
                + hashlib.sha256(
                    f"{tenant_id}\x00{owner_user_id}\x00{generation}".encode()
                ).hexdigest()[:48]
            )
            try:
                result = ConversationLifecycleRepository(db).create_owned_thread(
                    tenant_id=tenant_id,
                    owner_user_id=owner_user_id,
                    title=title,
                    thread_id=canonical_id,
                )
                db.commit()
                return result
            except IntegrityError:
                db.rollback()
                row = ThreadRepository(db).get_owned_thread_or_404(
                    tenant_id=tenant_id,
                    owner_user_id=owner_user_id,
                    thread_id=canonical_id,
                )
                return thread_out(row)
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    async def apply_lifecycle(
        self,
        *,
        tenant_id: str,
        owner_user_id: str,
        thread_id: str,
        action: str,
        deletion_request_id: str | None,
    ) -> ChatThreadOut:
        """Commit one ordered lifecycle action and its erasure transaction."""

        from .repositories import ConversationLifecycleRepository

        db = self._session_factory()
        try:
            result = ConversationLifecycleRepository(db).apply_action(
                tenant_id=tenant_id,
                owner_user_id=owner_user_id,
                thread_id=thread_id,
                action=action,
                deletion_request_id=deletion_request_id,
            )
            db.commit()
            return result
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    async def sync(
        self,
        *,
        tenant_id: str,
        owner_user_id: str,
        thread_id: str,
        after_sequence: int,
        limit: int,
    ) -> ConversationSyncOut:
        """Read one owner-scoped sync page without mutating the database."""

        from .repositories import ConversationLifecycleRepository

        db = self._session_factory()
        try:
            return ConversationLifecycleRepository(db).sync(
                tenant_id=tenant_id,
                owner_user_id=owner_user_id,
                thread_id=thread_id,
                after_sequence=after_sequence,
                limit=limit,
            )
        finally:
            db.close()

    async def read_thread_language(
        self,
        *,
        tenant_id: str,
        owner_user_id: str,
        thread_id: str,
    ) -> str | None:
        """Return the thread's explicit language preference, or ``None``.

        Read-only and owner-scoped, like :meth:`sync`. ``None`` means the thread
        carries no explicit choice — which is a different fact from "prefers
        English", and only the explicit choice may outrank what the user writes.

        A missing or non-owned thread also yields ``None`` rather than raising:
        the caller is resolving a language, and the ownership error it would
        surface belongs to the message path that already checks it. Failing the
        turn here would turn a preference lookup into a second, redundant
        authorisation gate.
        """

        from .repositories import ConversationLifecycleRepository

        db = self._session_factory()
        try:
            return ConversationLifecycleRepository(db).read_language(
                tenant_id=tenant_id,
                owner_user_id=owner_user_id,
                thread_id=thread_id,
            )
        finally:
            db.close()

    async def ep0_thread_is_empty_and_owned(
        self,
        *,
        tenant_id: str,
        owner_user_id: str,
        thread_id: str,
    ) -> bool:
        """Authorize EP0 without loading conversation content.

        EP0 is literal zero-context inference, so a thread with any prior
        message belongs to EP1 or the legacy contextual path.  This performs
        one owner-scoped existence check and one indexed ``EXISTS`` query; it
        never loads message text and never writes.
        """

        from sqlalchemy import exists

        from .orm import YoutabChatMessage
        from .repositories import ThreadRepository

        db = self._session_factory()
        try:
            ThreadRepository(db).get_owned_thread_or_404(
                tenant_id=tenant_id,
                owner_user_id=owner_user_id,
                thread_id=thread_id,
            )
            has_messages = db.query(
                exists().where(
                    YoutabChatMessage.tenant_id == tenant_id,
                    YoutabChatMessage.thread_id == thread_id,
                )
            ).scalar()
            return not bool(has_messages)
        finally:
            db.close()

    async def write_thread_language(
        self,
        *,
        tenant_id: str,
        owner_user_id: str,
        thread_id: str,
        language: str | None,
    ) -> str | None:
        """Persist this thread's language preference and return what was stored.

        Mutating, so it follows the :meth:`apply_action` shape rather than the
        read shape: commit on success, roll back on anything else. ``None``
        clears the preference and hands the thread back to detection.
        """

        from .repositories import ConversationLifecycleRepository

        db = self._session_factory()
        try:
            stored = ConversationLifecycleRepository(db).write_language(
                tenant_id=tenant_id,
                owner_user_id=owner_user_id,
                thread_id=thread_id,
                language=language,
            )
            db.commit()
            return stored
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()


_CONVERSATION_REPO_FACTORY_SINGLETON: ConversationRepoFactory | None = None


def get_conversation_repo_factory() -> ConversationRepoFactory:
    """Return the stateless production lifecycle/sync persistence facade."""

    global _CONVERSATION_REPO_FACTORY_SINGLETON
    if _CONVERSATION_REPO_FACTORY_SINGLETON is None:
        _CONVERSATION_REPO_FACTORY_SINGLETON = ConversationRepoFactory()
    return _CONVERSATION_REPO_FACTORY_SINGLETON


__all__ = [
    "ConversationRepoFactory",
    "ExecutorResolver",
    "HistoryLoader",
    "MessageRepoFactory",
    "get_conversation_repo_factory",
    "get_executor_resolver",
    "get_history_loader",
    "get_message_repo_factory",
    "get_model_selector",
]
