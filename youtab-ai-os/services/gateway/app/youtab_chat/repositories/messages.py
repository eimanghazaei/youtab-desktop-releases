"""``MessageRepository`` — race-safe message append + history load.

Per PHASE_07_U_DESIGN §10.2 (Sub-req 1):

* ``sequence`` is the canonical sort key. ``created_at`` is recorded
  for telemetry but is NEVER used for ordering reconstruction.
* ``UNIQUE (thread_id, sequence)`` at the DB layer is the structural
  safety net under any race-mitigation choice.

**Race-mitigation choice (operator Q1 → (a), 2026-06-10):** row-lock on
the parent thread via ``SELECT ... FOR UPDATE``. Per-thread
serialization; cross-thread inserts stay parallel; no isolation-level
change required. Compatible with the existing connection pool.

⚠️ **Replication topology note (operator-required, Q1 addendum).** The
``FOR UPDATE`` lock is acquired on the PRIMARY connection only. If
future deployment introduces read replicas, repository writes MUST
continue to route to the primary; routing the SELECT-FOR-UPDATE to a
read replica would silently degrade the mitigation to "no lock" and
re-open the race window. Phase 9 inference cluster + replication
roll-out must honor this constraint; this comment is the canonical
record.

Per PHASE_07_U_DESIGN §3.2 + Q3 → (a): the "content OR at least one
file" invariant is **validate-before-insert** — :class:`ContentOrFileRequired`
is raised before any DB write when both ``content`` is None/empty
AND the file-refs list is empty. The endpoint maps this to HTTP 400
with a descriptive body (operator Q3 addendum).

OWASP coverage:

* **A01 cross-tenant.** Composite FK at the DB rejects cross-tenant
  inserts; this repository ALSO filters by ``tenant_id`` in every
  SELECT so a misrouted read returns 404, not someone else's data.
* **A03 injection.** SQLAlchemy parameterised queries only; the role
  CHECK constraint defense in depth is via :class:`InvalidRoleError`.
* **A04 race condition.** Row-lock per Q1 (a).
* **A08 integrity.** Single transaction wraps SELECT-FOR-UPDATE + allocation
  from the parent ``last_sequence`` + typed/shared-stream INSERTs; on commit
  failure nothing leaks.
* **A09 logging.** Repository never logs message content or file
  metadata; only tenant_id + thread_id + (on error) constraint name.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from app.youtab_chat.orm import (
    _ROLE_VALUES,
    YoutabChatMessage,
    YoutabChatMessageFile,
    YoutabChatStreamEvent,
    YoutabChatThread,
)
from app.youtab_chat.schemas import ChatMessageOut, FileRef
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

# ---------------------------------------------------------------------------
# Repository-level exceptions.
# ---------------------------------------------------------------------------


class ContentOrFileRequired(ValueError):  # noqa: N818 - stable public exception name
    """The "content OR at least one file" invariant was breached.

    Per operator Q3 (a) the endpoint maps this to HTTP 400 with a
    body that names which field was missing. Q3 addendum requires the
    400 detail include both field names so the client knows the
    invariant shape ("content is null and files is empty").
    """

    def __init__(self) -> None:
        super().__init__(
            "youtab_chat message requires either non-empty 'content' "
            "or at least one entry in 'files'"
        )


class InvalidRoleError(ValueError):
    """The role value violates the DB-level CHECK constraint.

    Defense in depth: the role CHECK at
    ``orm.py:174-177`` already rejects bad values at INSERT time; this
    exception is raised when the repository catches the resulting
    :class:`IntegrityError` so callers see a typed error instead of a
    generic DB error.
    """

    def __init__(self, role: str) -> None:
        self.role = role
        super().__init__(f"role {role!r} not in allowed values {_ROLE_VALUES!r}")


class ThreadNotWritable(RuntimeError):  # noqa: N818 - stable domain exception name
    """The conversation is archived or deleted and rejects new messages."""

    def __init__(self, state: str) -> None:
        self.state = state
        super().__init__(f"conversation is not writable in state {state!r}")


# ---------------------------------------------------------------------------
# Repository.
# ---------------------------------------------------------------------------


class MessageRepository:
    """Race-safe append + canonical-ordered history load.

    Stateless beyond the injected :class:`Session`.
    """

    def __init__(self, db: Session) -> None:
        self._db = db

    # ---- append (user) ---------------------------------------------------

    def append_user_message(
        self,
        *,
        tenant_id: str,
        thread_id: str,
        content: str | None,
        file_refs: Sequence[FileRef] = (),
        actor_user_id: str | None = None,
        require_first: bool = False,
    ) -> YoutabChatMessage:
        """Append a ``role='user'`` message, race-safe per Q1 (a).

        Validates Q3 (a) "content OR file" invariant BEFORE any DB
        write. Returns the persisted :class:`YoutabChatMessage`.
        """
        self._validate_content_or_file_required(content=content, file_refs=file_refs)
        return self._append(
            tenant_id=tenant_id,
            thread_id=thread_id,
            role="user",
            content=content,
            file_refs=file_refs,
            model_provider=None,
            model_name=None,
            model_sovereignty_class=None,
            actor_user_id=actor_user_id,
            require_first=require_first,
        )

    # ---- append (assistant) ----------------------------------------------

    def append_assistant_message(
        self,
        *,
        tenant_id: str,
        thread_id: str,
        content: str,
        model_provider: str,
        model_name: str,
        model_sovereignty_class: str,
        actor_user_id: str | None = None,
    ) -> YoutabChatMessage:
        """Append a ``role='assistant'`` message with per-message model identity.

        Assistant messages always carry text content (no file
        attachments in Layer 1) and always carry the model triplet —
        the per-message identity slot from migration 0032.
        """
        if not content or not content.strip():
            raise ContentOrFileRequired()
        return self._append(
            tenant_id=tenant_id,
            thread_id=thread_id,
            role="assistant",
            content=content,
            file_refs=(),
            model_provider=model_provider,
            model_name=model_name,
            model_sovereignty_class=model_sovereignty_class,
            actor_user_id=actor_user_id,
        )

    # ---- read (history) --------------------------------------------------

    def load_thread_history(
        self,
        *,
        tenant_id: str,
        thread_id: str,
        actor_user_id: str | None = None,
    ) -> list[ChatMessageOut]:
        """Load the full history of a thread, ordered by ``sequence``.

        Replaces the 7.U.3 stub at ``deps._empty_history_loader``.
        Tenant-scoped: rows are filtered by ``tenant_id`` even though
        the composite FK already rejects cross-tenant writes — defense
        in depth at the read path means a misconfigured request never
        surfaces another tenant's history.

        Returns an empty list if the thread does not exist OR has no
        messages — same 404-by-emptiness shape so the caller does not
        need to special-case existence.
        """
        if actor_user_id is not None:
            from .threads import ThreadRepository

            ThreadRepository(self._db).get_owned_thread_or_404(
                tenant_id=tenant_id,
                owner_user_id=actor_user_id,
                thread_id=thread_id,
            )
        query = self._db.query(YoutabChatMessage).filter(
            YoutabChatMessage.tenant_id == tenant_id,
            YoutabChatMessage.thread_id == thread_id,
        )
        rows = query.order_by(YoutabChatMessage.sequence.asc()).all()
        out: list[ChatMessageOut] = []
        for row in rows:
            erased = row.content_erased_at is not None
            file_refs = (
                []
                if erased
                else self._load_files_for_message(tenant_id=tenant_id, message_id=row.id)
            )
            out.append(
                ChatMessageOut(
                    id=row.id,
                    thread_id=row.thread_id,
                    sequence=row.sequence,
                    role=row.role,
                    content=None if erased else row.content,
                    files=file_refs,
                    content_erased=erased,
                    model_provider=row.model_provider,
                    model_name=row.model_name,
                    model_sovereignty_class=row.model_sovereignty_class,
                )
            )
        return out

    # ---- internals -------------------------------------------------------

    def _append(
        self,
        *,
        tenant_id: str,
        thread_id: str,
        role: str,
        content: str | None,
        file_refs: Sequence[FileRef],
        model_provider: str | None,
        model_name: str | None,
        model_sovereignty_class: str | None,
        actor_user_id: str | None = None,
        require_first: bool = False,
    ) -> YoutabChatMessage:
        """Race-safe append via per-thread row-lock (Q1 (a))."""
        # ---- Step 1: row-lock the parent thread (FOR UPDATE) ------------
        # Per-thread serialization without touching cross-thread inserts.
        # IMPORTANT: this must run on the primary, NOT a read replica
        # (see module docstring Replication topology note).
        thread = (
            self._db.query(YoutabChatThread)
            .filter(
                YoutabChatThread.id == thread_id,
                YoutabChatThread.tenant_id == tenant_id,
            )
            .with_for_update()
            .one_or_none()
        )
        if thread is None:
            from .threads import (
                ThreadNotFound,
            )

            raise ThreadNotFound(thread_id)

        if actor_user_id is not None:
            from .threads import ThreadOwnershipRequired

            if thread.owner_user_id is None:
                raise ThreadOwnershipRequired(thread_id)
            if thread.owner_user_id != actor_user_id:
                from .threads import ThreadNotFound

                raise ThreadNotFound(thread_id)
        if thread.lifecycle_state != "active":
            raise ThreadNotWritable(str(thread.lifecycle_state))

        if require_first and thread.last_sequence != -1:
            raise ThreadNotWritable("managed_read_already_used")

        # ---- Step 2: allocate one shared message/lifecycle position -----
        next_seq = int(thread.last_sequence) + 1
        thread.last_sequence = next_seq

        # ---- Step 3: insert the message row -----------------------------
        message_id = _new_id()
        self._db.add(
            YoutabChatStreamEvent(
                id=f"msg-{message_id}",
                thread_id=thread_id,
                tenant_id=tenant_id,
                sequence=next_seq,
                event_kind="chat.message",
                event_ref=message_id,
            )
        )
        message = YoutabChatMessage(
            id=message_id,
            thread_id=thread_id,
            tenant_id=tenant_id,
            sequence=next_seq,
            role=role,
            content=content,
            model_provider=model_provider,
            model_name=model_name,
            model_sovereignty_class=model_sovereignty_class,
        )
        self._db.add(message)

        # ---- Step 4: attach file rows (if any) --------------------------
        # File rows ride the same transaction as the parent message; an
        # IntegrityError on any insert aborts the whole append.
        for ref in file_refs:
            self._db.add(
                YoutabChatMessageFile(
                    # P1/Cap-1 intent (schemas.py:103): FileRef.file_id
                    # IS the youtab_chat_message_file PK so subsequent
                    # FileRefRepository lookups by id match. Stub
                    # metadata until 7.U.5 upload service.
                    id=ref.file_id,
                    message_id=message.id,
                    tenant_id=tenant_id,
                    storage_ref=ref.file_id,
                    file_name=f"file_{ref.file_id}",
                    file_size=0,
                    file_type="application/octet-stream",
                )
            )

        # ---- Step 5: flush + translate IntegrityError to typed errors ---
        try:
            self._db.flush()
        except IntegrityError as exc:
            # Defense in depth: the role CHECK at orm.py:174 already
            # rejected the bad role; we surface a typed exception so
            # callers cannot mistake it for a generic DB outage.
            if "ck_youtab_chat_message_role" in str(exc.orig).lower():
                raise InvalidRoleError(role) from exc
            raise

        return message

    def _load_files_for_message(self, *, tenant_id: str, message_id: str) -> list[FileRef]:
        rows = (
            self._db.query(YoutabChatMessageFile)
            .filter(
                YoutabChatMessageFile.tenant_id == tenant_id,
                YoutabChatMessageFile.message_id == message_id,
            )
            .order_by(YoutabChatMessageFile.created_at.asc())
            .all()
        )
        return [FileRef(file_id=row.id) for row in rows]

    @staticmethod
    def _validate_content_or_file_required(
        *, content: str | None, file_refs: Sequence[FileRef]
    ) -> None:
        """Q3 (a) — validate-before-insert.

        The invariant is a data property, not a state property — no DB
        round-trip needed to evaluate it.
        """
        has_content = content is not None and content.strip() != ""
        has_file = len(file_refs) > 0
        if not has_content and not has_file:
            raise ContentOrFileRequired()


def _new_id() -> str:
    """Return a fresh 32-char hex id (fits the 64-char PK columns)."""
    return uuid.uuid4().hex


__all__ = [
    "ContentOrFileRequired",
    "InvalidRoleError",
    "MessageRepository",
    "ThreadNotWritable",
]
