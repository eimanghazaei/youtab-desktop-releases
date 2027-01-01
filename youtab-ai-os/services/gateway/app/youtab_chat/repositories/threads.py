"""``ThreadRepository`` — tenant-scoped CRUD over ``youtab_chat_thread``.

Per PHASE_07_U_DESIGN §10.3 every SELECT filters by ``tenant_id``;
non-matching rows return 404 (NOT 403) so existence is never leaked
across tenants. Composite-FK protection at the message + file layers
(7.U.1 ORM ``orm.py:159-164`` and ``226-231``) means a misrouted
INSERT into another tenant's thread is also rejected structurally at
the DB.

OWASP coverage:

* **A01 Access control.** Every public method takes ``tenant_id`` as a
  required argument and filters by it. ``get_thread_or_404`` raises
  :class:`ThreadNotFound` (mapped to HTTP 404) — never 403, never any
  other code that would distinguish "exists in another tenant" from
  "does not exist".
* **A03 Injection.** SQLAlchemy parameterised queries only.
* **A09 Logging failures.** Errors carry only ``tenant_id`` /
  ``thread_id`` + the constraint name. Never thread titles, never
  message contents (this repository doesn't touch messages anyway).
"""

from __future__ import annotations

import uuid

from app.youtab_chat.orm import YoutabChatThread
from sqlalchemy.orm import Session


class ThreadNotFound(LookupError):  # noqa: N818 - stable public exception name
    """The ``(tenant_id, thread_id)`` pair has no matching row.

    Maps to HTTP 404 in the endpoint. Carries only the requested
    ``thread_id`` (not the tenant_id — already in the request context)
    so error logs do not leak the cross-tenant existence question.
    """

    def __init__(self, thread_id: str) -> None:
        self.thread_id = thread_id
        super().__init__(f"thread not found: {thread_id!r}")


class ThreadOwnershipRequired(PermissionError):  # noqa: N818 - stable domain exception name
    """A legacy thread has no verified human owner and cannot be mutated."""

    def __init__(self, thread_id: str) -> None:
        self.thread_id = thread_id
        super().__init__(f"thread ownership is not established: {thread_id!r}")


class ThreadRepository:
    """Tenant-scoped CRUD over ``youtab_chat_thread``.

    The repository is stateless beyond the injected :class:`Session`;
    callers are responsible for the session lifecycle (open + commit +
    close). This keeps the repository test-friendly and lets the
    endpoint layer wrap multi-repo operations in a single transaction.
    """

    def __init__(self, db: Session) -> None:
        self._db = db

    # ---- create ----------------------------------------------------------

    def create_thread(
        self,
        *,
        tenant_id: str,
        title: str | None = None,
        thread_id: str | None = None,
        owner_user_id: str | None = None,
    ) -> YoutabChatThread:
        """Insert a new thread row and return it.

        ``thread_id`` is auto-generated if not supplied; tests use the
        explicit form to make assertions predictable.
        """
        thread = YoutabChatThread(
            id=thread_id or _new_id(),
            tenant_id=tenant_id,
            title=title,
            owner_user_id=owner_user_id,
        )
        self._db.add(thread)
        self._db.flush()  # populate server defaults without committing
        return thread

    # ---- read ------------------------------------------------------------

    def get_thread_or_404(self, *, tenant_id: str, thread_id: str) -> YoutabChatThread:
        """Return the thread row or raise :class:`ThreadNotFound`.

        A01: the filter is `(id=, tenant_id=)` — a thread that exists
        in another tenant returns 404 just like a non-existent one.
        Never 403; never leak the cross-tenant existence question.
        """
        row = (
            self._db.query(YoutabChatThread)
            .filter(
                YoutabChatThread.id == thread_id,
                YoutabChatThread.tenant_id == tenant_id,
            )
            .one_or_none()
        )
        if row is None:
            raise ThreadNotFound(thread_id)
        return row

    def get_owned_thread_or_404(
        self, *, tenant_id: str, owner_user_id: str, thread_id: str, lock: bool = False
    ) -> YoutabChatThread:
        """Return a thread only when tenant and authenticated owner both match.

        Ownership mismatch uses the same not-found shape as tenant mismatch so
        callers cannot probe another person's conversation identifiers.
        Legacy rows with no owner fail closed via :class:`ThreadOwnershipRequired`.
        """

        query = self._db.query(YoutabChatThread).filter(
            YoutabChatThread.id == thread_id,
            YoutabChatThread.tenant_id == tenant_id,
        )
        if lock:
            query = query.with_for_update()
        row = query.one_or_none()
        if row is None:
            raise ThreadNotFound(thread_id)
        if row.owner_user_id is None:
            raise ThreadOwnershipRequired(thread_id)
        if row.owner_user_id != owner_user_id:
            raise ThreadNotFound(thread_id)
        return row

    def list_threads_for_tenant(
        self,
        *,
        tenant_id: str,
        limit: int = 50,
        offset: int = 0,
    ) -> list[YoutabChatThread]:
        """List threads for the tenant, newest-first by ``created_at``.

        ``id.desc()`` is a deterministic secondary sort key: when two rows
        share the same ``created_at`` — routine under SQLite's 1-second
        ``CURRENT_TIMESTAMP`` resolution, and possible under Postgres when
        inserts land in the same transaction/instant — the primary key breaks
        the tie so row order is stable and reproducible instead of
        engine-dependent. Mirrors :meth:`list_owned_threads`.
        """
        if limit < 1 or limit > 200:
            raise ValueError(f"limit out of range [1, 200]: {limit}")
        if offset < 0:
            raise ValueError(f"offset must be >= 0: {offset}")
        return (
            self._db.query(YoutabChatThread)
            .filter(YoutabChatThread.tenant_id == tenant_id)
            .order_by(
                YoutabChatThread.created_at.desc(),
                YoutabChatThread.id.desc(),
            )
            .limit(limit)
            .offset(offset)
            .all()
        )

    def list_owned_threads(
        self,
        *,
        tenant_id: str,
        owner_user_id: str,
        include_deleted: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> list[YoutabChatThread]:
        """List only an authenticated owner's threads, newest activity first."""
        if limit < 1 or limit > 200 or offset < 0:
            raise ValueError("invalid pagination")
        query = self._db.query(YoutabChatThread).filter(
            YoutabChatThread.tenant_id == tenant_id,
            YoutabChatThread.owner_user_id == owner_user_id,
        )
        if not include_deleted:
            query = query.filter(YoutabChatThread.lifecycle_state != "deleted")
        return (
            query.order_by(
                YoutabChatThread.updated_at.desc().nullslast(),
                YoutabChatThread.created_at.desc(),
                YoutabChatThread.id.desc(),
            )
            .limit(limit)
            .offset(offset)
            .all()
        )


def _new_id() -> str:
    """Return a fresh 32-char hex thread id (fits the 64-char PK column)."""
    return uuid.uuid4().hex


__all__ = ["ThreadNotFound", "ThreadOwnershipRequired", "ThreadRepository"]
