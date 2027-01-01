"""``FileRefRepository`` — cross-tenant + cross-thread file-ref validation.

Closes the Cap 1 ``TODO(7.U.4)`` markers at
``app/youtab_chat/schemas.py:155-163``: every inbound :class:`FileRef`
must reference a file that (a) exists, (b) belongs to the requesting
tenant, and (c) is attached to a message in the parent thread. The
three-way check is enforced BEFORE the message-append transaction so a
cross-tenant or cross-thread reference can never flow into a write.

OWASP coverage:

* **A01 Access control.** A tenant cannot reference another tenant's
  file even if it knows the ``file_id`` value. The three-way SELECT
  filters by ``tenant_id`` and joins through ``youtab_chat_message``
  to require a same-thread relationship.
* **A03 Injection.** SQLAlchemy parameterised queries throughout.
* **A09 Logging failures.** :class:`FileRefNotValid` carries only the
  offending ``file_id`` (already user-supplied so no new info leak)
  and the failure ``kind`` — ``not_found`` (covering both "row absent"
  and "row in different tenant" per OWASP A01 collapse) or
  ``wrong_thread`` (same-tenant info OK to disclose). Never
  file_name / file_size / storage_ref.
"""
from __future__ import annotations

from typing import Sequence

from sqlalchemy.orm import Session

from app.youtab_chat.orm import YoutabChatMessage, YoutabChatMessageFile
from app.youtab_chat.schemas import FileRef


class FileRefNotValid(LookupError):
    """A submitted :class:`FileRef` failed validation.

    ``kind`` is one of (operator-locked 2026-06-10 — OWASP A01):

    * ``"not_found"`` — row does NOT exist OR exists in a different
      tenant. The two cases are **deliberately collapsed**: surfacing
      ``"wrong_tenant"`` as a distinct outcome leaks the cross-tenant
      existence question ("does file_id X exist anywhere?"), so the
      repository treats both as the same outcome. The endpoint maps
      both to HTTP 400.
    * ``"wrong_thread"`` — row exists in the **same tenant** but is
      attached to a different thread. Same-tenant existence is
      already known to the caller (they own the data), so the
      distinction is safe to disclose for usability.

    The endpoint maps every kind to HTTP 400 with a generic detail
    body that names the offending ``file_id`` (already client-supplied)
    but NOT the failure kind. The ``kind`` attribute is for
    server-side logs only.
    """

    def __init__(self, *, file_id: str, kind: str) -> None:
        self.file_id = file_id
        self.kind = kind
        super().__init__(f"file_ref invalid file_id={file_id!r} kind={kind!r}")


class FileRefRepository:
    """Three-way validation for inbound :class:`FileRef` lists."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def validate_for_thread(
        self,
        *,
        tenant_id: str,
        thread_id: str,
        file_refs: Sequence[FileRef],
    ) -> None:
        """Validate every ``FileRef`` in the list or raise.

        Returns ``None`` on success. Raises :class:`FileRefNotValid` on
        the first offending ref (fail-fast — the endpoint surfaces one
        400 per request rather than batching).
        """
        if not file_refs:
            return
        for ref in file_refs:
            self._check_one(
                tenant_id=tenant_id, thread_id=thread_id, file_ref=ref
            )

    def _check_one(
        self,
        *,
        tenant_id: str,
        thread_id: str,
        file_ref: FileRef,
    ) -> None:
        """Three-way SELECT: exists + tenant match + thread match."""
        # Step 1: existence + tenant match in a single query. Per
        # operator OWASP A01 (2026-06-10): cross-tenant existence
        # disclosure is unsafe, so the lookup filters by tenant_id at
        # the SQL boundary and a missing row means "not found in this
        # tenant" — indistinguishable from "does not exist anywhere".
        row = (
            self._db.query(YoutabChatMessageFile)
            .filter(
                YoutabChatMessageFile.id == file_ref.file_id,
                YoutabChatMessageFile.tenant_id == tenant_id,
            )
            .one_or_none()
        )
        if row is None:
            raise FileRefNotValid(file_id=file_ref.file_id, kind="not_found")

        # Step 2: thread match — join through youtab_chat_message.
        message = (
            self._db.query(YoutabChatMessage)
            .filter(
                YoutabChatMessage.id == row.message_id,
                YoutabChatMessage.tenant_id == tenant_id,
            )
            .one_or_none()
        )
        if message is None or message.thread_id != thread_id:
            raise FileRefNotValid(file_id=file_ref.file_id, kind="wrong_thread")


__all__ = ["FileRefNotValid", "FileRefRepository"]
