"""Repository layer for Phase 7.U Layer 1 persistence.

Three repositories + the typed exceptions each raises:

* :class:`ThreadRepository` — tenant-scoped CRUD over
  ``youtab_chat_thread``; raises :class:`ThreadNotFound`.
* :class:`MessageRepository` — race-safe message append (row-lock on
  the parent thread, per operator Q1 (a) 2026-06-10) + history load
  ordered by ``sequence``; raises :class:`ContentOrFileRequired` and
  :class:`InvalidRoleError`.
* :class:`FileRefRepository` — three-way cross-tenant + cross-thread
  validation of inbound :class:`FileRef` lists; raises
  :class:`FileRefNotValid`.

ADD-1 module-boundary discipline: only stdlib + sqlalchemy +
``app.youtab_chat.orm`` + ``app.youtab_chat.schemas``. No host-
specific imports. The 7.U.6 AST guard passes cleanly.
"""

from __future__ import annotations

from .engine_calls import EngineCallRepository, record_engine_call
from .files import FileRefNotValid, FileRefRepository
from .lifecycle import (
    ConversationLifecycleRepository,
    LifecycleTransitionError,
    StreamIntegrityError,
    SyncCursorAhead,
)
from .messages import (
    ContentOrFileRequired,
    InvalidRoleError,
    MessageRepository,
    ThreadNotWritable,
)
from .threads import (
    ThreadNotFound,
    ThreadOwnershipRequired,
    ThreadRepository,
)

__all__ = [
    "ContentOrFileRequired",
    "ConversationLifecycleRepository",
    "EngineCallRepository",
    "FileRefNotValid",
    "FileRefRepository",
    "InvalidRoleError",
    "LifecycleTransitionError",
    "MessageRepository",
    "StreamIntegrityError",
    "SyncCursorAhead",
    "ThreadNotFound",
    "ThreadNotWritable",
    "ThreadOwnershipRequired",
    "ThreadRepository",
    "record_engine_call",
]
