"""SQLAlchemy ORM models for the Phase 7.U Layer 1 chat schema.

Three tables mirroring migration 0032:

* :class:`YoutabChatThread`        — conversation thread (one per chat session)
* :class:`YoutabChatStreamEvent`   — shared message/lifecycle sequence spine
* :class:`YoutabChatLifecycleEvent` — archive/restore/erasure evidence
* :class:`YoutabChatMessage`       — one row per message (user/assistant/system)
* :class:`YoutabChatMessageFile`   — file attachments (multimodal C1 slot)

Architectural decisions reflected here (from ADR 0017 + the architecture
review pass on 2026-05-28 that adopted P1, P2, P3, P4):

* ``content`` is NULLABLE on YoutabChatMessage (P1 multimodal slot —
  file-only messages have content=NULL, not content='').
* Composite FK ``(thread_id, tenant_id)`` -> thread on every child,
  with parent-side UNIQUE(id, tenant_id). DB-level cross-tenant
  consistency invariant (P2 security proof — structural close of the
  a2e9673 read-leak class).
* ``tenant_id`` is a plain ``String(length=64)`` column, NOT a foreign
  key into a host-owned tenants table. Portability primary, clean
  rollback secondary (P3).
* File-attachment metadata columns (``storage_ref``, ``file_name``,
  ``file_size``, ``file_type``) are NOT NULL — inverse of content.
* The semantic invariant "message must have content OR at least one
  file attachment" is enforced in the repository layer (Phase 7.U.4),
  NOT in the DB — keeping the schema rollback clean (no cross-table
  trigger).
* Race-condition mitigation on sequence assignment is implementation-
  time in 7.U.4 (serializable txn + row-lock OR retry-on-conflict);
  the schema is mitigation-neutral (P4) — the UNIQUE index
  ``ux_youtab_chat_message_thread_id_sequence`` is the safety net for
  both shapes.

Lives in the portable module (:mod:`app.youtab_chat`) per the
host-agnostic principle from ADR 0017 decision 2; the chat module's
ORM travels with the module to YoutabSocial without a host-side
``app/db/`` dependency.
"""

from __future__ import annotations

from app.db.database import Base
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)

# ---------------------------------------------------------------------------
# Canonical role values (mirrored to migration 0032's CHECK constraint).
# Three-way lockstep enforced by tests/migrations/test_0032_youtab_chat.py:
# this constant, the migration's CHECK literal, and the 7.U.2 Pydantic
# enum must agree.
# ---------------------------------------------------------------------------
_ROLE_VALUES: tuple[str, ...] = ("assistant", "system", "user")


def _role_check_expression() -> str:
    """Build ``role IN ('assistant', 'system', 'user')`` sorted for stability."""
    quoted = ", ".join(f"'{v}'" for v in sorted(_ROLE_VALUES))
    return f"role IN ({quoted})"


# ---------------------------------------------------------------------------
# Engine-call outcomes. Every one of these except ``answered`` is a call the
# provider charged for and the old code recorded nowhere — which is the whole
# reason YoutabChatEngineCall exists. They are enumerated rather than free text
# so a cost report can GROUP BY them and get the same buckets every time.
# ---------------------------------------------------------------------------
ENGINE_CALL_OUTCOMES: tuple[str, ...] = (
    #: Clean finish, assistant row persisted.
    "answered",
    #: Client went away mid-stream (tab closed, Cancel pressed). Still billed.
    "cancelled",
    #: Stream ended with no terminal frame, or the answer was whitespace only.
    "empty",
    #: Provider or transport error. `http_status` / `failure_kind` say which.
    "failed",
    #: Provider returned a proposal, but code refused it as an unverified task.
    "refused",
    #: Hidden reasoning consumed the entire completion budget. The most
    #: expensive way to receive nothing, and previously the most invisible.
    "reasoning_only",
)


def _engine_call_outcome_check_expression() -> str:
    """Build ``outcome IN (...)`` sorted for stability across migrations."""
    quoted = ", ".join(f"'{v}'" for v in sorted(ENGINE_CALL_OUTCOMES))
    return f"outcome IN ({quoted})"


class YoutabChatThread(Base):
    """One row per chat thread.

    A thread is the persistence boundary for an ordered series of messages
    plus file attachments. Tenant scoping is by ``tenant_id`` column;
    cross-tenant row consistency is structurally enforced by the composite
    FK on :class:`YoutabChatMessage` referencing ``(id, tenant_id)``.
    """

    __tablename__ = "youtab_chat_thread"

    id = Column(String(length=64), primary_key=True)
    tenant_id = Column(String(length=64), nullable=False)
    title = Column(String(length=255), nullable=True)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    updated_at = Column(DateTime(timezone=True), nullable=True)
    owner_user_id = Column(String(length=64), nullable=True)
    lifecycle_state = Column(String(length=16), nullable=False, server_default="active")
    last_sequence = Column(Integer, nullable=False, server_default="-1")
    archived_at = Column(DateTime(timezone=True), nullable=True)
    deleted_at = Column(DateTime(timezone=True), nullable=True)
    tombstone_id = Column(String(length=64), nullable=True)
    content_erased_at = Column(DateTime(timezone=True), nullable=True)
    # B3: explicit per-thread language (BCP 47), rule 2 of the resolver in
    # app.i18n.resolver. NULL means the thread has no explicit choice, so the
    # turn is resolved from the message itself and then the platform default.
    language = Column(String(length=16), nullable=True)
    schema_version = Column(
        Integer,
        nullable=False,
        server_default="1",
    )

    __table_args__ = (
        # P2 FK target: child YoutabChatMessage references
        # (thread_id, tenant_id) -> (id, tenant_id), so this column pair
        # must be uniquely indexed on the parent side.
        UniqueConstraint(
            "id",
            "tenant_id",
            name="uq_youtab_chat_thread_id_tenant",
        ),
        Index(
            "ix_youtab_chat_thread_tenant_created",
            "tenant_id",
            "created_at",
        ),
        Index(
            "ix_youtab_chat_thread_owner_state",
            "tenant_id",
            "owner_user_id",
            "lifecycle_state",
        ),
        CheckConstraint(
            "lifecycle_state IN ('active', 'archived', 'deleted')",
            name="ck_youtab_chat_thread_lifecycle_state",
        ),
        CheckConstraint(
            "last_sequence >= -1",
            name="ck_youtab_chat_thread_last_sequence",
        ),
        CheckConstraint(
            "(lifecycle_state = 'deleted' AND deleted_at IS NOT NULL "
            "AND tombstone_id IS NOT NULL AND content_erased_at IS NOT NULL) "
            "OR (lifecycle_state != 'deleted' AND deleted_at IS NULL "
            "AND tombstone_id IS NULL AND content_erased_at IS NULL)",
            name="ck_youtab_chat_thread_tombstone_shape",
        ),
    )


class YoutabChatStreamEvent(Base):
    """One authoritative position on a thread's shared ordered stream.

    Message and lifecycle repositories allocate this row while holding the
    parent-thread lock.  ``UNIQUE(thread_id, sequence)`` prevents either event
    family from occupying the same continuity position.
    """

    __tablename__ = "youtab_chat_stream_event"

    id = Column(String(length=64), primary_key=True)
    thread_id = Column(String(length=64), nullable=False)
    tenant_id = Column(String(length=64), nullable=False)
    sequence = Column(Integer, nullable=False)
    event_kind = Column(String(length=32), nullable=False)
    event_ref = Column(String(length=64), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    schema_version = Column(Integer, nullable=False, server_default="2")

    __table_args__ = (
        ForeignKeyConstraint(
            ["thread_id", "tenant_id"],
            ["youtab_chat_thread.id", "youtab_chat_thread.tenant_id"],
            name="fk_youtab_chat_stream_event_thread_tenant",
            ondelete="CASCADE",
            # ON UPDATE too, or the tenant inside this composite key can
            # never change: moving a thread breaks the reference from its
            # own rows, in either order. Migration 0065 adds it to the
            # database; without it here `alembic check` sees drift and the
            # next autogenerate takes it straight back out.
            onupdate="CASCADE",
        ),
        UniqueConstraint(
            "thread_id",
            "sequence",
            name="uq_youtab_chat_stream_event_thread_sequence",
        ),
        UniqueConstraint(
            "tenant_id",
            "event_kind",
            "event_ref",
            name="uq_youtab_chat_stream_event_ref",
        ),
        CheckConstraint(
            "event_kind IN ('chat.message', 'chat.lifecycle')",
            name="ck_youtab_chat_stream_event_kind",
        ),
        Index(
            "ix_youtab_chat_stream_event_tenant_thread_sequence",
            "tenant_id",
            "thread_id",
            "sequence",
        ),
    )


class YoutabChatLifecycleEvent(Base):
    """Immutable lifecycle transition attached to the shared stream spine."""

    __tablename__ = "youtab_chat_lifecycle_event"

    id = Column(String(length=64), primary_key=True)
    thread_id = Column(String(length=64), nullable=False)
    tenant_id = Column(String(length=64), nullable=False)
    sequence = Column(Integer, nullable=False)
    action = Column(String(length=16), nullable=False)
    from_state = Column(String(length=16), nullable=False)
    to_state = Column(String(length=16), nullable=False)
    reason = Column(String(length=32), nullable=True)
    authorization_ref = Column(String(length=256), nullable=True)
    actor_user_id = Column(String(length=64), nullable=False)
    tombstone_id = Column(String(length=64), nullable=True)
    content_erased = Column(Integer, nullable=False, server_default="0")
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    schema_version = Column(Integer, nullable=False, server_default="2")

    __table_args__ = (
        ForeignKeyConstraint(
            ["thread_id", "tenant_id"],
            ["youtab_chat_thread.id", "youtab_chat_thread.tenant_id"],
            name="fk_youtab_chat_lifecycle_event_thread_tenant",
            ondelete="CASCADE",
            # ON UPDATE too, or the tenant inside this composite key can
            # never change: moving a thread breaks the reference from its
            # own rows, in either order. Migration 0065 adds it to the
            # database; without it here `alembic check` sees drift and the
            # next autogenerate takes it straight back out.
            onupdate="CASCADE",
        ),
        UniqueConstraint(
            "thread_id",
            "sequence",
            name="uq_youtab_chat_lifecycle_event_thread_sequence",
        ),
        CheckConstraint(
            "action IN ('archive', 'unarchive', 'delete')",
            name="ck_youtab_chat_lifecycle_event_action",
        ),
        CheckConstraint(
            "from_state IN ('active', 'archived') AND "
            "to_state IN ('active', 'archived', 'deleted')",
            name="ck_youtab_chat_lifecycle_event_states",
        ),
        CheckConstraint(
            "(action = 'delete' AND to_state = 'deleted' AND tombstone_id IS NOT NULL "
            "AND authorization_ref IS NOT NULL AND content_erased = 1) OR "
            "(action != 'delete' AND tombstone_id IS NULL AND content_erased = 0)",
            name="ck_youtab_chat_lifecycle_event_erasure_shape",
        ),
        Index(
            "ix_youtab_chat_lifecycle_event_tenant_thread_sequence",
            "tenant_id",
            "thread_id",
            "sequence",
        ),
    )


class YoutabChatMessage(Base):
    """One row per chat message.

    P1: ``content`` is NULLABLE — a file-only message (multimodal C1
    slot) has ``content=None`` and one or more rows in
    ``youtab_chat_message_file``.

    P2: ``(thread_id, tenant_id)`` is a composite FK to
    ``(youtab_chat_thread.id, youtab_chat_thread.tenant_id)``; the DB
    rejects any INSERT whose ``tenant_id`` diverges from the parent
    thread's ``tenant_id``.

    SLOT-L1 #1: per-message model identity is captured via
    ``model_provider``, ``model_name``, ``model_sovereignty_class``
    (assistant rows fill them; user/system rows leave them NULL).
    """

    __tablename__ = "youtab_chat_message"

    id = Column(String(length=64), primary_key=True)
    thread_id = Column(String(length=64), nullable=False)
    tenant_id = Column(String(length=64), nullable=False)
    sequence = Column(Integer, nullable=False)
    role = Column(String(length=16), nullable=False)
    # P1 multimodal: file-only messages have content=NULL.
    content = Column(Text, nullable=True)
    # SLOT-L1 #1: per-message model identity (assistant rows fill).
    model_provider = Column(String(length=64), nullable=True)
    model_name = Column(String(length=255), nullable=True)
    model_sovereignty_class = Column(String(length=64), nullable=True)
    content_erased_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    schema_version = Column(
        Integer,
        nullable=False,
        server_default="1",
    )

    __table_args__ = (
        # P2 composite FK -- the security proof target. The DB rejects
        # any insert whose tenant_id diverges from the parent thread's.
        ForeignKeyConstraint(
            ["thread_id", "tenant_id"],
            ["youtab_chat_thread.id", "youtab_chat_thread.tenant_id"],
            name="fk_youtab_chat_message_thread_tenant",
            ondelete="CASCADE",
            # ON UPDATE too, or the tenant inside this composite key can
            # never change: moving a thread breaks the reference from its
            # own rows, in either order. Migration 0065 adds it to the
            # database; without it here `alembic check` sees drift and the
            # next autogenerate takes it straight back out.
            onupdate="CASCADE",
        ),
        # P2 FK target for child YoutabChatMessageFile.
        UniqueConstraint(
            "id",
            "tenant_id",
            name="uq_youtab_chat_message_id_tenant",
        ),
        # SLOT-L1 #2 / Decision 10 sub-defense b: role isolation via DB
        # CHECK (prompt-injection defense — assistant text cannot smuggle
        # in as system on subsequent turns).
        CheckConstraint(
            _role_check_expression(),
            name="ck_youtab_chat_message_role",
        ),
        # SLOT-L1 #2: explicit sequence column with UNIQUE (thread_id, sequence)
        # as the canonical sort key (NOT created_at). Race-condition mitigation
        # deferred to 7.U.4; schema is mitigation-neutral (P4).
        UniqueConstraint(
            "thread_id",
            "sequence",
            name="ux_youtab_chat_message_thread_id_sequence",
        ),
        Index(
            "ix_youtab_chat_message_tenant_created",
            "tenant_id",
            "created_at",
        ),
    )


class YoutabChatMessageFile(Base):
    """One row per file attachment on a message.

    P1 inverse: ``storage_ref``, ``file_name``, ``file_size``, ``file_type``
    are NOT NULL. The table only exists because there IS a file;
    identifying metadata is required.

    P2: composite FK ``(message_id, tenant_id)`` -> message ensures the
    file's ``tenant_id`` matches the parent message's ``tenant_id``.
    """

    __tablename__ = "youtab_chat_message_file"

    id = Column(String(length=64), primary_key=True)
    message_id = Column(String(length=64), nullable=False)
    tenant_id = Column(String(length=64), nullable=False)
    storage_ref = Column(Text, nullable=False)
    file_name = Column(String(length=255), nullable=False)
    file_size = Column(BigInteger, nullable=False)
    file_type = Column(String(length=64), nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    schema_version = Column(
        Integer,
        nullable=False,
        server_default="1",
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["message_id", "tenant_id"],
            ["youtab_chat_message.id", "youtab_chat_message.tenant_id"],
            name="fk_youtab_chat_message_file_message_tenant",
            ondelete="CASCADE",
            # ON UPDATE too, or the tenant inside this composite key can
            # never change: moving a thread breaks the reference from its
            # own rows, in either order. Migration 0065 adds it to the
            # database; without it here `alembic check` sees drift and the
            # next autogenerate takes it straight back out.
            onupdate="CASCADE",
        ),
        Index(
            "ix_youtab_chat_message_file_message_id",
            "message_id",
        ),
        Index(
            "ix_youtab_chat_message_file_tenant_created",
            "tenant_id",
            "created_at",
        ),
    )


class YoutabChatEngineCall(Base):
    """One row per engine invocation — including the ones that produced nothing.

    Why this table exists, stated plainly so nobody removes it as redundant:

    ``youtab_chat_message`` records ANSWERS. A provider charges for REQUESTS.
    Those are different populations, and the gap between them is exactly the
    spend nobody can explain. An assistant row is written only after a clean
    ``done=True`` with non-empty content, so a turn that timed out, errored,
    returned empty, burned its whole budget on hidden reasoning, or was
    cancelled when the user closed the tab was billed in full and left no
    record whatsoever.

    Three deliberate design choices:

    * **No foreign key to the thread.** Deleting a conversation erases its
      content — correctly. It must not erase the fact that money was spent. A
      ``ForeignKeyConstraint`` with ``ON DELETE CASCADE``, which is what every
      other child table here uses, would do precisely that. ``thread_id`` is
      kept as a plain column for correlation; the row outlives the thread.
    * **Counts, never content.** There is no prompt, no answer, no filename and
      no message id on this row. It is safe to retain after an erasure request
      because there is nothing personal in it to retain (A09).
    * **``tokens_reported`` is not decoration.** ``True`` means the provider
      told us these numbers. ``False`` means we estimated them because the call
      died before the usage chunk arrived. Storing an estimate that looks like a
      measurement would recreate the original problem in a subtler form.
    """

    __tablename__ = "youtab_chat_engine_call"

    id = Column(String(length=64), primary_key=True)
    tenant_id = Column(String(length=64), nullable=False)
    # Correlation only — deliberately NOT a foreign key. See the class docstring.
    thread_id = Column(String(length=64), nullable=True)
    actor_user_id = Column(String(length=64), nullable=True)
    # RAW substrate identity, matching the Q2(a) lock already applied to
    # youtab_chat_message: persistence keeps provenance, egress translates.
    engine_provider = Column(String(length=64), nullable=False)
    engine_model = Column(String(length=255), nullable=False)
    # The branded tier the user would have seen. Stored alongside the raw pair so
    # a cost report can be read by someone who only knows the product names.
    branded_tier = Column(String(length=64), nullable=True)
    outcome = Column(String(length=32), nullable=False)
    http_status = Column(Integer, nullable=True)
    failure_kind = Column(String(length=64), nullable=True)
    prompt_tokens = Column(BigInteger, nullable=False, server_default="0")
    completion_tokens = Column(BigInteger, nullable=False, server_default="0")
    reasoning_tokens = Column(BigInteger, nullable=False, server_default="0")
    cached_prompt_tokens = Column(BigInteger, nullable=False, server_default="0")
    tokens_reported = Column(Integer, nullable=False, server_default="0")
    reasoning_effort = Column(String(length=16), nullable=True)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    schema_version = Column(Integer, nullable=False, server_default="1")

    __table_args__ = (
        CheckConstraint(
            _engine_call_outcome_check_expression(),
            name="ck_youtab_chat_engine_call_outcome",
        ),
        CheckConstraint(
            "prompt_tokens >= 0 AND completion_tokens >= 0 "
            "AND reasoning_tokens >= 0 AND cached_prompt_tokens >= 0",
            name="ck_youtab_chat_engine_call_non_negative",
        ),
        CheckConstraint(
            "cached_prompt_tokens <= prompt_tokens",
            name="ck_youtab_chat_engine_call_cache_subset",
        ),
        # The two questions this table is asked in an incident: "what did this
        # account spend?" and "what did this engine cost?". One index each.
        Index(
            "ix_youtab_chat_engine_call_actor_created",
            "actor_user_id",
            "created_at",
        ),
        Index(
            "ix_youtab_chat_engine_call_engine_created",
            "engine_model",
            "created_at",
        ),
        Index(
            "ix_youtab_chat_engine_call_tenant_created",
            "tenant_id",
            "created_at",
        ),
    )


__all__ = [
    "ENGINE_CALL_OUTCOMES",
    "YoutabChatEngineCall",
    "YoutabChatLifecycleEvent",
    "YoutabChatMessage",
    "YoutabChatMessageFile",
    "YoutabChatStreamEvent",
    "YoutabChatThread",
]
