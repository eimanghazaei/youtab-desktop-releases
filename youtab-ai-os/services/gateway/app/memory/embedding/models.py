"""Persistence for embedding identity and re-indexing (ADR-0052).

Two tables live here, both new (they do not exist on the base):

``memory_embedding_identity``
    The metadata record that travels with a vector. It is keyed to an object
    (``object_kind`` + ``object_id``) *and* a space, and it carries the vector
    itself. Because the key includes ``embedding_space_id``, one object can hold
    a vector in several spaces at once — that is what lets two embedding
    versions coexist during and after a migration, and what "deletion across all
    versions" removes.

``memory_embedding_reindex_cursor``
    A durable checkpoint for an A→B re-index. ``last_object_id`` advances *in the
    same transaction* as each re-embedded row, so a crashed run resumes from the
    last committed object instead of restarting.

These models are declared on the shared ``Base`` and registered through
``app.db.model_registry`` so ``bootstrap_schema.py`` and ``alembic check`` both
see them. The ``0081_embedding_identity`` migration creates the same shapes.
"""

from __future__ import annotations

from app.db.database import Base
from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Index,
    Integer,
    String,
    UniqueConstraint,
    func,
)


class MemoryEmbeddingIdentity(Base):
    """One vector's identity + the vector, keyed to (object, space).

    The unique ``(object_kind, object_id, embedding_space_id)`` is the
    coexistence key: the same memory may have a row per space, and a re-index
    adds a new-space row without touching the old one.
    """

    __tablename__ = "memory_embedding_identity"

    id = Column(String, primary_key=True)

    # -- what this vector belongs to ----------------------------------------
    object_kind = Column(String, nullable=False)  # MemoryKind value
    object_id = Column(String, nullable=False)

    # -- ownership scope (travels with the vector) --------------------------
    tenant_id = Column(String, nullable=False, index=True)
    user_id = Column(String, nullable=True)
    agent_id = Column(String, nullable=True)

    # -- space identity -----------------------------------------------------
    embedding_space_id = Column(String, nullable=False)
    provider = Column(String, nullable=False)
    model = Column(String, nullable=False)
    dim = Column(Integer, nullable=False)
    normalization = Column(String, nullable=False)
    preprocess_ver = Column(String, nullable=False)
    descriptor_version = Column(String, nullable=False)
    is_semantic = Column(Boolean, nullable=False)

    # -- provenance + payload ----------------------------------------------
    source_hash = Column(String, nullable=False)
    vector = Column(JSON, nullable=True)  # list[float]; the embedded vector
    generated_at = Column(DateTime(timezone=True), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        UniqueConstraint(
            "object_kind",
            "object_id",
            "embedding_space_id",
            name="uq_memory_embedding_identity_object_space",
        ),
        # Routed reads scope to (tenant, user) then space, before any LIMIT.
        Index(
            "ix_memory_embedding_identity_scope_space",
            "tenant_id",
            "user_id",
            "embedding_space_id",
        ),
        # Deletion and re-index both walk every version of one object.
        Index(
            "ix_memory_embedding_identity_object",
            "object_kind",
            "object_id",
        ),
        # Re-index reads "objects in space X" in a stable order.
        Index(
            "ix_memory_embedding_identity_space_object",
            "embedding_space_id",
            "object_id",
        ),
    )


class MemoryEmbeddingReindexCursor(Base):
    """Durable, resumable checkpoint for one A→B re-index job."""

    __tablename__ = "memory_embedding_reindex_cursor"

    id = Column(String, primary_key=True)  # job id

    object_kind = Column(String, nullable=False)
    tenant_id = Column(String, nullable=True)  # None = all tenants

    from_space_id = Column(String, nullable=False)
    to_space_id = Column(String, nullable=False)

    # Enough of the target engine identity to re-embed deterministically.
    to_provider = Column(String, nullable=False)
    to_model = Column(String, nullable=False)
    to_dim = Column(Integer, nullable=False)

    # The cursor. NULL means "not started"; otherwise every object with
    # object_id <= last_object_id (in the from-space) is already re-indexed.
    last_object_id = Column(String, nullable=True)

    status = Column(String, nullable=False, default="running")  # running|completed|rolled_back
    processed_count = Column(Integer, nullable=False, default=0)
    total_estimate = Column(Integer, nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    __table_args__ = (
        Index(
            "ix_memory_embedding_reindex_direction",
            "object_kind",
            "from_space_id",
            "to_space_id",
        ),
    )
