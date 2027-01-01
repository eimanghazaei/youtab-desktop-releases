"""Read/write helpers for the embedding-identity store (ADR-0052).

Everything here takes an explicit SQLAlchemy ``Session`` so it composes *inside*
a caller's transaction — the memory store records identity in the same
transaction as the memory row, which is what makes "a vector and its space id
are persisted atomically" (ND-06) true rather than aspirational.

The functions never import the write/recall/erasure functions of
``app.memory.store``; the dependency points the other way.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from app.memory.embedding.identity import EmbeddingIdentity, EngineDescriptor
from app.memory.embedding.models import MemoryEmbeddingIdentity
from sqlalchemy import delete, select
from sqlalchemy.orm import Session


def identity_for(
    descriptor: EngineDescriptor,
    *,
    text: str,
    tenant_id: str,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> EmbeddingIdentity:
    """Build the full identity record for ``text`` under ``descriptor``."""

    return EmbeddingIdentity.for_text(
        descriptor,
        text=text,
        tenant_id=tenant_id,
        user_id=user_id,
        agent_id=agent_id,
    )


def write_identity_row(
    db: Session,
    *,
    object_kind: str,
    object_id: str,
    identity: EmbeddingIdentity,
    vector: Sequence[float] | None,
) -> str:
    """Insert (or update) the identity row for one (object, space).

    Idempotent on ``(object_kind, object_id, embedding_space_id)``: re-recording
    the same object in the same space updates the vector rather than raising, so
    a resumed re-index that re-touches a boundary object cannot fail on a
    duplicate. Returns the ``embedding_space_id``.
    """

    # no_autoflush: this existence check must not flush the caller's other
    # pending rows. The store adds the memory row and only *then* stamps its
    # space id from our return value; an autoflush here would try to insert that
    # row before its space id is set and trip the vector-implies-space
    # constraint. The two rows still commit together in the caller's transaction.
    with db.no_autoflush:
        existing = db.execute(
            select(MemoryEmbeddingIdentity).where(
                MemoryEmbeddingIdentity.object_kind == object_kind,
                MemoryEmbeddingIdentity.object_id == object_id,
                MemoryEmbeddingIdentity.embedding_space_id == identity.space_id,
            )
        ).scalar_one_or_none()

    vector_list = list(vector) if vector is not None else None

    if existing is not None:
        existing.vector = vector_list
        existing.source_hash = identity.source_hash
        existing.generated_at = identity.generated_at
        existing.provider = identity.provider
        existing.model = identity.model
        existing.dim = identity.dim
        existing.normalization = identity.normalization
        existing.preprocess_ver = identity.preprocess_ver
        existing.descriptor_version = identity.descriptor_version
        existing.is_semantic = identity.is_semantic
        return identity.space_id

    db.add(
        MemoryEmbeddingIdentity(
            id=str(uuid.uuid4()),
            object_kind=object_kind,
            object_id=object_id,
            tenant_id=identity.tenant_id,
            user_id=identity.user_id,
            agent_id=identity.agent_id,
            embedding_space_id=identity.space_id,
            provider=identity.provider,
            model=identity.model,
            dim=identity.dim,
            normalization=identity.normalization,
            preprocess_ver=identity.preprocess_ver,
            descriptor_version=identity.descriptor_version,
            is_semantic=identity.is_semantic,
            source_hash=identity.source_hash,
            vector=vector_list,
            generated_at=identity.generated_at,
        )
    )
    return identity.space_id


def record_embedding_identity(
    db: Session,
    *,
    object_kind: str,
    object_id: str,
    embedding: Sequence[float] | None,
    source_text: str,
    tenant_id: str,
    user_id: str | None = None,
    agent_id: str | None = None,
    descriptor: EngineDescriptor | None = None,
) -> str | None:
    """Record identity for one just-written memory vector.

    Called by the memory store's write path. Returns the ``embedding_space_id``
    to stamp onto the memory row, or ``None`` when there is no vector to bind an
    identity to (an unembedded row carries no space).

    ``descriptor`` defaults to the process-active engine — the same engine the
    bus used to produce ``embedding`` — so the recorded identity describes the
    vector that was actually stored.
    """

    if embedding is None:
        return None

    if descriptor is None:
        # Imported lazily to keep this module free of the config/engine import
        # cycle at module load and to honour a per-call active engine.
        from app.memory.embedding.registry import active_engine

        descriptor = active_engine().descriptor

    identity = identity_for(
        descriptor,
        text=source_text,
        tenant_id=tenant_id,
        user_id=user_id,
        agent_id=agent_id,
    )
    return write_identity_row(
        db,
        object_kind=object_kind,
        object_id=object_id,
        identity=identity,
        vector=embedding,
    )


def fetch_identity_rows(
    db: Session, *, object_kind: str, object_id: str
) -> list[MemoryEmbeddingIdentity]:
    """Every stored version of one object, across all spaces."""

    return list(
        db.execute(
            select(MemoryEmbeddingIdentity)
            .where(
                MemoryEmbeddingIdentity.object_kind == object_kind,
                MemoryEmbeddingIdentity.object_id == object_id,
            )
            .order_by(MemoryEmbeddingIdentity.embedding_space_id)
        )
        .scalars()
        .all()
    )


def delete_all_versions(db: Session, *, object_kind: str, object_id: str) -> int:
    """Delete every version of one object, in every space. Returns the count.

    This is the "deletion propagates across all versions" guarantee: forgetting
    an object must not leave a stale vector recallable in some other space.
    """

    rows = fetch_identity_rows(db, object_kind=object_kind, object_id=object_id)
    count = len(rows)
    if count:
        db.execute(
            delete(MemoryEmbeddingIdentity).where(
                MemoryEmbeddingIdentity.object_kind == object_kind,
                MemoryEmbeddingIdentity.object_id == object_id,
            )
        )
    return count


def count_in_space(
    db: Session,
    *,
    embedding_space_id: str,
    object_kind: str | None = None,
    tenant_id: str | None = None,
) -> int:
    """How many identity rows live in a given space (optionally scoped)."""

    stmt = select(MemoryEmbeddingIdentity).where(
        MemoryEmbeddingIdentity.embedding_space_id == embedding_space_id
    )
    if object_kind is not None:
        stmt = stmt.where(MemoryEmbeddingIdentity.object_kind == object_kind)
    if tenant_id is not None:
        stmt = stmt.where(MemoryEmbeddingIdentity.tenant_id == tenant_id)
    return len(list(db.execute(stmt).scalars().all()))
