"""Resumable A→B re-indexing (ADR-0052 rollback considerations).

Changing the embedding engine must never invalidate prior memory. Re-indexing
is therefore **additive and resumable**:

* additive — it writes a new-space identity row for each object and *never*
  nulls or overwrites the object's existing space-A vector, so a partial run
  leaves both spaces separately queryable and prior memory stays recallable;
* resumable — the durable cursor (``last_object_id`` + ``processed_count``) is
  committed in the *same transaction* as each re-embedded row, so a crash
  resumes from the last committed object instead of restarting and never
  re-does finished work.

Rollback removes the new-space rows and leaves the source space intact.

The re-indexer never reads memory through the store's recall functions; the
caller supplies a ``source_text_for(kind, id) -> str | None`` callable, so the
source of truth stays with whoever owns those rows.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from app.memory.embedding.engine import EmbeddingEngine
from app.memory.embedding.models import (
    MemoryEmbeddingIdentity,
    MemoryEmbeddingReindexCursor,
)
from app.memory.embedding.persistence import identity_for, write_identity_row
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

SourceTextFor = Callable[[str, str], str | None]

STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_ROLLED_BACK = "rolled_back"


@dataclass(frozen=True, slots=True)
class ReindexOutcome:
    job_id: str
    status: str
    processed_this_run: int
    processed_total: int
    from_space_id: str
    to_space_id: str
    last_object_id: str | None


def _load_or_create_cursor(
    db: Session,
    *,
    job_id: str,
    object_kind: str,
    tenant_id: str | None,
    from_space_id: str,
    to_engine: EmbeddingEngine,
) -> MemoryEmbeddingReindexCursor:
    cursor = db.get(MemoryEmbeddingReindexCursor, job_id)
    if cursor is not None:
        return cursor
    desc = to_engine.descriptor
    cursor = MemoryEmbeddingReindexCursor(
        id=job_id,
        object_kind=object_kind,
        tenant_id=tenant_id,
        from_space_id=from_space_id,
        to_space_id=desc.space_id,
        to_provider=desc.provider,
        to_model=desc.model,
        to_dim=desc.dim,
        last_object_id=None,
        status=STATUS_RUNNING,
        processed_count=0,
    )
    db.add(cursor)
    return cursor


def _next_source_object(
    db: Session,
    *,
    object_kind: str,
    from_space_id: str,
    tenant_id: str | None,
    after_object_id: str | None,
) -> MemoryEmbeddingIdentity | None:
    stmt = select(MemoryEmbeddingIdentity).where(
        MemoryEmbeddingIdentity.object_kind == object_kind,
        MemoryEmbeddingIdentity.embedding_space_id == from_space_id,
    )
    if tenant_id is not None:
        stmt = stmt.where(MemoryEmbeddingIdentity.tenant_id == tenant_id)
    if after_object_id is not None:
        stmt = stmt.where(MemoryEmbeddingIdentity.object_id > after_object_id)
    stmt = stmt.order_by(MemoryEmbeddingIdentity.object_id.asc()).limit(1)
    return db.execute(stmt).scalar_one_or_none()


def start_or_resume_reindex(
    session_factory: Callable[[], Session],
    *,
    job_id: str,
    object_kind: str,
    from_space_id: str,
    to_engine: EmbeddingEngine,
    source_text_for: SourceTextFor,
    tenant_id: str | None = None,
    max_objects: int | None = None,
) -> ReindexOutcome:
    """Run (or resume) an A→B re-index, one durably-checkpointed object at a time.

    Each object is re-embedded under ``to_engine`` and written as a new-space
    identity row, then the cursor advances — all in one committed transaction.
    ``max_objects`` bounds a single run (used by tests to simulate a crash after
    N objects); the next call resumes from the committed cursor.
    """

    processed_this_run = 0
    to_space_id = to_engine.descriptor.space_id

    # Seed the run's paging position from the DURABLE cursor (creating it if new).
    # This single read is what makes a resume continue from committed progress
    # instead of restarting; within the run ``position`` advances locally and is
    # mirrored back to the cursor on every commit.
    with session_factory() as db, db.begin():
        cursor = _load_or_create_cursor(
            db,
            job_id=job_id,
            object_kind=object_kind,
            tenant_id=tenant_id,
            from_space_id=from_space_id,
            to_engine=to_engine,
        )
        if cursor.status == STATUS_ROLLED_BACK:
            return ReindexOutcome(
                job_id=job_id,
                status=cursor.status,
                processed_this_run=0,
                processed_total=cursor.processed_count,
                from_space_id=from_space_id,
                to_space_id=to_space_id,
                last_object_id=cursor.last_object_id,
            )
        position = cursor.last_object_id

    while max_objects is None or processed_this_run < max_objects:
        with session_factory() as db, db.begin():
            cursor = db.get(MemoryEmbeddingReindexCursor, job_id)
            source = _next_source_object(
                db,
                object_kind=object_kind,
                from_space_id=from_space_id,
                tenant_id=tenant_id,
                after_object_id=position,
            )
            if source is None:
                cursor.status = STATUS_COMPLETED
                return ReindexOutcome(
                    job_id=job_id,
                    status=STATUS_COMPLETED,
                    processed_this_run=processed_this_run,
                    processed_total=cursor.processed_count,
                    from_space_id=from_space_id,
                    to_space_id=to_space_id,
                    last_object_id=cursor.last_object_id,
                )

            text = source_text_for(source.object_kind, source.object_id)
            if text is not None:
                vector = to_engine.embed([text])[0]
                identity = identity_for(
                    to_engine.descriptor,
                    text=text,
                    tenant_id=source.tenant_id,
                    user_id=source.user_id,
                    agent_id=source.agent_id,
                )
                write_identity_row(
                    db,
                    object_kind=source.object_kind,
                    object_id=source.object_id,
                    identity=identity,
                    vector=vector,
                )

            # Advance the durable cursor in the SAME transaction as the
            # write. If the process dies here, the commit either included
            # both the new-space row and the cursor bump, or neither.
            cursor.last_object_id = source.object_id
            cursor.processed_count += 1

        # Mirror the durable advance into the local paging position.
        position = source.object_id
        processed_this_run += 1

    # Bounded run stopped early (a simulated crash boundary). Report the
    # committed progress; the next call resumes from the cursor.
    with session_factory() as db:
        cursor = db.get(MemoryEmbeddingReindexCursor, job_id)
        total = cursor.processed_count if cursor is not None else processed_this_run
        last = cursor.last_object_id if cursor is not None else None
    return ReindexOutcome(
        job_id=job_id,
        status=STATUS_RUNNING,
        processed_this_run=processed_this_run,
        processed_total=total,
        from_space_id=from_space_id,
        to_space_id=to_space_id,
        last_object_id=last,
    )


def rollback_reindex(
    session_factory: Callable[[], Session],
    *,
    job_id: str,
) -> ReindexOutcome:
    """Undo a re-index: drop the new-space rows, keep the source space intact.

    Prior memory (the from-space vectors) is never touched, so it remains fully
    recallable after a rollback.
    """

    with session_factory() as db, db.begin():
        cursor = db.get(MemoryEmbeddingReindexCursor, job_id)
        if cursor is None:
            raise LookupError(f"no reindex cursor for job {job_id!r}")

        where = [
            MemoryEmbeddingIdentity.object_kind == cursor.object_kind,
            MemoryEmbeddingIdentity.embedding_space_id == cursor.to_space_id,
        ]
        if cursor.tenant_id is not None:
            where.append(MemoryEmbeddingIdentity.tenant_id == cursor.tenant_id)
        db.execute(delete(MemoryEmbeddingIdentity).where(*where))

        cursor.status = STATUS_ROLLED_BACK
        return ReindexOutcome(
            job_id=job_id,
            status=STATUS_ROLLED_BACK,
            processed_this_run=0,
            processed_total=cursor.processed_count,
            from_space_id=cursor.from_space_id,
            to_space_id=cursor.to_space_id,
            last_object_id=cursor.last_object_id,
        )
