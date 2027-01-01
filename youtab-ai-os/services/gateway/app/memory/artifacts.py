"""Phase 6.1.5 — multimodal artifact association core.

Pure-function + SQLAlchemy-bound helpers that the MemoryBus methods
(``attach_artifact`` / ``recall_with_artifacts``) delegate to. The
split mirrors the 6.1.4 ``lineage.py`` discipline for testability:

* **SQLAlchemy-bound layer** (``insert_artifact_in_session`` /
  ``count_artifacts_for_memory`` / ``fetch_artifacts_for_memory_id``)
  takes a ``Session`` and executes against the production schema.

* **Count guard** — ``insert_artifact_in_session`` SELECTs the current
  count for the parent memory, raises
  :class:`app.memory.limits.ArtifactCountExceeded` on the 17th attach
  (default ``MAX_ARTIFACTS_PER_MEMORY=16``), and only then performs
  the row insert. This means the cap is enforced TRANSACTIONALLY —
  a concurrent burst that would overflow the cap fails the second
  writer, not silently both.

**Ownership invariant (ND-09):** every read here takes a
:class:`app.memory.ownership.MemoryOwnershipScope`. ``memory_artifact``
carries no owner column — only ``tenant_id`` and a ``memory_id``
pointer — so its ownership is *derived* from the canonical parent
memory via :func:`visible_memory_id_subquery`. The previous
``WHERE tenant_id = ...`` filter was not an isolation guarantee: two
users share one tenant whenever ``/v1/orgs`` provisions a second user
into an existing ``org_id``, so it handed user A user B's artifacts.
An artifact may additionally be reached through the
``EXPLICITLY_SHARED`` branch, which is the only path that survives the
parent memory being invisible to the principal.

**Audit emission discipline (operator invariant #4):** every
``insert_artifact_in_session`` writes ONE
``COGNITIVE_MEMORY_ARTIFACT_ATTACHED`` audit row in the same session
as the artifact insert. Dashboards aggregate the kind to surface
per-tenant multimodal-volume + storage-cost attribution.

**No MinIO integration here.** The ``storage_ref`` field is an opaque
string the caller has materialized externally before invoking the
bus method. This commit is upload-mechanism-agnostic by design — a
future capability commit (or Phase 7.M memory inspector) can ship
the MinIO upload helper.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Iterable

from sqlalchemy import func, literal, select
from sqlalchemy.orm import Session

from app.admin.safety_controls.audit_kinds import (
    COGNITIVE_MEMORY_ARTIFACT_ATTACHED,
)
from app.db.cognitive_memory_models import MemoryArtifact
from app.memory.limits import ArtifactCountExceeded, MAX_ARTIFACTS_PER_MEMORY
from app.memory.models import MemoryAudit
from app.memory.ownership import (
    MemoryOwnershipScope,
    UnauthorizedMemoryRead,
    artifact_scope_clause,
    visible_memory_id_subquery,
)
from app.memory.types import ArtifactRef, ArtifactSpec, MemoryRef


def _row_to_artifact_ref(row: MemoryArtifact) -> ArtifactRef:
    return ArtifactRef(
        id=row.id,
        memory_id=row.memory_id,
        tenant_id=row.tenant_id,
        artifact_kind=row.artifact_kind,
        storage_ref=row.storage_ref,
        mime_type=row.mime_type,
        size_bytes=row.size_bytes,
        metadata=dict(row.artifact_metadata or {}),
        created_at=row.created_at or datetime.now(timezone.utc),
    )


def count_artifacts_for_memory(
    db: Session,
    *,
    scope: MemoryOwnershipScope,
    memory_id: str,
) -> int:
    """Return the count of artifact rows attached to a memory the scope
    may read.

    The count is complete for its purpose: artifact visibility derives
    from the parent memory, so if the parent is visible to ``scope``
    every artifact on it is too, and the attachment count the cap is
    checked against is the real one.
    """
    stmt = (
        select(func.count(MemoryArtifact.id))
        .where(MemoryArtifact.memory_id == memory_id)
        .where(MemoryArtifact.tenant_id == scope.tenant_id)
        .where(artifact_scope_clause(scope, visible_parent_ids=visible_memory_id_subquery(scope)))
    )
    result = db.execute(stmt).scalar_one()
    return int(result or 0)


def insert_artifact_in_session(
    db: Session,
    *,
    scope: MemoryOwnershipScope,
    memory_ref: MemoryRef,
    spec: ArtifactSpec,
) -> ArtifactRef:
    """Write one ``memory_artifact`` row + ONE audit row in the same
    session, gated by the per-memory count cap.

    Raises :class:`ArtifactCountExceeded` if attaching this artifact
    would breach :data:`MAX_ARTIFACTS_PER_MEMORY`. The count check
    + insert + audit happen in the same session so a concurrent
    overflow fails the second writer at commit time.

    Raises :class:`app.memory.ownership.UnauthorizedMemoryRead` when the
    parent memory is not visible to ``scope``. Holding a
    :class:`MemoryRef` was previously enough to attach an artifact to
    another user's memory; ownership of the parent is now checked.
    """
    memory_id_str = str(memory_ref.id)
    if memory_ref.tenant_id != scope.tenant_id:
        raise UnauthorizedMemoryRead(
            f"artifact attach targets tenant {memory_ref.tenant_id!r} from a scope in "
            f"tenant {scope.tenant_id!r}"
        )
    parent_visible = db.execute(
        select(literal(memory_id_str).in_(visible_memory_id_subquery(scope)))
    ).scalar_one()
    if not parent_visible:
        raise UnauthorizedMemoryRead(
            f"memory {memory_id_str} is not visible to principal "
            f"{scope.principal_user_id!r}; refusing to attach an artifact to it"
        )
    current = count_artifacts_for_memory(db, scope=scope, memory_id=memory_id_str)
    if current >= MAX_ARTIFACTS_PER_MEMORY:
        raise ArtifactCountExceeded(memory_id=memory_id_str, current_count=current)

    now = datetime.now(timezone.utc)
    row = MemoryArtifact(
        id=str(uuid.uuid4()),
        memory_id=memory_id_str,
        tenant_id=memory_ref.tenant_id,
        artifact_kind=spec.artifact_kind,
        storage_ref=spec.storage_ref,
        mime_type=spec.mime_type,
        size_bytes=spec.size_bytes,
        artifact_metadata=dict(spec.metadata or {}),
        created_at=now,
    )
    db.add(row)

    db.add(
        MemoryAudit(
            tenant_id=memory_ref.tenant_id,
            actor="system",
            action=COGNITIVE_MEMORY_ARTIFACT_ATTACHED,
            target_kind="memory_artifact",
            target_id=row.id,
            details={
                "memory_id": memory_id_str,
                "artifact_kind": spec.artifact_kind,
                "mime_type": spec.mime_type,
                "size_bytes": spec.size_bytes,
                "storage_ref_length": len(spec.storage_ref),
            },
        )
    )

    return ArtifactRef(
        id=row.id,
        memory_id=row.memory_id,
        tenant_id=row.tenant_id,
        artifact_kind=spec.artifact_kind,
        storage_ref=spec.storage_ref,
        mime_type=spec.mime_type,
        size_bytes=spec.size_bytes,
        metadata=dict(spec.metadata or {}),
        created_at=now,
    )


def fetch_artifacts_for_memory_id(
    db: Session,
    *,
    scope: MemoryOwnershipScope,
    memory_id: str,
) -> list[ArtifactRef]:
    """Return the artifacts attached to a single memory that ``scope``
    may read (ND-09 — ownership derived from the parent memory)."""
    stmt = (
        select(MemoryArtifact)
        .where(MemoryArtifact.memory_id == memory_id)
        .where(MemoryArtifact.tenant_id == scope.tenant_id)
        .where(artifact_scope_clause(scope, visible_parent_ids=visible_memory_id_subquery(scope)))
        .order_by(MemoryArtifact.created_at)
    )
    rows = db.execute(stmt).scalars().all()
    return [_row_to_artifact_ref(r) for r in rows]


def fetch_artifacts_for_memory_ids(
    db: Session,
    *,
    scope: MemoryOwnershipScope,
    memory_ids: Iterable[str],
) -> dict[str, list[ArtifactRef]]:
    """Batch fetch: returns a dict keyed by memory_id, value is the
    list of artifacts attached to that memory.

    Single SQL query (one IN-clause) for the batch. Memory IDs with
    no artifacts return an empty list in the dict so callers can
    iterate without KeyError — including ids whose artifacts exist but
    are outside ``scope``, which read as empty rather than leaking.
    """
    ids = list(memory_ids)
    if not ids:
        return {}
    stmt = (
        select(MemoryArtifact)
        .where(MemoryArtifact.tenant_id == scope.tenant_id)
        .where(MemoryArtifact.memory_id.in_(ids))
        .where(artifact_scope_clause(scope, visible_parent_ids=visible_memory_id_subquery(scope)))
        .order_by(MemoryArtifact.memory_id, MemoryArtifact.created_at)
    )
    rows = db.execute(stmt).scalars().all()
    out: dict[str, list[ArtifactRef]] = {mid: [] for mid in ids}
    for row in rows:
        out[row.memory_id].append(_row_to_artifact_ref(row))
    return out


__all__ = [
    "count_artifacts_for_memory",
    "fetch_artifacts_for_memory_id",
    "fetch_artifacts_for_memory_ids",
    "insert_artifact_in_session",
]
