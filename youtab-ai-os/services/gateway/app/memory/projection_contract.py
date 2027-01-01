"""Frozen projection contract between governed Memory and derived indexes.

This module does not implement a knowledge graph.  It fixes the boundary a
vector or graph projector must obey so WP-13 can add graph storage without
turning that storage into a second durable authority.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from app.memory.tombstone import STATE_ACTIVE
from sqlalchemy import delete


class ProjectionOperation(str, Enum):
    UPSERT = "upsert"
    DELETE = "delete"


@dataclass(frozen=True, slots=True)
class CanonicalProjectionState:
    """Current relational truth loaded at projection-apply time."""

    tenant_id: str
    memory_kind: str
    memory_id: str
    lifecycle_state: str
    tombstone_id: str | None
    authority_decision_id: str
    provenance_source_ids: tuple[str, ...] = ()
    user_id: str | None = None
    workspace_id: str | None = None


@dataclass(frozen=True, slots=True)
class ProjectionEffect:
    """The only effect a derived-store adapter may receive."""

    operation: ProjectionOperation
    tenant_id: str
    user_id: str | None
    workspace_id: str | None
    memory_kind: str
    memory_id: str
    authority_decision_id: str
    tombstone_id: str | None
    provenance_source_ids: tuple[str, ...]


def reconcile_projection_effect(
    requested: ProjectionOperation,
    canonical: CanonicalProjectionState,
) -> ProjectionEffect:
    """Reconcile a queued intent against current truth before side effects.

    Tombstones dominate stale upserts.  A retry or replay can therefore only
    converge a derived store to absence; it can never resurrect forgotten
    content.  The adapter receives identifiers and lineage, not canonical
    content. A vector adapter separately loads the governed embedding; the
    closure graph adapter below materializes identity and provenance from this
    same exact snapshot. A richer future graph product may remain additive.
    """

    live = canonical.lifecycle_state == STATE_ACTIVE and canonical.tombstone_id is None
    operation = requested if live else ProjectionOperation.DELETE
    if requested is ProjectionOperation.DELETE:
        operation = ProjectionOperation.DELETE
    return ProjectionEffect(
        operation=operation,
        tenant_id=canonical.tenant_id,
        user_id=canonical.user_id,
        workspace_id=canonical.workspace_id,
        memory_kind=canonical.memory_kind,
        memory_id=canonical.memory_id,
        authority_decision_id=canonical.authority_decision_id,
        tombstone_id=canonical.tombstone_id,
        provenance_source_ids=canonical.provenance_source_ids,
    )


class DurableGraphProjectionAdapter:
    """Exact, rebuildable closure projection; PostgreSQL remains authority."""

    def apply(self, db, effect: ProjectionEffect) -> None:
        from app.memory.models import MemoryGraphProjection

        key = {
            "tenant_id": effect.tenant_id,
            "user_id": effect.user_id or "",
            "workspace_id": effect.workspace_id or "",
            "memory_kind": effect.memory_kind,
            "memory_id": effect.memory_id,
        }
        db.execute(delete(MemoryGraphProjection).filter_by(**key))
        if effect.operation is ProjectionOperation.UPSERT:
            db.add(
                MemoryGraphProjection(
                    **key,
                    authority_decision_id=effect.authority_decision_id,
                    lifecycle_state=STATE_ACTIVE,
                    tombstone_id=None,
                    provenance_source_ids=list(effect.provenance_source_ids),
                )
            )

    def rebuild(
        self, db, canonical_states, *, tenant_id: str, user_id: str | None, workspace_id: str | None
    ) -> None:
        from app.memory.models import MemoryGraphProjection

        # Rebuild is an exact scoped replacement: stale/foreign extras inside
        # this authority partition disappear, while neighbouring workspaces
        # are untouched.
        db.execute(
            delete(MemoryGraphProjection).where(
                MemoryGraphProjection.tenant_id == tenant_id,
                MemoryGraphProjection.user_id == (user_id or ""),
                MemoryGraphProjection.workspace_id == (workspace_id or ""),
            )
        )
        for state in canonical_states:
            if (state.tenant_id, state.user_id or "", state.workspace_id or "") != (
                tenant_id,
                user_id or "",
                workspace_id or "",
            ):
                raise ValueError("graph rebuild state crossed its exact workspace scope")
            self.apply(db, reconcile_projection_effect(ProjectionOperation.UPSERT, state))


__all__ = [
    "CanonicalProjectionState",
    "DurableGraphProjectionAdapter",
    "ProjectionEffect",
    "ProjectionOperation",
    "reconcile_projection_effect",
]
