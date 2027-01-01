"""Apply, inspect, and reverse corrections — atomically and owner-scoped.

A correction is an **append**: it writes one supersession edge and one audit
row in a single transaction, and mutates neither claim. If the audit write
fails, the whole correction aborts and no edge is left behind (ADR-0043 failure
semantics / ND-08). It never deletes anything, so it is distinct from erasure:
erasure destroys a claim's content; supersession keeps the superseded claim
entirely and only stops recalling it.

The manager refuses to write an edge whose two endpoints are in different owner
scopes — a claim in one user's, tenant's, or workspace's scope can never
supersede another's (ND-09). Reversal (ND-12) appends a further edge in the
opposite direction and flips the original edge to ``reversed`` (retained, never
deleted), which restores the earlier claim as current.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from app.db.database import SessionLocal
from app.memory.contradiction.models import MemorySupersession
from app.memory.contradiction.types import (
    EDGE_KIND_SUPERSEDES,
    EDGE_KIND_VERSION,
    EDGE_STATUS_ACTIVE,
    EDGE_STATUS_REVERSED,
    ClaimRef,
    ContradictionVerdict,
)
from app.memory.models import MemoryAudit
from sqlalchemy import select
from sqlalchemy.orm import Session


class CrossScopeSupersessionError(Exception):
    """A supersession edge would cross an owner, tenant, or workspace boundary."""


class HeldForReviewError(Exception):
    """A correction was asked for on a verdict that must be held, not applied."""


class SupersessionManager:
    """Writes and reads supersession edges over the durable memory store."""

    def __init__(self, session_factory=SessionLocal) -> None:
        self._session_factory = session_factory

    # -- apply ---------------------------------------------------------------

    def supersede(
        self,
        *,
        superseded: ClaimRef,
        superseding: ClaimRef,
        confidence: float,
        provenance: dict | None = None,
        edge_kind_version: int = EDGE_KIND_VERSION,
        valid_from: datetime | None = None,
        actor: str = "system",
        reason: str = "contradiction resolved by supersession",
    ) -> str:
        """Append a supersession edge + audit atomically; return the edge id.

        Raises :class:`CrossScopeSupersessionError` if the two claims are not in
        the same owner scope, and :class:`ValueError` if a claim would supersede
        itself. Neither claim row is touched.
        """
        self._guard_scope(superseded, superseding)
        edge_id = str(uuid.uuid4())
        when = valid_from or datetime.now(UTC)
        merged_provenance = {
            **(superseded.provenance or {}),
            **(superseding.provenance or {}),
            **(provenance or {}),
            "reason": reason,
        }
        with self._session_factory() as db:
            self._append_edge(
                db,
                edge_id=edge_id,
                superseded=superseded,
                superseding=superseding,
                confidence=confidence,
                edge_kind=EDGE_KIND_SUPERSEDES,
                edge_kind_version=edge_kind_version,
                status=EDGE_STATUS_ACTIVE,
                provenance=merged_provenance,
                valid_from=when,
            )
            # Evidence and mutation share one transaction: if the audit row
            # cannot be written, the edge insert above is rolled back with it.
            self._write_audit(
                db,
                tenant_id=superseded.tenant_id,
                actor=actor,
                action="supersede",
                target_kind=superseded.kind,
                target_id=superseded.id,
                details={
                    "edge_id": edge_id,
                    "superseding_id": superseding.id,
                    "superseding_kind": superseding.kind,
                    "confidence": confidence,
                    "edge_kind": EDGE_KIND_SUPERSEDES,
                    "edge_kind_version": edge_kind_version,
                    "reason": reason,
                },
            )
            db.commit()
        return edge_id

    def apply_verdict(
        self,
        verdict: ContradictionVerdict,
        *,
        superseded: ClaimRef,
        superseding: ClaimRef,
        provenance: dict | None = None,
        actor: str = "system",
    ) -> str:
        """Apply a confident verdict; refuse a held one.

        A verdict below the confidence floor is *held for review*: applying it
        would be a confident error, so this raises :class:`HeldForReviewError`
        instead of writing an edge (ND-08).
        """
        if not verdict.contradicts:
            raise HeldForReviewError("verdict is not a contradiction; nothing to apply")
        if verdict.held_for_review:
            raise HeldForReviewError(
                f"contradiction held for review (confidence {verdict.confidence:.3f} "
                "below floor); not auto-applied"
            )
        return self.supersede(
            superseded=superseded,
            superseding=superseding,
            confidence=verdict.confidence,
            provenance=provenance,
            actor=actor,
            reason=verdict.reason,
        )

    # -- reverse (ND-12) -----------------------------------------------------

    def reverse(
        self,
        *,
        edge_id: str,
        confidence: float,
        provenance: dict | None = None,
        actor: str = "system",
        reason: str = "prior correction reversed by a further supersession",
    ) -> str:
        """Reverse a correction: append the opposite edge, retire the original.

        The original edge is flipped to ``reversed`` (retained as history, never
        deleted) and a new active edge is appended in the opposite direction, so
        the originally-superseded claim becomes current again. Returns the new
        edge id.
        """
        new_edge_id = str(uuid.uuid4())
        now = datetime.now(UTC)
        with self._session_factory() as db:
            original = db.get(MemorySupersession, edge_id)
            if original is None:
                raise ValueError(f"no supersession edge {edge_id!r} to reverse")
            if original.status != EDGE_STATUS_ACTIVE:
                raise ValueError(
                    f"edge {edge_id!r} is not active (status={original.status!r}); "
                    "only an in-effect edge can be reversed"
                )
            # New edge restores the earlier claim: the previous *superseding*
            # side is now superseded, the previous *superseded* side is current.
            self._append_edge(
                db,
                edge_id=new_edge_id,
                superseded=ClaimRef(
                    id=original.superseding_id,
                    kind=original.superseding_kind,
                    tenant_id=original.tenant_id,
                    user_id=original.user_id,
                    workspace_id=original.workspace_id,
                ),
                superseding=ClaimRef(
                    id=original.superseded_id,
                    kind=original.superseded_kind,
                    tenant_id=original.tenant_id,
                    user_id=original.user_id,
                    workspace_id=original.workspace_id,
                ),
                confidence=confidence,
                edge_kind=EDGE_KIND_SUPERSEDES,
                edge_kind_version=original.edge_kind_version,
                status=EDGE_STATUS_ACTIVE,
                provenance={**(provenance or {}), "reverses_edge": edge_id, "reason": reason},
                valid_from=now,
            )
            # Retire the original: status-only mutation the append-only trigger
            # permits. The row and its confidence/provenance are retained.
            original.status = EDGE_STATUS_REVERSED
            self._write_audit(
                db,
                tenant_id=original.tenant_id,
                actor=actor,
                action="supersede_reverse",
                target_kind=original.superseding_kind,
                target_id=original.superseding_id,
                details={
                    "reversed_edge_id": edge_id,
                    "new_edge_id": new_edge_id,
                    "restores_id": original.superseded_id,
                    "confidence": confidence,
                    "reason": reason,
                },
            )
            db.commit()
        return new_edge_id

    # -- read paths ----------------------------------------------------------

    def history(self, *, memory_id: str, tenant_id: str) -> list[MemorySupersession]:
        """Every edge touching a memory, superseded or superseding side.

        This is the explicit history path that proves a correction did not
        delete anything: a superseded claim is gone from *recall*, but its
        supersession edges — and, separately, the claim row itself — remain
        queryable here for audit and reversal.
        """
        with self._session_factory() as db:
            stmt = (
                select(MemorySupersession)
                .where(
                    MemorySupersession.tenant_id == tenant_id,
                    (MemorySupersession.superseded_id == memory_id)
                    | (MemorySupersession.superseding_id == memory_id),
                )
                .order_by(MemorySupersession.created_at.asc())
            )
            return list(db.execute(stmt).scalars().all())

    def is_superseded(self, *, memory_id: str, tenant_id: str) -> bool:
        """True if an in-effect edge currently supersedes this memory."""
        with self._session_factory() as db:
            stmt = select(MemorySupersession.id).where(
                MemorySupersession.tenant_id == tenant_id,
                MemorySupersession.superseded_id == memory_id,
                MemorySupersession.status == EDGE_STATUS_ACTIVE,
            )
            return db.execute(stmt).first() is not None

    # -- internal seams (kept small so tests can inject an evidence failure) --

    @staticmethod
    def _guard_scope(superseded: ClaimRef, superseding: ClaimRef) -> None:
        if superseded.id == superseding.id:
            raise ValueError("a claim cannot supersede itself")
        if not superseded.same_owner_scope(superseding):
            raise CrossScopeSupersessionError(
                "supersession may not cross an owner/tenant/workspace boundary: "
                f"superseded=({superseded.tenant_id},{superseded.user_id},"
                f"{superseded.workspace_id}) superseding=({superseding.tenant_id},"
                f"{superseding.user_id},{superseding.workspace_id})"
            )

    @staticmethod
    def _append_edge(
        db: Session,
        *,
        edge_id: str,
        superseded: ClaimRef,
        superseding: ClaimRef,
        confidence: float,
        edge_kind: str,
        edge_kind_version: int,
        status: str,
        provenance: dict,
        valid_from: datetime,
    ) -> None:
        db.add(
            MemorySupersession(
                id=edge_id,
                tenant_id=superseded.tenant_id,
                user_id=superseded.user_id,
                workspace_id=superseded.workspace_id,
                superseded_kind=superseded.kind,
                superseded_id=superseded.id,
                superseding_kind=superseding.kind,
                superseding_id=superseding.id,
                confidence=confidence,
                edge_kind=edge_kind,
                edge_kind_version=edge_kind_version,
                status=status,
                provenance=provenance,
                valid_from=valid_from,
            )
        )

    @staticmethod
    def _write_audit(
        db: Session,
        *,
        tenant_id: str,
        actor: str,
        action: str,
        target_kind: str,
        target_id: str,
        details: dict,
    ) -> None:
        db.add(
            MemoryAudit(
                tenant_id=tenant_id,
                actor=actor,
                action=action,
                target_kind=target_kind,
                target_id=target_id,
                details=details,
            )
        )


__all__ = [
    "SupersessionManager",
    "CrossScopeSupersessionError",
    "HeldForReviewError",
]
