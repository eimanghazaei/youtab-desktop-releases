"""WP-13E — durable federation synchronization ledger.

Sharing an item across Agent/Simorgh domains is recorded here so propagation is:

* **idempotent** — a unique ``idempotency_key`` makes re-delivering the same
  effect a no-op;
* **deduplicated** — a unique ``(event_id, current_domain_id)`` makes the same
  logical item reach one domain exactly once;
* **loop-safe** — loop prevention is based on the *durable* ``lineage`` (origin →
  hops → current), not an in-memory visited set, so ``A → Simorgh → B → Simorgh →
  A`` is refused even across a process restart;
* **crash-safe / resumable** — a propagation is written ``pending`` before its
  effect and flipped to ``applied`` after; ``resume_incomplete`` re-drives any
  row left ``pending``/``failed`` by a crash, and the idempotency key makes the
  re-drive safe;
* **non-destructive** — a shared item carries its origin + lineage and never
  silently overwrites the private original (that is the federation layer's job,
  but the lineage that guarantees it lives here).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from app.knowledge.db_authority import apply_knowledge_principal
from app.knowledge.domains import KnowledgeDomainScope


def derive_event_id(origin_domain_id: str, source_id: str, source_hash: str) -> str:
    """Stable, content-derived identity for a shareable item."""
    digest = hashlib.sha256(
        f"{origin_domain_id}\x1f{source_id}\x1f{source_hash}".encode()
    ).hexdigest()[:40]
    return f"kse_{digest}"


def derive_idempotency_key(event_id: str, target_domain_id: str) -> str:
    return hashlib.sha256(f"{event_id}->{target_domain_id}".encode()).hexdigest()[:40]


class PropagationOutcome(str, Enum):
    APPLIED = "applied"
    DUPLICATE = "duplicate"
    LOOPED = "looped"


@dataclass(frozen=True)
class SyncEvent:
    event_id: str
    origin_domain_id: str
    current_domain_id: str
    source_hash: str
    tenant_id: str
    lineage: tuple[str, ...] = ()
    grant_version: int | None = None
    embedding_version: int | None = None
    claim_version: int = 1
    tombstone: bool = False
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BeginResult:
    outcome: PropagationOutcome
    idempotency_key: str
    row_id: int | None = None


class PostgresSyncLedger:
    """Durable lineage/idempotency/loop ledger over ``knowledge_sync_event``."""

    def __init__(
        self,
        *,
        principal: KnowledgeDomainScope,
        session_factory: Callable[[], Any] | None = None,
    ) -> None:
        if session_factory is None:
            from app.db.database import SessionLocal

            session_factory = SessionLocal
        self._sf = session_factory
        self._principal = principal

    def _bind(self, db: Any) -> None:
        apply_knowledge_principal(db, self._principal)

    @staticmethod
    def would_loop(event: SyncEvent, target_domain_id: str) -> bool:
        """A propagation loops if the target already appears in the item's lineage
        (including its origin). Decided on durable lineage, not an in-memory set."""
        return target_domain_id == event.origin_domain_id or target_domain_id in event.lineage

    def already_applied(self, event_id: str, target_domain_id: str) -> bool:
        from app.db.knowledge_models import KnowledgeSyncEventRow
        from sqlalchemy import select

        with self._sf() as db:
            self._bind(db)
            row = db.execute(
                select(KnowledgeSyncEventRow.id).where(
                    KnowledgeSyncEventRow.event_id == event_id,
                    KnowledgeSyncEventRow.current_domain_id == target_domain_id,
                    KnowledgeSyncEventRow.state == "applied",
                )
            ).first()
        return row is not None

    def begin_propagation(self, event: SyncEvent, target_domain_id: str) -> BeginResult:
        """Reserve a propagation durably before its effect runs.

        Returns LOOPED without writing if the target is in the lineage; DUPLICATE
        if this (event, target) is already recorded (idempotent); otherwise writes
        a ``pending`` row and returns APPLIED-intent with its id.
        """
        from app.db.knowledge_models import KnowledgeSyncEventRow
        from sqlalchemy.exc import IntegrityError

        idem = derive_idempotency_key(event.event_id, target_domain_id)
        if self.would_loop(event, target_domain_id):
            return BeginResult(PropagationOutcome.LOOPED, idem)
        row = KnowledgeSyncEventRow(
            event_id=event.event_id,
            idempotency_key=idem,
            tenant_id=event.tenant_id,
            origin_domain_id=event.origin_domain_id,
            current_domain_id=target_domain_id,
            source_hash=event.source_hash,
            lineage=[*event.lineage, event.current_domain_id],
            grant_version=event.grant_version,
            embedding_version=event.embedding_version,
            claim_version=event.claim_version,
            tombstone=event.tombstone,
            state="pending",
            detail=dict(event.detail),
        )
        with self._sf() as db:
            self._bind(db)
            db.add(row)
            try:
                db.commit()
            except IntegrityError:
                db.rollback()
                return BeginResult(PropagationOutcome.DUPLICATE, idem)
            return BeginResult(PropagationOutcome.APPLIED, idem, row_id=row.id)

    def complete_propagation(self, idempotency_key: str) -> bool:
        from app.db.knowledge_models import KnowledgeSyncEventRow
        from sqlalchemy import select

        with self._sf() as db:
            self._bind(db)
            row = db.execute(
                select(KnowledgeSyncEventRow).where(
                    KnowledgeSyncEventRow.idempotency_key == idempotency_key
                )
            ).scalar_one_or_none()
            if row is None:
                return False
            row.state = "applied"
            db.commit()
            return True

    def mark_failed(self, idempotency_key: str) -> None:
        from app.db.knowledge_models import KnowledgeSyncEventRow
        from sqlalchemy import select

        with self._sf() as db:
            self._bind(db)
            row = db.execute(
                select(KnowledgeSyncEventRow).where(
                    KnowledgeSyncEventRow.idempotency_key == idempotency_key
                )
            ).scalar_one_or_none()
            if row is not None:
                row.state = "failed"
                row.retry_count = (row.retry_count or 0) + 1
                db.commit()

    def resume_incomplete(self, tenant_id: str) -> list[dict[str, Any]]:
        """Return every propagation a crash left ``pending``/``failed`` so it can
        be re-driven. Re-driving is safe because the idempotency key is stable."""
        from app.db.knowledge_models import KnowledgeSyncEventRow
        from sqlalchemy import select

        with self._sf() as db:
            self._bind(db)
            rows = (
                db.execute(
                    select(KnowledgeSyncEventRow).where(
                        KnowledgeSyncEventRow.tenant_id == tenant_id,
                        KnowledgeSyncEventRow.state.in_(("pending", "failed")),
                    )
                )
                .scalars()
                .all()
            )
            return [
                {
                    "idempotency_key": r.idempotency_key,
                    "event_id": r.event_id,
                    "current_domain_id": r.current_domain_id,
                    "origin_domain_id": r.origin_domain_id,
                    "lineage": list(r.lineage or []),
                    "state": r.state,
                    "retry_count": r.retry_count,
                    "tombstone": bool(r.tombstone),
                }
                for r in rows
            ]

    def lineage_for(self, event_id: str, target_domain_id: str) -> list[str]:
        from app.db.knowledge_models import KnowledgeSyncEventRow
        from sqlalchemy import select

        with self._sf() as db:
            self._bind(db)
            row = db.execute(
                select(KnowledgeSyncEventRow.lineage).where(
                    KnowledgeSyncEventRow.event_id == event_id,
                    KnowledgeSyncEventRow.current_domain_id == target_domain_id,
                )
            ).first()
        return list(row[0]) if row else []


__all__ = [
    "BeginResult",
    "PostgresSyncLedger",
    "PropagationOutcome",
    "SyncEvent",
    "derive_event_id",
    "derive_idempotency_key",
]
