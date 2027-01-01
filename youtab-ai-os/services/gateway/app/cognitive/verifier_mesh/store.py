"""Durable, scope-isolated persistence for fused verdicts.

Every query filters the caller's scope (tenant, and where given user/agent/run)
*before* rows are loaded — a verdict is never read across a tenant boundary.
Records are append-only and idempotent by ``verdict_id``.
"""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.cognitive.verifier_mesh.contracts import FusedVerdict

_VERDICT_NS = uuid.UUID("b2e1d0c9-8a76-4f54-9e32-1c0b9a8d7e6f")


@dataclass(frozen=True)
class VerdictScope:
    """The isolation coordinates a verdict is recorded and read under."""

    tenant_id: str
    subject_ref: str
    user_id: str | None = None
    agent_id: str | None = None
    run_id: str | None = None

    def __post_init__(self) -> None:
        if not self.tenant_id:
            raise ValueError("tenant_id is mandatory for a verdict scope")
        if not self.subject_ref:
            raise ValueError("subject_ref is mandatory for a verdict scope")


def derive_verdict_id(scope: VerdictScope, fused: FusedVerdict) -> str:
    """Deterministic id from scope + verdict content — re-recording an identical
    verdict for the same subject/run is idempotent, not a duplicate."""
    parts = (
        scope.tenant_id,
        scope.user_id or "",
        scope.agent_id or "",
        scope.run_id or "",
        scope.subject_ref,
        fused.verdict.value,
        fused.reason,
        "|".join(fused.contributing),
    )
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:32]
    return f"vv_{digest}"


@dataclass(frozen=True)
class StoredVerdict:
    verdict_id: str
    scope: VerdictScope
    verdict: str
    confidence: float
    reason: str
    signal_count: int
    conflicts: list[str]
    contributing: list[str]
    evidence_refs: list[str]


class PostgresVerdictLedger:
    """Append-only verdict store over ``cognitive_verifier_verdict``."""

    def __init__(self, *, session_factory: Callable[[], Any] | None = None) -> None:
        if session_factory is None:
            from app.db.database import SessionLocal

            session_factory = SessionLocal
        self._sf = session_factory

    def record(self, scope: VerdictScope, fused: FusedVerdict) -> str:
        """Persist a fused verdict; idempotent by derived id. Returns verdict_id."""
        from app.db.verifier_models import VerifierVerdictRow
        from sqlalchemy.exc import IntegrityError

        vid = derive_verdict_id(scope, fused)
        row = VerifierVerdictRow(
            verdict_id=vid,
            tenant_id=scope.tenant_id,
            user_id=scope.user_id,
            agent_id=scope.agent_id,
            run_id=scope.run_id,
            subject_ref=scope.subject_ref,
            verdict=fused.verdict.value,
            confidence=f"{fused.confidence:.6f}",
            reason=fused.reason,
            signal_count=fused.signal_count,
            conflict_count=len(fused.conflicts),
            signals=list(fused.contributing),
            conflicts=list(fused.conflicts),
            evidence_refs=list(fused.evidence_refs),
        )
        with self._sf() as db:
            db.add(row)
            try:
                db.commit()
            except IntegrityError:
                db.rollback()  # idempotent: identical verdict already recorded
        return vid

    def _to_stored(self, row: Any) -> StoredVerdict:
        return StoredVerdict(
            verdict_id=row.verdict_id,
            scope=VerdictScope(
                tenant_id=row.tenant_id,
                subject_ref=row.subject_ref,
                user_id=row.user_id,
                agent_id=row.agent_id,
                run_id=row.run_id,
            ),
            verdict=row.verdict,
            confidence=float(row.confidence),
            reason=row.reason,
            signal_count=row.signal_count,
            conflicts=list(row.conflicts or []),
            contributing=list(row.signals or []),
            evidence_refs=list(row.evidence_refs or []),
        )

    def get(self, *, tenant_id: str, verdict_id: str) -> StoredVerdict | None:
        """Scope-before-load: the tenant filter is in the WHERE clause, so a
        verdict from another tenant is never loaded even if its id is guessed."""
        from app.db.verifier_models import VerifierVerdictRow
        from sqlalchemy import select

        if not tenant_id:
            raise ValueError("tenant_id is required to read a verdict")
        with self._sf() as db:
            row = db.execute(
                select(VerifierVerdictRow).where(
                    VerifierVerdictRow.tenant_id == tenant_id,
                    VerifierVerdictRow.verdict_id == verdict_id,
                )
            ).scalar_one_or_none()
        return self._to_stored(row) if row is not None else None

    def for_run(self, *, tenant_id: str, run_id: str) -> list[StoredVerdict]:
        from app.db.verifier_models import VerifierVerdictRow
        from sqlalchemy import select

        if not tenant_id:
            raise ValueError("tenant_id is required to read verdicts")
        with self._sf() as db:
            rows = (
                db.execute(
                    select(VerifierVerdictRow)
                    .where(
                        VerifierVerdictRow.tenant_id == tenant_id,
                        VerifierVerdictRow.run_id == run_id,
                    )
                    .order_by(VerifierVerdictRow.id)
                )
                .scalars()
                .all()
            )
        return [self._to_stored(r) for r in rows]

    def count(self, *, tenant_id: str) -> int:
        from app.db.verifier_models import VerifierVerdictRow
        from sqlalchemy import func as sa_func
        from sqlalchemy import select

        with self._sf() as db:
            return int(
                db.execute(
                    select(sa_func.count(VerifierVerdictRow.id)).where(
                        VerifierVerdictRow.tenant_id == tenant_id
                    )
                ).scalar_one()
            )


__all__ = ["PostgresVerdictLedger", "StoredVerdict", "VerdictScope", "derive_verdict_id"]
