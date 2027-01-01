"""Restartable, non-destructive ownership backfill for derived Memory.

Only complete, unanimous provenance can admit a legacy row. Missing or mixed
source authority is durably quarantined; content, vectors and provenance are
never rewritten or deleted. Each bounded page and its keyset cursor commit in
one transaction, making a crash replay safe and progress resumable.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from app.db.database import SessionLocal
from app.memory.models import (
    MemoryAuthorityDecision,
    MemoryEpisodic,
    MemoryProcedure,
    MemorySemantic,
)
from sqlalchemy import JSON, bindparam, select, text

JOB_PREFIX = "wp12-derived-ownership-v1"


@dataclass(frozen=True)
class BackfillReport:
    scanned: int = 0
    admitted: int = 0
    unresolved: int = 0
    pages: int = 0


def _authority_signature(decision: MemoryAuthorityDecision) -> tuple[Any, ...]:
    return (
        decision.user_id,
        decision.agent_id,
        decision.workspace_id,
        decision.membership_id,
        decision.membership_generation,
        decision.workspace_authorization_version,
        decision.workspace_epoch,
        decision.operation,
        decision.purpose,
        decision.consent_basis,
        decision.retention_class,
        decision.retention_expires_at,
        decision.policy_epoch,
        decision.consent_epoch,
        decision.decision,
    )


def _source_authority(db: Any, row: Any) -> dict[str, Any] | None:
    source_ids = list(row.sources or [])
    if not source_ids:
        return None
    episodes = list(
        db.execute(
            select(MemoryEpisodic).where(
                MemoryEpisodic.id.in_(source_ids), MemoryEpisodic.tenant_id == row.tenant_id
            )
        ).scalars()
    )
    if len(episodes) != len(set(source_ids)):
        return None
    principals = {(ep.user_id, ep.agent_id) for ep in episodes}
    if len(principals) != 1:
        return None
    decision_ids = {ep.authority_decision_id for ep in episodes}
    decisions = list(
        db.execute(
            select(MemoryAuthorityDecision).where(
                MemoryAuthorityDecision.id.in_(decision_ids),
                MemoryAuthorityDecision.tenant_id == row.tenant_id,
                MemoryAuthorityDecision.decision == "allow",
            )
        ).scalars()
    )
    if (
        len(decisions) != len(decision_ids)
        or len({d.workspace_id for d in decisions}) != 1
        or len({_authority_signature(decision) for decision in decisions}) != 1
    ):
        return None
    user_id, agent_id = next(iter(principals))
    return {
        "user_id": user_id,
        "agent_id": agent_id,
        "workspace_id": decisions[0].workspace_id,
        "authority_decision_id": sorted(decision_ids)[0],
    }


def _quarantine(db: Any, *, kind: str, row: Any, reason: str) -> None:
    parameters = {
        "kind": kind,
        "memory_id": row.id,
        "tenant_id": row.tenant_id,
        "reason": reason,
        "source_ids": list(row.sources or []),
    }
    existing = db.execute(
        text(
            "SELECT 1 FROM memory_legacy_ownership_quarantine "
            "WHERE memory_kind=:kind AND memory_id=:memory_id"
        ),
        parameters,
    ).first()
    if existing is None:
        statement = text(
            "INSERT INTO memory_legacy_ownership_quarantine "
            "(memory_kind,memory_id,tenant_id,reason,source_ids) "
            "VALUES (:kind,:memory_id,:tenant_id,:reason,:source_ids)"
        ).bindparams(bindparam("source_ids", type_=JSON))
        db.execute(statement, parameters)
    row.governance_state = "quarantined"


def run_legacy_ownership_backfill(
    *,
    session_factory: Callable[[], Any] = SessionLocal,
    page_size: int = 250,
    crash_after_pages: int | None = None,
) -> BackfillReport:
    """Resume both derived kinds from their committed durable cursors."""

    total = BackfillReport()
    for kind, model in (("semantic", MemorySemantic), ("procedural", MemoryProcedure)):
        while True:
            job_name = f"{JOB_PREFIX}:{kind}"
            with session_factory() as db:
                state = (
                    db.execute(
                        text(
                            "SELECT last_id,completed_at FROM memory_legacy_backfill_state "
                            "WHERE job_name=:job_name"
                        ),
                        {"job_name": job_name},
                    )
                    .mappings()
                    .first()
                )
                if state and state["completed_at"] is not None:
                    late_unresolved = db.execute(
                        select(model.id).where(model.governance_state == "unresolved").limit(1)
                    ).first()
                    if late_unresolved is None:
                        break
                    # Expand remains live until contract enforcement has made
                    # new legacy writes impossible. A late row reopens the
                    # scan from the start, but admitted/quarantined rows are
                    # excluded, so this is idempotent and cannot rewrite them.
                    db.execute(
                        text(
                            "UPDATE memory_legacy_backfill_state SET last_id=NULL,"
                            "completed_at=NULL,updated_at=:now WHERE job_name=:job_name"
                        ),
                        {"job_name": job_name, "now": datetime.now(UTC)},
                    )
                    db.commit()
                    state = {"last_id": None, "completed_at": None}
                last_id = state["last_id"] if state else None
                stmt = select(model).where(model.governance_state == "unresolved")
                if last_id is not None:
                    stmt = stmt.where(model.id > last_id)
                rows = list(db.execute(stmt.order_by(model.id).limit(page_size)).scalars())
                if not rows:
                    now = datetime.now(UTC)
                    if state is None:
                        db.execute(
                            text(
                                "INSERT INTO memory_legacy_backfill_state "
                                "(job_name,memory_kind,completed_at,updated_at) "
                                "VALUES (:job_name,:kind,:now,:now)"
                            ),
                            {"job_name": job_name, "kind": kind, "now": now},
                        )
                    else:
                        db.execute(
                            text(
                                "UPDATE memory_legacy_backfill_state SET completed_at=:now,"
                                "updated_at=:now WHERE job_name=:job_name"
                            ),
                            {"job_name": job_name, "now": now},
                        )
                    db.commit()
                    break
                admitted = unresolved = 0
                for row in rows:
                    authority = _source_authority(db, row)
                    if authority is None:
                        _quarantine(
                            db, kind=kind, row=row, reason="ambiguous_or_missing_source_authority"
                        )
                        unresolved += 1
                    else:
                        for field, value in authority.items():
                            setattr(row, field, value)
                        row.governance_state = "admitted"
                        admitted += 1
                now = datetime.now(UTC)
                params = {
                    "job_name": job_name,
                    "kind": kind,
                    "last_id": rows[-1].id,
                    "scanned": len(rows),
                    "admitted": admitted,
                    "unresolved": unresolved,
                    "now": now,
                }
                if state is None:
                    db.execute(
                        text(
                            "INSERT INTO memory_legacy_backfill_state "
                            "(job_name,memory_kind,last_id,scanned,admitted,unresolved,updated_at) "
                            "VALUES (:job_name,:kind,:last_id,:scanned,:admitted,:unresolved,:now)"
                        ),
                        params,
                    )
                else:
                    db.execute(
                        text(
                            "UPDATE memory_legacy_backfill_state SET last_id=:last_id,"
                            "scanned=scanned+:scanned,admitted=admitted+:admitted,"
                            "unresolved=unresolved+:unresolved,updated_at=:now "
                            "WHERE job_name=:job_name"
                        ),
                        params,
                    )
                db.commit()
            total = BackfillReport(
                scanned=total.scanned + len(rows),
                admitted=total.admitted + admitted,
                unresolved=total.unresolved + unresolved,
                pages=total.pages + 1,
            )
            if crash_after_pages is not None and total.pages >= crash_after_pages:
                raise RuntimeError("simulated crash after committed backfill page")
    return total
