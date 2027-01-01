"""Consolidation jobs: episodic → semantic, and procedural learning.

These are the durable, resumable jobs ADR-0049 calls for. Each reads a bounded
window ``(cursor.window_end, now]``, writes promotions with provenance, and
advances a durable cursor — so a run is idempotent over its window and a crash
leaves resumable state rather than a half-promoted one.

Promotion rule (the behaviour the ADR names): a claim asserted by at least
``config.min_support`` *distinct* episodes is promoted to a semantic fact; a
claim asserted once is not. Every promotion records a provenance edge per source
episode and a confidence derived from the support count, and enqueues a Qdrant
outbox row so the mirror learns about the new fact through the same channel it
learns about every other write.

Determinism and idempotency come from derived ids: the semantic fact id is
``uuid5(tenant, claim_key)`` and the provenance edge is unique on
``(claim, source)``, so re-running over the same window updates one row and
inserts no duplicate edge. Nothing here reads an Engine or an LLM — consolidation
is a function of stored episodes and configured thresholds only (ND-02, ND-05).

Transaction boundary: the ``*_in_session`` cores do every write and advance the
cursor **without committing**, so the caller owns the commit. ``run_*`` wrap them
with commit. A test proves resumability by calling a core, rolling back to
simulate a crash (nothing persists, cursor unmoved), then calling it again and
committing (identical end state).
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from app.db.database import MemoryMaintenanceSessionLocal
from app.memory.consolidation_engine.config import (
    JOB_CONTRACT_VERSION,
    STAGE_CONSOLIDATING,
    STAGE_PROMOTED,
    ConsolidationConfig,
    get_consolidation_config,
)
from app.memory.consolidation_engine.models import (
    PROVENANCE_CONTRACT_VERSION,
    MemoryConsolidationCursor,
)
from app.memory.consolidation_engine.provenance import (
    confidence_from_support,
    current_stage,
    record_provenance_edge,
    record_stage_transition,
)
from app.memory.embeddings import get_embedding_provider
from app.memory.models import (
    MemoryAuthorityDecision,
    MemoryEntity,
    MemoryEpisodic,
    MemoryOutbox,
    MemoryProcedure,
    MemorySemantic,
)
from app.memory.tombstone import STATE_ACTIVE
from app.memory.types import MemoryKind
from sqlalchemy import select
from sqlalchemy.orm import Session

#: Namespace for every derived id this engine mints. Stable, so the same claim
#: always resolves to the same semantic-fact id across runs and processes.
_NS = uuid.UUID("6f2a1e2c-0049-4c0d-9a49-c05015da7e00")

EPISODIC_TO_SEMANTIC = "episodic_to_semantic"
PROCEDURAL_LEARNING = "procedural_learning"


@dataclass
class ConsolidationReport:
    job_name: str
    window_start: datetime | None
    window_end: datetime
    episodes_scanned: int = 0
    promoted: int = 0
    updated: int = 0
    skipped_low_support: int = 0
    provenance_edges: int = 0
    outbox_enqueued: int = 0
    promoted_ids: list[str] = field(default_factory=list)


def _merge_reports(
    job_name: str, now: datetime, reports: list[ConsolidationReport]
) -> ConsolidationReport:
    merged = ConsolidationReport(job_name=job_name, window_start=None, window_end=now)
    for report in reports:
        for name in (
            "episodes_scanned",
            "promoted",
            "updated",
            "skipped_low_support",
            "provenance_edges",
            "outbox_enqueued",
        ):
            setattr(merged, name, getattr(merged, name) + getattr(report, name))
        merged.promoted_ids.extend(report.promoted_ids)
    return merged


def _authority_signature(decision: MemoryAuthorityDecision) -> tuple[Any, ...]:
    """Substantive authority shared by writes; excludes receipt-local ids."""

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


def _scope_partitions(
    db: Session, *, tenant_id: str, user_id: str | None, workspace_id: str | None
) -> list[tuple[str | None, str | None, str, tuple[str, ...]]]:
    stmt = (
        select(MemoryEpisodic.user_id, MemoryAuthorityDecision)
        .join(
            MemoryAuthorityDecision,
            MemoryAuthorityDecision.id == MemoryEpisodic.authority_decision_id,
        )
        .where(
            MemoryEpisodic.tenant_id == tenant_id, MemoryAuthorityDecision.tenant_id == tenant_id
        )
    )
    if user_id is not None:
        stmt = stmt.where(MemoryEpisodic.user_id == user_id)
    if workspace_id is not None:
        stmt = stmt.where(MemoryAuthorityDecision.workspace_id == workspace_id)
    grouped: dict[tuple[Any, ...], list[str]] = defaultdict(list)
    for _scope_user, decision in db.execute(stmt).all():
        grouped[_authority_signature(decision)].append(decision.id)
    partitions = []
    for signature, decision_ids in grouped.items():
        scope_user, _agent, scope_workspace, *_rest = signature
        token = _derived_id(
            tenant_id, *("" if value is None else str(value) for value in signature)
        )
        partitions.append((scope_user, scope_workspace, token, tuple(sorted(set(decision_ids)))))
    return partitions


def _now() -> datetime:
    return datetime.now(UTC)


def _derived_id(*parts: str) -> str:
    return str(uuid.uuid5(_NS, "\x1f".join(parts)))


def _norm(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _embed(text: str) -> list[float]:
    return get_embedding_provider().embed([text])[0]


# ---------------------------------------------------------------------------
# Cursor
# ---------------------------------------------------------------------------


def _read_cursor(
    db: Session,
    *,
    tenant_id: str,
    user_id: str | None,
    workspace_id: str | None,
    authority_decision_id: str | None,
    job_name: str,
) -> MemoryConsolidationCursor | None:
    return db.execute(
        select(MemoryConsolidationCursor).where(
            MemoryConsolidationCursor.tenant_id == tenant_id,
            MemoryConsolidationCursor.user_id == (user_id or ""),
            MemoryConsolidationCursor.workspace_id == (workspace_id or ""),
            MemoryConsolidationCursor.authority_decision_id == (authority_decision_id or ""),
            MemoryConsolidationCursor.job_name == job_name,
        )
    ).scalar_one_or_none()


def _advance_cursor(
    db: Session,
    *,
    tenant_id: str,
    user_id: str | None,
    workspace_id: str | None,
    authority_decision_id: str | None,
    job_name: str,
    window_end: datetime,
) -> None:
    cursor = _read_cursor(
        db,
        tenant_id=tenant_id,
        user_id=user_id,
        workspace_id=workspace_id,
        authority_decision_id=authority_decision_id,
        job_name=job_name,
    )
    if cursor is None:
        db.add(
            MemoryConsolidationCursor(
                id=_derived_id(
                    tenant_id,
                    user_id or "",
                    workspace_id or "",
                    authority_decision_id or "",
                    "cursor",
                    job_name,
                ),
                tenant_id=tenant_id,
                user_id=user_id or "",
                workspace_id=workspace_id or "",
                authority_decision_id=authority_decision_id or "",
                job_name=job_name,
                window_end=window_end,
                contract_version=PROVENANCE_CONTRACT_VERSION,
            )
        )
    else:
        cursor.window_end = window_end


def _ensure_stage(
    db: Session, *, tenant_id: str, memory_kind: str, memory_id: str, stage: str, reason: str
) -> None:
    """Append a stage transition only if the memory is not already there.

    Keeps re-runs idempotent: a second consolidation of the same window does not
    pile identical transitions onto a memory that is already at the stage.
    """
    if (
        current_stage(db, tenant_id=tenant_id, memory_kind=memory_kind, memory_id=memory_id)
        == stage
    ):
        return
    record_stage_transition(
        db,
        tenant_id=tenant_id,
        memory_kind=memory_kind,
        memory_id=memory_id,
        stage=stage,
        reason=reason,
    )


# ---------------------------------------------------------------------------
# Claim extraction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Claim:
    subject: str
    predicate: str
    object: str

    @property
    def key(self) -> str:
        return _derived_id(_norm(self.subject), _norm(self.predicate), _norm(self.object))

    @property
    def text(self) -> str:
        return f"{self.subject} {self.predicate} {self.object}"


def _claims_from_episode(row: MemoryEpisodic) -> list[_Claim]:
    """Extract the structured claims an episode asserts.

    The write path (chat / agents) tags an episode with the claims it makes in
    ``provenance['claims']`` — a list of ``{subject, predicate, object}``. This
    keeps consolidation deterministic and engine-neutral: it groups on stored
    structure, not on a fresh model call.
    """
    provenance = row.provenance if isinstance(row.provenance, dict) else {}
    claims_raw = provenance.get("claims")
    claims: list[_Claim] = []
    if isinstance(claims_raw, list):
        for item in claims_raw:
            if not isinstance(item, dict):
                continue
            subject = str(item.get("subject", "")).strip()
            predicate = str(item.get("predicate", "")).strip()
            obj = str(item.get("object", "")).strip()
            if subject and predicate and obj:
                claims.append(_Claim(subject=subject, predicate=predicate, object=obj))
    return claims


# ---------------------------------------------------------------------------
# Episodic → semantic
# ---------------------------------------------------------------------------


def _scan_window(
    db: Session,
    *,
    tenant_id: str,
    user_id: str | None,
    workspace_id: str | None = None,
    authority_decision_id: str | None = None,
    source_authority_ids: tuple[str, ...] | None = None,
    window_start: datetime | None,
    window_end: datetime,
) -> list[MemoryEpisodic]:
    """Every active episode in the window, tenant/user scope applied in the query.

    No recency limit: the whole window is the input to consolidation, so an old
    episode that keeps asserting a claim still counts toward its support.
    """
    stmt = select(MemoryEpisodic).where(
        MemoryEpisodic.tenant_id == tenant_id,
        MemoryEpisodic.memory_lifecycle_state == STATE_ACTIVE,
        MemoryEpisodic.occurred_at <= window_end,
    )
    if user_id is not None:
        stmt = stmt.where(MemoryEpisodic.user_id == user_id)
    if workspace_id is not None:
        stmt = stmt.join(
            MemoryAuthorityDecision,
            MemoryAuthorityDecision.id == MemoryEpisodic.authority_decision_id,
        ).where(MemoryAuthorityDecision.workspace_id == workspace_id)
    if source_authority_ids:
        stmt = stmt.where(MemoryEpisodic.authority_decision_id.in_(source_authority_ids))
    if window_start is not None:
        stmt = stmt.where(MemoryEpisodic.occurred_at > window_start)
    stmt = stmt.order_by(MemoryEpisodic.occurred_at.asc(), MemoryEpisodic.id.asc())
    return list(db.execute(stmt).scalars().all())


def _upsert_entity(
    db: Session,
    *,
    tenant_id: str,
    user_id: str | None,
    agent_id: str | None,
    workspace_id: str | None,
    authority_decision_id: str,
    name: str,
) -> str:
    # Entities are tenant concepts; claim authority lives on the scoped
    # semantic row, not by duplicating the concept for every principal.
    entity_id = _derived_id(tenant_id, "entity", _norm(name))
    existing = db.execute(
        select(MemoryEntity.id).where(MemoryEntity.id == entity_id)
    ).scalar_one_or_none()
    if existing is not None:
        return existing
    db.add(
        MemoryEntity(
            id=entity_id,
            tenant_id=tenant_id,
            owner_user_id=user_id,
            owner_agent_id=agent_id,
            workspace_id=workspace_id,
            name=name,
            kind="concept",
        )
    )
    return entity_id


def _derived_authority(db: Session, sources: list[MemoryEpisodic]) -> dict[str, Any]:
    """Bind a derivation to one exact source principal or quarantine it.

    The source write decision remains the authority reference; consolidation
    does not mint promotion/adoption authority. Mixed ownership is unresolved
    rather than guessed or collapsed to tenant scope.
    """

    principals = {(row.user_id, row.agent_id) for row in sources}
    if len(principals) != 1 or not sources:
        return {"governance_state": "unresolved"}
    decisions = list(
        db.execute(
            select(MemoryAuthorityDecision).where(
                MemoryAuthorityDecision.id.in_([row.authority_decision_id for row in sources])
            )
        ).scalars()
    )
    workspace_ids = {row.workspace_id for row in decisions}
    if (
        len(decisions) != len({row.authority_decision_id for row in sources})
        or len(workspace_ids) != 1
        or len({_authority_signature(row) for row in decisions}) != 1
    ):
        return {"governance_state": "unresolved"}
    user_id, agent_id = next(iter(principals))
    return {
        "user_id": user_id,
        "agent_id": agent_id,
        "workspace_id": next(iter(workspace_ids)),
        "authority_decision_id": sorted(row.authority_decision_id for row in sources)[0],
        "governance_state": "admitted",
    }


def consolidate_episodic_to_semantic_in_session(
    db: Session,
    *,
    tenant_id: str,
    now: datetime,
    user_id: str | None = None,
    workspace_id: str | None = None,
    authority_decision_id: str | None = None,
    source_authority_ids: tuple[str, ...] | None = None,
    config: ConsolidationConfig | None = None,
) -> ConsolidationReport:
    """Core episodic→semantic consolidation. Writes everything; commits nothing."""
    config = config or get_consolidation_config()
    if authority_decision_id is None:
        reports = [
            consolidate_episodic_to_semantic_in_session(
                db,
                tenant_id=tenant_id,
                now=now,
                user_id=scope_user,
                workspace_id=scope_workspace,
                authority_decision_id=scope_authority,
                source_authority_ids=scope_source_ids,
                config=config,
            )
            for scope_user, scope_workspace, scope_authority, scope_source_ids in _scope_partitions(
                db, tenant_id=tenant_id, user_id=user_id, workspace_id=workspace_id
            )
        ]
        return _merge_reports(EPISODIC_TO_SEMANTIC, now, reports)
    cursor = _read_cursor(
        db,
        tenant_id=tenant_id,
        user_id=user_id,
        workspace_id=workspace_id,
        authority_decision_id=authority_decision_id,
        job_name=EPISODIC_TO_SEMANTIC,
    )
    window_start = cursor.window_end if cursor is not None else None

    report = ConsolidationReport(
        job_name=EPISODIC_TO_SEMANTIC, window_start=window_start, window_end=now
    )

    episodes = _scan_window(
        db,
        tenant_id=tenant_id,
        user_id=user_id,
        workspace_id=workspace_id,
        authority_decision_id=authority_decision_id,
        source_authority_ids=source_authority_ids or (authority_decision_id,),
        window_start=window_start,
        window_end=now,
    )
    report.episodes_scanned = len(episodes)

    # Group episodes by the claim each asserts.
    by_claim: dict[str, list[MemoryEpisodic]] = defaultdict(list)
    claim_by_key: dict[str, _Claim] = {}
    for episode in episodes:
        for claim in _claims_from_episode(episode):
            by_claim[claim.key].append(episode)
            claim_by_key[claim.key] = claim

    for key, sources in by_claim.items():
        claim = claim_by_key[key]
        # Distinct source episodes — a claim repeated inside one episode does
        # not inflate its support.
        distinct = sorted({ep.id for ep in sources})
        support = len(distinct)
        if support < config.min_support:
            report.skipped_low_support += 1
            continue

        confidence = confidence_from_support(support, config)
        earliest = min(ep.occurred_at for ep in sources)
        importance = max((ep.importance or 0.0) for ep in sources)
        scope_authority = _derived_authority(db, sources)
        semantic_id = _derived_id(
            tenant_id,
            str(scope_authority.get("user_id") or ""),
            str(scope_authority.get("workspace_id") or ""),
            authority_decision_id,
            "semantic",
            key,
        )
        subject_entity = _upsert_entity(
            db,
            tenant_id=tenant_id,
            user_id=scope_authority.get("user_id"),
            agent_id=scope_authority.get("agent_id"),
            workspace_id=scope_authority.get("workspace_id"),
            authority_decision_id=authority_decision_id,
            name=claim.subject,
        )

        fact = db.execute(
            select(MemorySemantic).where(MemorySemantic.id == semantic_id)
        ).scalar_one_or_none()
        changed = False
        if fact is None:
            derived_authority = scope_authority
            fact = MemorySemantic(
                id=semantic_id,
                tenant_id=tenant_id,
                subject_id=subject_entity,
                predicate=claim.predicate,
                object_id=None,
                object_literal=claim.object,
                embedding=_embed(claim.text),
                valid_from=earliest,
                valid_to=None,
                confidence=confidence,
                importance=importance,
                sources=distinct,
                cognitive_category="semantic",
                **derived_authority,
            )
            db.add(fact)
            changed = True
            report.promoted += 1
            report.promoted_ids.append(semantic_id)
        else:
            if fact.confidence != confidence or sorted(fact.sources or []) != distinct:
                fact.confidence = confidence
                fact.importance = importance
                fact.sources = distinct
                fact.valid_from = earliest
                changed = True
                report.updated += 1

        # Provenance: one durable edge per source episode.
        for episode in sources:
            if record_provenance_edge(
                db,
                tenant_id=tenant_id,
                target_kind=MemoryKind.SEMANTIC.value,
                target_id=semantic_id,
                source_kind=MemoryKind.EPISODIC.value,
                source_id=episode.id,
                method=EPISODIC_TO_SEMANTIC,
                confidence=confidence,
                source_tenant_id=episode.tenant_id,
                target_tenant_id=tenant_id,
            ):
                report.provenance_edges += 1
            _ensure_stage(
                db,
                tenant_id=tenant_id,
                memory_kind=MemoryKind.EPISODIC.value,
                memory_id=episode.id,
                stage=STAGE_CONSOLIDATING,
                reason=key,
            )

        _ensure_stage(
            db,
            tenant_id=tenant_id,
            memory_kind=MemoryKind.SEMANTIC.value,
            memory_id=semantic_id,
            stage=STAGE_PROMOTED,
            reason=key,
        )

        if changed:
            db.add(
                MemoryOutbox(
                    tenant_id=tenant_id,
                    kind=MemoryKind.SEMANTIC.value,
                    target_id=semantic_id,
                    authority_decision_id=fact.authority_decision_id,
                    operation="upsert",
                    payload={"id": semantic_id, "kind": MemoryKind.SEMANTIC.value},
                )
            )
            report.outbox_enqueued += 1

    _advance_cursor(
        db,
        tenant_id=tenant_id,
        user_id=user_id,
        workspace_id=workspace_id,
        authority_decision_id=authority_decision_id,
        job_name=EPISODIC_TO_SEMANTIC,
        window_end=now,
    )
    return report


def run_episodic_to_semantic(
    *,
    tenant_id: str,
    now: datetime | None = None,
    user_id: str | None = None,
    workspace_id: str | None = None,
    authority_decision_id: str | None = None,
    config: ConsolidationConfig | None = None,
    session_factory: Any = MemoryMaintenanceSessionLocal,
) -> ConsolidationReport:
    """Production entry point: open a session, consolidate, commit atomically."""
    from app.core.settings import get_settings

    if session_factory is MemoryMaintenanceSessionLocal:
        get_settings().assert_memory_maintenance_configured()
    now = now or _now()
    with session_factory() as db:
        report = consolidate_episodic_to_semantic_in_session(
            db,
            tenant_id=tenant_id,
            now=now,
            user_id=user_id,
            workspace_id=workspace_id,
            authority_decision_id=authority_decision_id,
            config=config,
        )
        db.commit()
    return report


# ---------------------------------------------------------------------------
# Procedural learning
# ---------------------------------------------------------------------------


def _procedures_from_episode(row: MemoryEpisodic) -> list[dict[str, Any]]:
    """Procedure observations an episode carries.

    ``provenance['procedure'] = {name, steps, outcome}`` where outcome is
    ``'success'`` or ``'failure'``. An agent that runs a tool sequence tags the
    episode with the procedure it exercised and whether it worked.
    """
    provenance = row.provenance if isinstance(row.provenance, dict) else {}
    proc = provenance.get("procedure")
    if isinstance(proc, dict) and proc.get("name"):
        return [proc]
    return []


def consolidate_procedural_in_session(
    db: Session,
    *,
    tenant_id: str,
    now: datetime,
    user_id: str | None = None,
    workspace_id: str | None = None,
    authority_decision_id: str | None = None,
    source_authority_ids: tuple[str, ...] | None = None,
    config: ConsolidationConfig | None = None,
) -> ConsolidationReport:
    """Learn procedures from repeated successful action sequences.

    A procedure is learned once ``config.procedure_min_support`` distinct
    episodes report it succeeding; its confidence is ``success/(success+failure)``
    and every contributing episode is recorded as provenance.
    """
    config = config or get_consolidation_config()
    if authority_decision_id is None:
        reports = [
            consolidate_procedural_in_session(
                db,
                tenant_id=tenant_id,
                now=now,
                user_id=scope_user,
                workspace_id=scope_workspace,
                authority_decision_id=scope_authority,
                source_authority_ids=scope_source_ids,
                config=config,
            )
            for scope_user, scope_workspace, scope_authority, scope_source_ids in _scope_partitions(
                db, tenant_id=tenant_id, user_id=user_id, workspace_id=workspace_id
            )
        ]
        return _merge_reports(PROCEDURAL_LEARNING, now, reports)
    cursor = _read_cursor(
        db,
        tenant_id=tenant_id,
        user_id=user_id,
        workspace_id=workspace_id,
        authority_decision_id=authority_decision_id,
        job_name=PROCEDURAL_LEARNING,
    )
    window_start = cursor.window_end if cursor is not None else None
    report = ConsolidationReport(
        job_name=PROCEDURAL_LEARNING, window_start=window_start, window_end=now
    )

    episodes = _scan_window(
        db,
        tenant_id=tenant_id,
        user_id=user_id,
        workspace_id=workspace_id,
        authority_decision_id=authority_decision_id,
        source_authority_ids=source_authority_ids or (authority_decision_id,),
        window_start=window_start,
        window_end=now,
    )
    report.episodes_scanned = len(episodes)

    by_name: dict[str, list[tuple[MemoryEpisodic, dict[str, Any]]]] = defaultdict(list)
    for episode in episodes:
        for proc in _procedures_from_episode(episode):
            by_name[str(proc["name"])].append((episode, proc))

    for name, observations in by_name.items():
        successes = [(ep, proc) for ep, proc in observations if proc.get("outcome") == "success"]
        failures = [(ep, proc) for ep, proc in observations if proc.get("outcome") == "failure"]
        success_sources = sorted({ep.id for ep, _ in successes})
        if len(success_sources) < config.procedure_min_support:
            report.skipped_low_support += 1
            continue

        scope_authority = _derived_authority(db, [ep for ep, _proc in observations])
        proc_id = _derived_id(
            tenant_id,
            str(scope_authority.get("user_id") or ""),
            str(scope_authority.get("workspace_id") or ""),
            authority_decision_id,
            "procedure",
            _norm(name),
        )
        latest_steps: list[Any] = []
        for _ep, proc in sorted(successes, key=lambda pair: pair[0].occurred_at):
            steps = proc.get("steps")
            if isinstance(steps, list):
                latest_steps = steps
        total = len(successes) + len(failures)
        confidence = len(successes) / total if total else 0.0

        procedure = db.execute(
            select(MemoryProcedure).where(MemoryProcedure.id == proc_id)
        ).scalar_one_or_none()
        changed = False
        if procedure is None:
            source_episodes = [ep for ep, _proc in observations]
            derived_authority = scope_authority
            procedure = MemoryProcedure(
                id=proc_id,
                tenant_id=tenant_id,
                name=name,
                description=None,
                steps=latest_steps,
                embedding=_embed(name),
                success_count=len(successes),
                failure_count=len(failures),
                importance=confidence,
                last_used_at=now,
                sources=sorted({ep.id for ep in source_episodes}),
                **derived_authority,
            )
            db.add(procedure)
            changed = True
            report.promoted += 1
            report.promoted_ids.append(proc_id)
        else:
            combined_sources = sorted(
                set(procedure.sources or []).union(ep.id for ep, _proc in observations)
            )
            if (
                procedure.success_count != len(successes)
                or procedure.failure_count != len(failures)
                or sorted(procedure.sources or []) != combined_sources
            ):
                procedure.success_count = len(successes)
                procedure.failure_count = len(failures)
                procedure.importance = confidence
                procedure.steps = latest_steps
                procedure.last_used_at = now
                procedure.sources = combined_sources
                changed = True
                report.updated += 1

        for episode, _proc in successes:
            if record_provenance_edge(
                db,
                tenant_id=tenant_id,
                target_kind=MemoryKind.PROCEDURAL.value,
                target_id=proc_id,
                source_kind=MemoryKind.EPISODIC.value,
                source_id=episode.id,
                method=PROCEDURAL_LEARNING,
                confidence=confidence,
                source_tenant_id=episode.tenant_id,
                target_tenant_id=tenant_id,
            ):
                report.provenance_edges += 1
            _ensure_stage(
                db,
                tenant_id=tenant_id,
                memory_kind=MemoryKind.EPISODIC.value,
                memory_id=episode.id,
                stage=STAGE_CONSOLIDATING,
                reason=name,
            )

        _ensure_stage(
            db,
            tenant_id=tenant_id,
            memory_kind=MemoryKind.PROCEDURAL.value,
            memory_id=proc_id,
            stage=STAGE_PROMOTED,
            reason=name,
        )

        if changed:
            db.add(
                MemoryOutbox(
                    tenant_id=tenant_id,
                    kind=MemoryKind.PROCEDURAL.value,
                    target_id=proc_id,
                    authority_decision_id=procedure.authority_decision_id,
                    operation="upsert",
                    payload={"id": proc_id, "kind": MemoryKind.PROCEDURAL.value},
                )
            )
            report.outbox_enqueued += 1

    _advance_cursor(
        db,
        tenant_id=tenant_id,
        user_id=user_id,
        workspace_id=workspace_id,
        authority_decision_id=authority_decision_id,
        job_name=PROCEDURAL_LEARNING,
        window_end=now,
    )
    return report


def run_procedural_learning(
    *,
    tenant_id: str,
    now: datetime | None = None,
    user_id: str | None = None,
    workspace_id: str | None = None,
    authority_decision_id: str | None = None,
    config: ConsolidationConfig | None = None,
    session_factory: Any = MemoryMaintenanceSessionLocal,
) -> ConsolidationReport:
    from app.core.settings import get_settings

    if session_factory is MemoryMaintenanceSessionLocal:
        get_settings().assert_memory_maintenance_configured()
    now = now or _now()
    with session_factory() as db:
        report = consolidate_procedural_in_session(
            db,
            tenant_id=tenant_id,
            now=now,
            user_id=user_id,
            workspace_id=workspace_id,
            authority_decision_id=authority_decision_id,
            config=config,
        )
        db.commit()
    return report


__all__ = [
    "EPISODIC_TO_SEMANTIC",
    "JOB_CONTRACT_VERSION",
    "PROCEDURAL_LEARNING",
    "ConsolidationReport",
    "consolidate_episodic_to_semantic_in_session",
    "consolidate_procedural_in_session",
    "run_episodic_to_semantic",
    "run_procedural_learning",
]
