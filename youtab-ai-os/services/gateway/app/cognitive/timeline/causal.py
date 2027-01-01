"""Phase 6.2.4 — CausalLinkResolver production helpers.

Hand-tuned v1 causal-inference heuristics + 1:1 mapping between the
:class:`app.cognitive.timeline.models.CausalLink` shape (cognitive
namespace) and the :class:`app.memory.engineering_payloads.CausalEventMemoryPayload`
shape (memory namespace).

**Storage composition (ADR 0009):** ``CausalLink`` does NOT get its
own table. Causal-link rows persist via the existing
``memory_engineering`` overlay (Phase 6.1.1) with:

* ``engineering_kind = "causal_event"``
* ``cognitive_category = "episodic"`` (timeline events are episodic-class)
* ``memory_id = effect_event_id`` (the consumer event hosts the link)
* ``payload = CausalEventMemoryPayload(...)`` JSON
* ``force_persist = False`` (causal inferences are heuristic; they
  decay with the underlying memories)

Property test :func:`test_causal_link_payload_round_trip_identity`
verifies the 1:1 mapping (CausalLink → payload → CausalLink is
identity within the 5-field shared schema).

**Inference heuristics v1 (operator Q11):**

* Temporal proximity (5-min window) → relation ``"triggered"``,
  confidence 0.6.
* Shared actor (24h window) → relation ``"enabled"``,
  confidence 0.5.
* Explicit ``parent_event_id`` → relation ``"caused"``,
  confidence 1.0.

**Persistence filter:** only links with confidence >= 0.5 get
persisted to memory_engineering and emit the
``COGNITIVE_TIMELINE_CAUSAL_LINK_INFERRED`` audit kind. Lower-
confidence candidates are returned by ``infer_new_links`` for caller
introspection but not stored.

**Bounded execution** (Phase 6.2.1 limits):

* ``MAX_CAUSAL_INFERENCE_CANDIDATES=200`` candidates per call.
* ``MAX_CAUSAL_INFERENCE_DEPTH=8`` for transitive walks (currently
  unused; reserved for Phase 6.x+ when chain-walks land).

**Tenancy ironclad (OWASP A01):** every fetch + insert filters by
``tenant_id``; cross-tenant links are physically unreachable.
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Iterable

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.admin.safety_controls.audit_kinds import (
    COGNITIVE_TIMELINE_CAUSAL_LINK_INFERRED,
)
from app.cognitive.protocols.tenant_scope import TenantScope
from app.cognitive.timeline.limits import (
    MAX_CAUSAL_INFERENCE_CANDIDATES,
)
from app.cognitive.timeline.models import CausalLink
from app.db.cognitive_memory_models import MemoryEngineering
from app.db.cognitive_timeline_models import TimelineEventRow
from app.memory.engineering_payloads import CausalEventMemoryPayload
from app.memory.models import MemoryAudit
from app.memory.ownership import MemoryOwnershipScope, visible_memory_id_subquery


# ---------------------------------------------------------------------------
# Heuristic thresholds (env-tunable in a future commit; v1 hand-set).
# ---------------------------------------------------------------------------


_TEMPORAL_PROXIMITY_WINDOW = timedelta(minutes=5)
_SHARED_ACTOR_WINDOW = timedelta(hours=24)
_PERSIST_CONFIDENCE_THRESHOLD = 0.5

# Relation strings — must remain in lockstep with the operator-locked
# allow-list in :class:`CausalEventMemoryPayload`
# (5-value Literal: caused / enabled / blocked / triggered / preceded).
_RELATION_PROXIMITY = "triggered"
_RELATION_SHARED_ACTOR = "enabled"
_RELATION_PARENT = "caused"


# ---------------------------------------------------------------------------
# 1:1 shape mapping — CausalLink <-> CausalEventMemoryPayload.
# ---------------------------------------------------------------------------


def causal_link_to_payload(link: CausalLink) -> CausalEventMemoryPayload:
    """Convert a cognitive :class:`CausalLink` to its memory-overlay
    :class:`CausalEventMemoryPayload` equivalent.

    The conversion is pure + total — every CausalLink maps to exactly
    one valid payload. The ``link_id`` and ``tenant_id`` fields live on
    the surrounding ``memory_engineering`` row, not on the payload
    itself (per ADR 0009 storage composition).
    """
    return CausalEventMemoryPayload(
        cause_event_id=link.from_event_id,
        effect_event_id=link.to_event_id,
        relation=link.relation,  # type: ignore[arg-type]
        confidence=link.confidence,
        evidence_refs=tuple(link.evidence_refs),
    )


def payload_to_causal_link(
    payload: CausalEventMemoryPayload,
    *,
    link_id: str,
    tenant_id: str,
) -> CausalLink:
    """Convert a memory-overlay :class:`CausalEventMemoryPayload` back
    to a cognitive :class:`CausalLink`.

    ``link_id`` + ``tenant_id`` come from the surrounding
    ``memory_engineering`` row (these are storage-layer concerns
    intentionally absent from the payload itself).

    Round-trip identity:
    ``payload_to_causal_link(causal_link_to_payload(L), link_id=L.link_id,
    tenant_id=L.tenant_id) == L`` for every CausalLink ``L``. Property
    tested.
    """
    return CausalLink(
        link_id=link_id,
        from_event_id=payload.cause_event_id,
        to_event_id=payload.effect_event_id,
        relation=payload.relation,
        confidence=payload.confidence,
        evidence_refs=tuple(payload.evidence_refs),
    )


# ---------------------------------------------------------------------------
# Pure-function inference heuristics.
# ---------------------------------------------------------------------------


def infer_temporal_proximity_links(
    events: Iterable[TimelineEventRow],
    *,
    tenant_id: str,
    window: timedelta = _TEMPORAL_PROXIMITY_WINDOW,
) -> list[CausalLink]:
    """Event-pair temporal-proximity heuristic.

    For every ordered pair (a, b) where a.occurred_at < b.occurred_at
    and (b.occurred_at - a.occurred_at) <= window, produces a link
    a → b with relation ``triggered`` + confidence 0.6.

    Pure function — no DB, no Pydantic-model side effects.
    """
    sorted_events = sorted(
        (e for e in events if e.tenant_id == tenant_id),
        key=lambda e: e.occurred_at or datetime.min,
    )
    links: list[CausalLink] = []
    for i, a in enumerate(sorted_events):
        for b in sorted_events[i + 1 :]:
            if a.occurred_at is None or b.occurred_at is None:
                continue
            delta = b.occurred_at - a.occurred_at
            if delta <= window and delta > timedelta(0):
                links.append(
                    CausalLink(
                        link_id=str(uuid.uuid4()),
                        from_event_id=a.event_id,
                        to_event_id=b.event_id,
                        relation=_RELATION_PROXIMITY,
                        confidence=0.6,
                        evidence_refs=(),
                    )
                )
            else:
                # sorted_events is monotonic — once delta exceeds the
                # window, no later b will be in range.
                break
            if len(links) >= MAX_CAUSAL_INFERENCE_CANDIDATES:
                return links
    return links


def infer_shared_actor_links(
    events: Iterable[TimelineEventRow],
    *,
    tenant_id: str,
    window: timedelta = _SHARED_ACTOR_WINDOW,
) -> list[CausalLink]:
    """Event-pair shared-actor heuristic.

    For every ordered pair (a, b) by the same actor where
    (b.occurred_at - a.occurred_at) <= window, produces a link
    a → b with relation ``enabled`` + confidence 0.5.
    """
    by_actor: dict[str, list[TimelineEventRow]] = defaultdict(list)
    for e in events:
        if e.tenant_id != tenant_id or e.actor is None:
            continue
        by_actor[e.actor].append(e)

    links: list[CausalLink] = []
    for actor_events in by_actor.values():
        sorted_actor = sorted(actor_events, key=lambda e: e.occurred_at or datetime.min)
        for i, a in enumerate(sorted_actor):
            for b in sorted_actor[i + 1 :]:
                if a.occurred_at is None or b.occurred_at is None:
                    continue
                delta = b.occurred_at - a.occurred_at
                if delta <= window and delta > timedelta(0):
                    links.append(
                        CausalLink(
                            link_id=str(uuid.uuid4()),
                            from_event_id=a.event_id,
                            to_event_id=b.event_id,
                            relation=_RELATION_SHARED_ACTOR,
                            confidence=0.5,
                            evidence_refs=(f"shared_actor:{a.actor}",),
                        )
                    )
                else:
                    break
                if len(links) >= MAX_CAUSAL_INFERENCE_CANDIDATES:
                    return links
    return links


def infer_parent_event_links(
    events: Iterable[TimelineEventRow],
    *,
    tenant_id: str,
) -> list[CausalLink]:
    """Explicit ``parent_event_id`` heuristic.

    For every event with ``parent_event_id`` set, produces a link
    parent → event with relation ``caused`` + confidence 1.0.
    """
    links: list[CausalLink] = []
    for e in events:
        if e.tenant_id != tenant_id:
            continue
        if e.parent_event_id is None:
            continue
        links.append(
            CausalLink(
                link_id=str(uuid.uuid4()),
                from_event_id=e.parent_event_id,
                to_event_id=e.event_id,
                relation=_RELATION_PARENT,
                confidence=1.0,
                evidence_refs=("explicit_parent_event_id",),
            )
        )
        if len(links) >= MAX_CAUSAL_INFERENCE_CANDIDATES:
            return links
    return links


# ---------------------------------------------------------------------------
# SQL helpers.
# ---------------------------------------------------------------------------


def insert_causal_links_in_session(
    db: Session,
    *,
    scope: TenantScope,
    links: list[CausalLink],
) -> list[CausalLink]:
    """Persist a list of causal links to memory_engineering.

    Filtering: only links with ``confidence >= 0.5`` are persisted +
    audit-emitted. Lower-confidence candidates are silently dropped
    (the caller can still introspect them via the inference output).

    Returns the list of links that were actually persisted.
    """
    persisted: list[CausalLink] = []
    for link in links:
        if link.confidence < _PERSIST_CONFIDENCE_THRESHOLD:
            continue
        payload = causal_link_to_payload(link)
        row = MemoryEngineering(
            id=link.link_id,
            memory_id=link.to_event_id,  # consumer event hosts the link
            tenant_id=scope.tenant_id,
            engineering_kind="causal_event",
            cognitive_category="episodic",
            payload=payload.model_dump(),
            force_persist=False,
        )
        db.add(row)
        db.add(
            MemoryAudit(
                tenant_id=scope.tenant_id,
                actor=scope.user_id or "system",
                action=COGNITIVE_TIMELINE_CAUSAL_LINK_INFERRED,
                target_kind="memory_engineering",
                target_id=link.link_id,
                details={
                    "tenant_id": scope.tenant_id,
                    "link_id": link.link_id,
                    "from_event_id": link.from_event_id,
                    "to_event_id": link.to_event_id,
                    "relation": link.relation,
                    "confidence": link.confidence,
                    "heuristic": link.evidence_refs[0]
                    if link.evidence_refs
                    else "temporal_proximity",
                },
            )
        )
        persisted.append(link)
    return persisted


def fetch_causal_links_for_event_in_session(
    db: Session,
    *,
    ownership: MemoryOwnershipScope,
    event_id: str,
) -> list[CausalLink]:
    """Fetch all causal links touching ``event_id`` (as cause OR effect).

    Reads from memory_engineering rows with engineering_kind=causal_event
    where the payload references ``event_id`` as either ``cause_event_id``
    or ``effect_event_id``.

    ND-09: both legs are scoped by canonical ownership, not by tenant.
    The ``as_cause`` leg is why this matters — it has no ``memory_id``
    predicate at all, so under the old tenant-only filter it read every
    ``causal_event`` row in the organization and inspected each payload.
    Ownership derives from the parent memory named by
    ``memory_engineering.memory_id``.
    """
    # The 1:1 mapping stores the consumer event_id in memory_engineering.memory_id;
    # the cause_event_id lives inside the payload. Fetch both legs:
    # (a) where memory_id = event_id → event is the effect (consumer).
    # (b) where payload.cause_event_id = event_id → event is the cause.
    stmt_as_effect = (
        select(MemoryEngineering)
        .where(MemoryEngineering.tenant_id == ownership.tenant_id)
        .where(MemoryEngineering.memory_id.in_(visible_memory_id_subquery(ownership)))
        .where(MemoryEngineering.engineering_kind == "causal_event")
        .where(MemoryEngineering.memory_id == event_id)
    )
    stmt_as_cause = (
        select(MemoryEngineering)
        .where(MemoryEngineering.tenant_id == ownership.tenant_id)
        .where(MemoryEngineering.memory_id.in_(visible_memory_id_subquery(ownership)))
        .where(MemoryEngineering.engineering_kind == "causal_event")
    )
    seen: set[str] = set()
    links: list[CausalLink] = []
    for row in db.execute(stmt_as_effect).scalars().all():
        if row.id in seen:
            continue
        seen.add(row.id)
        payload = CausalEventMemoryPayload(**(row.payload or {}))
        links.append(payload_to_causal_link(payload, link_id=row.id, tenant_id=row.tenant_id))
    # For "event is the cause", we must inspect each payload's cause_event_id.
    for row in db.execute(stmt_as_cause).scalars().all():
        if row.id in seen:
            continue
        payload_dict = row.payload or {}
        if payload_dict.get("cause_event_id") != event_id:
            continue
        seen.add(row.id)
        payload = CausalEventMemoryPayload(**payload_dict)
        links.append(payload_to_causal_link(payload, link_id=row.id, tenant_id=row.tenant_id))
    return links


def infer_new_links_in_session(
    db: Session,
    *,
    scope: TenantScope,
    since_event_id: str | None = None,
    horizon_hours: int = 168,
) -> list[CausalLink]:
    """Orchestrator: fetch candidate events for the tenant, run all
    three heuristics, persist links with confidence >= 0.5, return
    the full list of persisted links.

    ``since_event_id`` is a Phase 6.x+ extension point (currently
    ignored — v1 runs across the recent horizon for the tenant).
    ``horizon_hours`` defaults to 7 days.
    """
    cutoff = datetime.now(timezone.utc) - timedelta(hours=horizon_hours)
    stmt = (
        select(TimelineEventRow)
        .where(TimelineEventRow.tenant_id == scope.tenant_id)
        .where(TimelineEventRow.occurred_at >= cutoff)
        .order_by(TimelineEventRow.occurred_at)
        .limit(MAX_CAUSAL_INFERENCE_CANDIDATES)
    )
    events = list(db.execute(stmt).scalars().all())

    proximity = infer_temporal_proximity_links(events, tenant_id=scope.tenant_id)
    shared = infer_shared_actor_links(events, tenant_id=scope.tenant_id)
    parents = infer_parent_event_links(events, tenant_id=scope.tenant_id)
    all_candidates = proximity + shared + parents

    return insert_causal_links_in_session(db, scope=scope, links=all_candidates)


__all__ = [
    "causal_link_to_payload",
    "fetch_causal_links_for_event_in_session",
    "infer_new_links_in_session",
    "infer_parent_event_links",
    "infer_shared_actor_links",
    "infer_temporal_proximity_links",
    "insert_causal_links_in_session",
    "payload_to_causal_link",
]
