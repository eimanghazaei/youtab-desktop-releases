"""Timeline writer + reader + causal-link resolver protocols.

All three skeleton-only at Phase 6.0; Phase 6.2 (Timeline Intelligence
Engine) wires the production implementations.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from app.cognitive.protocols.errors import NotImplementedYet
from app.cognitive.protocols.tenant_scope import TenantScope
from app.cognitive.timeline.models import (
    CausalLink,
    TimelineDeadline,
    TimelineEvent,
    TimelineQuery,
    TimelineUnresolvedItem,
)

if TYPE_CHECKING:
    from app.memory.temporal import UserTemporalProfile


class TimelineWriter(Protocol):
    def append(self, event: TimelineEvent, scope: TenantScope) -> None: ...
    def declare_deadline(self, deadline: TimelineDeadline, scope: TenantScope) -> None: ...
    def mark_unresolved(self, item: TimelineUnresolvedItem, scope: TenantScope) -> None: ...


class TimelineReader(Protocol):
    def query_events(self, query: TimelineQuery, scope: TenantScope) -> list[TimelineEvent]: ...
    def upcoming_deadlines(
        self,
        scope: TenantScope,
        *,
        within_seconds: int = 86400,
        profile: "UserTemporalProfile | None" = None,
    ) -> list[TimelineDeadline]: ...
    def unresolved_items(
        self,
        scope: TenantScope,
        *,
        min_age_score: float = 0.0,
        profile: "UserTemporalProfile | None" = None,
    ) -> list[TimelineUnresolvedItem]: ...


class CausalLinkResolver(Protocol):
    def resolve_for(self, event_id: str, scope: TenantScope) -> list[CausalLink]: ...
    def infer_new_links(
        self, scope: TenantScope, *, since_event_id: str | None = None
    ) -> list[CausalLink]: ...


# ---------------------------------------------------------------------------
# Skeleton defaults — every method raises NotImplementedYet(phase="6.2").
# ---------------------------------------------------------------------------


class DefaultTimelineWriter:
    """Phase 6.2.2 ★ — production TimelineWriter.

    Delivers on the Phase 6.0.2 ``NotImplementedYet(phase="6.2")``
    contract. Each method:

    1. Reads the per-tenant ``cognitive_timeline_enabled`` flag. If
       OFF (default-false), returns ``None`` silently — no DB write,
       no audit emission. This honours the dormant-by-flag rollout
       discipline (operator-locked at Phase 6.0.1).
    2. Otherwise delegates to the session-bound helper in
       :mod:`app.cognitive.timeline.writer`, which writes the table
       row + audit row in a single session.
    3. Cross-tenant attempts raise
       :class:`app.cognitive.timeline.errors.CrossTenantTimelineRejected`
       BEFORE any DB mutation (OWASP A01 defence).

    Phase 6.2.5 wires this implementation into the capability-layer
    adapter (chatbot / multi-agent / autonomous-agent / workflow /
    IDE copilot / code intelligence).
    """

    def append(self, event: TimelineEvent, scope: TenantScope) -> None:
        from app.cognitive.feature_flags import is_flag_enabled
        from app.cognitive.timeline.writer import insert_event_in_session
        from app.db.database import SessionLocal

        if not is_flag_enabled(scope.tenant_id, "cognitive_timeline_enabled"):
            return None
        with SessionLocal() as db:
            insert_event_in_session(db, scope=scope, event=event)
            db.commit()
        return None

    def declare_deadline(self, deadline: TimelineDeadline, scope: TenantScope) -> None:
        from app.cognitive.feature_flags import is_flag_enabled
        from app.cognitive.timeline.writer import insert_deadline_in_session
        from app.db.database import SessionLocal

        if not is_flag_enabled(scope.tenant_id, "cognitive_timeline_enabled"):
            return None
        with SessionLocal() as db:
            insert_deadline_in_session(db, scope=scope, deadline=deadline)
            db.commit()
        return None

    def mark_unresolved(self, item: TimelineUnresolvedItem, scope: TenantScope) -> None:
        from app.cognitive.feature_flags import is_flag_enabled
        from app.cognitive.timeline.writer import insert_unresolved_in_session
        from app.db.database import SessionLocal

        if not is_flag_enabled(scope.tenant_id, "cognitive_timeline_enabled"):
            return None
        with SessionLocal() as db:
            insert_unresolved_in_session(db, scope=scope, item=item)
            db.commit()
        return None


class DefaultTimelineReader:
    """Phase 6.2.3 ★ — production TimelineReader with TSRL integration.

    Delivers on the Phase 6.0.2 ``NotImplementedYet(phase="6.2")``
    contract. Three methods:

    * ``query_events`` — tenant-scoped event retrieval, bounded by
      :data:`app.cognitive.timeline.limits.MAX_TIMELINE_QUERY_LIMIT`.
    * ``upcoming_deadlines`` — active deadlines within the
      ``within_seconds`` window; optionally TSRL-filtered to
      business hours (when ``profile`` is supplied).
    * ``unresolved_items`` — ageing items with optional TSRL
      ``classify_expectation``-derived age_score recompute (when
      ``profile`` is supplied).

    **TSRL coupling discipline** (★ load-bearing): the
    ``profile: UserTemporalProfile | None = None`` kwarg is an
    OPTIONAL extension of the Phase 6.0.2 protocol surface. Callers
    that don't supply a profile get the stored-state behaviour. Phase
    7.M / 6.4 will own profile persistence; Phase 6.2 reads only.

    **Dormant-by-flag rollout:** all methods return ``[]`` silently
    when ``cognitive_timeline_enabled`` is False.
    """

    def query_events(
        self,
        query: TimelineQuery,
        scope: TenantScope,
    ) -> list[TimelineEvent]:
        from app.cognitive.feature_flags import is_flag_enabled
        from app.cognitive.timeline.reader import fetch_events_in_session
        from app.db.database import SessionLocal

        if not is_flag_enabled(scope.tenant_id, "cognitive_timeline_enabled"):
            return []
        with SessionLocal() as db:
            return fetch_events_in_session(db, scope=scope, query=query)

    def upcoming_deadlines(
        self,
        scope: TenantScope,
        *,
        within_seconds: int = 86400,
        profile: "UserTemporalProfile | None" = None,
    ) -> list[TimelineDeadline]:
        from app.cognitive.feature_flags import is_flag_enabled
        from app.cognitive.timeline.reader import (
            fetch_upcoming_deadlines_in_session,
        )
        from app.db.database import SessionLocal

        if not is_flag_enabled(scope.tenant_id, "cognitive_timeline_enabled"):
            return []
        with SessionLocal() as db:
            return fetch_upcoming_deadlines_in_session(
                db,
                scope=scope,
                within_seconds=within_seconds,
                profile=profile,
            )

    def unresolved_items(
        self,
        scope: TenantScope,
        *,
        min_age_score: float = 0.0,
        profile: "UserTemporalProfile | None" = None,
    ) -> list[TimelineUnresolvedItem]:
        from app.cognitive.feature_flags import is_flag_enabled
        from app.cognitive.timeline.reader import (
            fetch_unresolved_items_in_session,
        )
        from app.db.database import SessionLocal

        if not is_flag_enabled(scope.tenant_id, "cognitive_timeline_enabled"):
            return []
        with SessionLocal() as db:
            return fetch_unresolved_items_in_session(
                db,
                scope=scope,
                min_age_score=min_age_score,
                profile=profile,
            )


class DefaultCausalLinkResolver:
    """Phase 6.2.4 — production CausalLinkResolver.

    Delivers on the Phase 6.0.2 ``NotImplementedYet(phase="6.2")``
    contract. Two methods:

    * ``resolve_for(event_id, scope)`` — returns all causal links
      touching the event (as cause OR effect), scoped by tenant.
    * ``infer_new_links(scope, since_event_id=None)`` — runs the
      three hand-tuned heuristics (temporal proximity / shared actor
      / parent_event_id) over the recent event horizon, persists
      links with confidence >= 0.5, returns the persisted list.

    Storage composition (ADR 0009): causal links share the
    ``memory_engineering`` overlay table with
    ``engineering_kind="causal_event"``. One storage, two namespaced
    shapes (CausalLink ↔ CausalEventMemoryPayload), 1:1 mapping
    property-tested in
    :mod:`tests.cognitive.test_timeline_causal`.

    Dormant-by-flag: both methods return ``[]`` silently when
    ``cognitive_timeline_enabled`` is False.
    """

    def resolve_for(self, event_id: str, scope: TenantScope) -> list[CausalLink]:
        from app.cognitive.feature_flags import is_flag_enabled
        from app.cognitive.timeline.causal import (
            fetch_causal_links_for_event_in_session,
        )
        from app.db.database import SessionLocal
        from app.memory.ownership import MemoryOwnershipScope

        if not is_flag_enabled(scope.tenant_id, "cognitive_timeline_enabled"):
            return []
        # ND-09: a causal-link read is a memory read. Derive the canonical
        # ownership scope from the authenticated envelope; a scope with no
        # principal raises rather than reading the organization.
        ownership = MemoryOwnershipScope.for_principal(
            tenant_id=scope.tenant_id, user_id=scope.user_id
        )
        with SessionLocal() as db:
            return fetch_causal_links_for_event_in_session(
                db, ownership=ownership, event_id=event_id
            )

    def infer_new_links(
        self, scope: TenantScope, *, since_event_id: str | None = None
    ) -> list[CausalLink]:
        from app.cognitive.feature_flags import is_flag_enabled
        from app.cognitive.timeline.causal import infer_new_links_in_session
        from app.db.database import SessionLocal

        if not is_flag_enabled(scope.tenant_id, "cognitive_timeline_enabled"):
            return []
        with SessionLocal() as db:
            result = infer_new_links_in_session(db, scope=scope, since_event_id=since_event_id)
            db.commit()
        return result


__all__ = [
    "CausalLinkResolver",
    "DefaultCausalLinkResolver",
    "DefaultTimelineReader",
    "DefaultTimelineWriter",
    "TimelineReader",
    "TimelineWriter",
]
