"""Phase 6.2.5 — capability-layer adapter for Timeline Intelligence Engine.

Wraps the Phase 6.2.2 / 6.2.3 / 6.2.4 ``DefaultTimelineWriter`` +
``DefaultTimelineReader`` + ``DefaultCausalLinkResolver`` behind plain
async functions that take a
:class:`app.cognitive.protocols.tenant_scope.TenantScope` envelope.

**Purpose:** the cognitive substrate's downstream consumers (Phase
6.4 cognitive loop, Phase 7.T timeline dashboard, the 6 capability
layers from design doc §11.1) consume this adapter rather than
importing the protocol Default* classes directly.

**Per-capability surface** (mirrors the 6.1.9 cognitive/memory/adapter
pattern): each adapter function corresponds to one of the 8 protocol
methods. Callers import the function directly rather than
instantiating the Default class.

**Dormant-by-flag rollout preserved:** every adapter function
delegates to the Default* class instance, which performs the
``cognitive_timeline_enabled`` flag check. Flag-off behaviour ([]
for readers, None for writers) flows through cleanly.

**Tenancy ironclad:** every adapter function takes ``TenantScope``;
no free-form ``tenant_id`` parameter. The Default* classes receive
the scope and enforce tenant binding at write/read time.

**No new functionality.** This module is a wire-through. After
Phase 6.2.5 lands, downstream phases (6.4 loop, 7.T UI) consume
this adapter rather than importing
``app.cognitive.timeline.protocols`` directly.
"""
from __future__ import annotations

from datetime import datetime  # noqa: F401 — kept for downstream type hints
from typing import TYPE_CHECKING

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


# ---------------------------------------------------------------------------
# Lazy class accessors — keep import-time graph small for tests.
# ---------------------------------------------------------------------------


def _writer():
    from app.cognitive.timeline.protocols import DefaultTimelineWriter

    return DefaultTimelineWriter()


def _reader():
    from app.cognitive.timeline.protocols import DefaultTimelineReader

    return DefaultTimelineReader()


def _causal():
    from app.cognitive.timeline.protocols import DefaultCausalLinkResolver

    return DefaultCausalLinkResolver()


# ---------------------------------------------------------------------------
# 1 — TimelineWriter capabilities (Phase 6.2.2).
# ---------------------------------------------------------------------------


async def append_event(
    *,
    scope: TenantScope,
    event: TimelineEvent,
) -> None:
    """Persist a timeline event (delegates to DefaultTimelineWriter.append).

    Dormant-by-flag: when ``cognitive_timeline_enabled`` is False for
    the tenant, returns silently (no DB write, no audit). Cross-tenant
    attempts (scope.tenant_id != event.tenant_id) raise
    :class:`app.cognitive.timeline.errors.CrossTenantTimelineRejected`
    BEFORE any DB mutation.
    """
    _writer().append(event, scope)
    return None


async def declare_deadline(
    *,
    scope: TenantScope,
    deadline: TimelineDeadline,
) -> None:
    """Declare a future deadline (delegates to DefaultTimelineWriter)."""
    _writer().declare_deadline(deadline, scope)
    return None


async def mark_unresolved(
    *,
    scope: TenantScope,
    item: TimelineUnresolvedItem,
) -> None:
    """Mark a question/approval/blocked task as unresolved + ageing."""
    _writer().mark_unresolved(item, scope)
    return None


# ---------------------------------------------------------------------------
# 2 — TimelineReader capabilities (Phase 6.2.3).
# ---------------------------------------------------------------------------


async def query_events(
    *,
    scope: TenantScope,
    query: TimelineQuery,
) -> list[TimelineEvent]:
    """Tenant-scoped event retrieval. Returns ``[]`` when the
    cognitive_timeline_enabled flag is off."""
    return _reader().query_events(query, scope)


async def upcoming_deadlines(
    *,
    scope: TenantScope,
    within_seconds: int = 86400,
    profile: "UserTemporalProfile | None" = None,
) -> list[TimelineDeadline]:
    """Active deadlines in [now, now+within_seconds]. When ``profile``
    is provided, TSRL ``derive_context`` filters to deadlines whose
    ``due_at`` falls in business hours."""
    return _reader().upcoming_deadlines(
        scope, within_seconds=within_seconds, profile=profile
    )


async def unresolved_items(
    *,
    scope: TenantScope,
    min_age_score: float = 0.0,
    profile: "UserTemporalProfile | None" = None,
) -> list[TimelineUnresolvedItem]:
    """Ageing items above the age_score threshold. When ``profile``
    is provided, TSRL ``classify_expectation`` recomputes age_score
    on read (the more actionable view)."""
    return _reader().unresolved_items(
        scope, min_age_score=min_age_score, profile=profile
    )


# ---------------------------------------------------------------------------
# 3 — CausalLinkResolver capabilities (Phase 6.2.4).
# ---------------------------------------------------------------------------


async def resolve_causal_links_for(
    *,
    scope: TenantScope,
    event_id: str,
) -> list[CausalLink]:
    """Return all causal links touching ``event_id`` (as cause OR
    effect), scoped by tenant."""
    return _causal().resolve_for(event_id, scope)


async def infer_new_causal_links(
    *,
    scope: TenantScope,
    since_event_id: str | None = None,
) -> list[CausalLink]:
    """Run the 3 hand-tuned heuristics over recent events, persist
    inferences with confidence >= 0.5, return the persisted list."""
    return _causal().infer_new_links(scope, since_event_id=since_event_id)


__all__ = [
    "append_event",
    "declare_deadline",
    "infer_new_causal_links",
    "mark_unresolved",
    "query_events",
    "resolve_causal_links_for",
    "unresolved_items",
    "upcoming_deadlines",
]
