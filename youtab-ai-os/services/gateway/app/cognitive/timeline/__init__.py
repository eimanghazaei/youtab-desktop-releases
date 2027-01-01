"""``cognitive/timeline/`` — events / deadlines / age decay / causality.

Skeleton-only at Phase 6.0. Every protocol method raises
:class:`app.cognitive.protocols.errors.NotImplementedYet` with
``phase="6.2"``. The Timeline Intelligence Engine ships its production
schema + retrieval + causal-link inference in Phase 6.2.

The shapes here are the **anti-shrink contract** — Phase 6.2 may extend
fields but cannot remove or rename them without a ROADMAP scope-reduction
row.
"""
from __future__ import annotations

from app.cognitive.timeline.errors import (
    CognitiveTimelineError,
    TimelineEventInvalid,
    TimelineUnavailable,
)
from app.cognitive.timeline.models import (
    CausalLink,
    TimelineDeadline,
    TimelineEvent,
    TimelineQuery,
    TimelineUnresolvedItem,
)
from app.cognitive.timeline.protocols import (
    CausalLinkResolver,
    TimelineReader,
    TimelineWriter,
)


__all__ = [
    "CausalLink",
    "CausalLinkResolver",
    "CognitiveTimelineError",
    "TimelineDeadline",
    "TimelineEvent",
    "TimelineEventInvalid",
    "TimelineQuery",
    "TimelineReader",
    "TimelineUnavailable",
    "TimelineUnresolvedItem",
    "TimelineWriter",
]
