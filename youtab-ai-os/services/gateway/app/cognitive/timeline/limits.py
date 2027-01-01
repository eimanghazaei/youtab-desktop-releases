"""Phase 6.2.1 — bounded-execution policies for the Timeline substrate.

Operator-locked at 2026-05-16 per PHASE_06_2_DESIGN.md §5. These
constants are hard runtime guarantees that the timeline subsystem
honours.

Mirrors the discipline pattern from :mod:`app.memory.limits`
(Phase 6.1.1):

* Env-var configurable at module import time.
* Empty env value falls back to compiled default.
* Invalid env value (non-int) falls back silently.
* Every limit has a typed exception inheriting from
  :class:`TimelineLimitExceeded`.
"""

from __future__ import annotations

from typing import Final

from app.core.limits_policy import resolve_int_required


# ---------------------------------------------------------------------------
# Limits.
# ---------------------------------------------------------------------------


MAX_TIMELINE_QUERY_LIMIT: Final[int] = resolve_int_required(
    "TIMELINE_MAX_QUERY_LIMIT",
    default=500,
    constant="MAX_TIMELINE_QUERY_LIMIT",
    module="app.cognitive.timeline.limits",
)
"""Maximum events returned by :meth:`TimelineReader.query_events`.

Mirrors the Pydantic upper bound on
:class:`app.cognitive.timeline.models.TimelineQuery.limit` (le=500).
Callers requesting more get truncated AND audited."""


MAX_DEADLINE_WINDOW_SECONDS: Final[int] = resolve_int_required(
    "TIMELINE_MAX_DEADLINE_WINDOW_SECONDS",
    default=30 * 86400,
    constant="MAX_DEADLINE_WINDOW_SECONDS",
    module="app.cognitive.timeline.limits",
)
"""Maximum future window for
:meth:`TimelineReader.upcoming_deadlines.within_seconds`. Default 30
days. Wider requests get truncated to this value."""


MAX_CAUSAL_INFERENCE_DEPTH: Final[int] = resolve_int_required(
    "TIMELINE_MAX_CAUSAL_INFERENCE_DEPTH",
    default=8,
    constant="MAX_CAUSAL_INFERENCE_DEPTH",
    module="app.cognitive.timeline.limits",
)
"""Maximum depth for transitive causal-link walks. Mirrors
:data:`app.memory.limits.MAX_LINEAGE_DEPTH` from Phase 6.1.1 for
discipline consistency."""


MAX_CAUSAL_INFERENCE_CANDIDATES: Final[int] = resolve_int_required(
    "TIMELINE_MAX_CAUSAL_INFERENCE_CANDIDATES",
    default=200,
    constant="MAX_CAUSAL_INFERENCE_CANDIDATES",
    module="app.cognitive.timeline.limits",
)
"""Per single :meth:`CausalLinkResolver.infer_new_links` call.
Beyond this, the inference engine truncates the candidate set and
emits an audit row."""


# ---------------------------------------------------------------------------
# Exception hierarchy.
# ---------------------------------------------------------------------------


class TimelineLimitExceeded(Exception):
    """Base for every timeline limit-exceeded exception."""

    error_code: str = "timeline_limit_exceeded"
    http_status: int | None = 413


class TimelineQueryLimitExceeded(TimelineLimitExceeded):
    """Caller requested ``limit > MAX_TIMELINE_QUERY_LIMIT``."""

    error_code: str = "timeline_query_limit_exceeded"


class DeadlineWindowExceeded(TimelineLimitExceeded):
    """Caller requested ``within_seconds > MAX_DEADLINE_WINDOW_SECONDS``."""

    error_code: str = "timeline_deadline_window_exceeded"


class CausalInferenceDepthExceeded(TimelineLimitExceeded):
    """Transitive causal-link walk would exceed
    :data:`MAX_CAUSAL_INFERENCE_DEPTH`."""

    error_code: str = "timeline_causal_inference_depth_exceeded"

    def __init__(self, max_depth: int, partial: object = None) -> None:
        super().__init__(f"causal-link walk would exceed max_depth={max_depth}")
        self.max_depth = max_depth
        self.partial = partial


class CausalInferenceCandidatesExceeded(TimelineLimitExceeded):
    """``infer_new_links`` candidate set exceeds
    :data:`MAX_CAUSAL_INFERENCE_CANDIDATES`."""

    error_code: str = "timeline_causal_inference_candidates_exceeded"


__all__ = [
    "CausalInferenceCandidatesExceeded",
    "CausalInferenceDepthExceeded",
    "DeadlineWindowExceeded",
    "MAX_CAUSAL_INFERENCE_CANDIDATES",
    "MAX_CAUSAL_INFERENCE_DEPTH",
    "MAX_DEADLINE_WINDOW_SECONDS",
    "MAX_TIMELINE_QUERY_LIMIT",
    "TimelineLimitExceeded",
    "TimelineQueryLimitExceeded",
]
