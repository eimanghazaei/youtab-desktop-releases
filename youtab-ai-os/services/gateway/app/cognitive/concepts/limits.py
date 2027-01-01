"""Phase 6.3 Commit 6.3.1 — bounded-execution policies for the
Human Concept Understanding substrate.

Operator-locked per PHASE_06_3_DESIGN.md §5. Discipline pattern
mirrors :mod:`app.cognitive.loop.limits` (Phase 6.4.1) +
:mod:`app.cognitive.timeline.limits` (Phase 6.2.1):

* Resolved through :mod:`app.core.limits_policy`, which is declared in
  ``docker-compose.production.yml`` so the variable actually reaches the
  container — before Owner mandate §7 every name here was declared in no
  compose file at all, and the "env-var configurable" claim above was false
  as deployed.
* An empty or invalid value is treated as UNSET and **logged**, never
  silently swallowed, and never read as ``0``.
* A limit whose value is ``None`` asserts no artificial ceiling; consumers
  compare through :func:`app.core.limits_policy.exceeds`.
* Setting the variable to ``unbounded`` removes the ceiling at runtime.
* Every resolution is reported by
  :func:`app.core.limits_policy.effective_limits`.
* Every limit has a typed exception inheriting from
  :class:`ConceptLimitExceeded`.
"""

from __future__ import annotations

from typing import Final

from app.core.limits_policy import resolve_int, resolve_int_required


# ---------------------------------------------------------------------------
# Limits — 4 constants per design doc §5.
# ---------------------------------------------------------------------------


MAX_ACTIVE_GOALS_PER_USER: Final[int | None] = resolve_int(
    "CONCEPT_MAX_ACTIVE_GOALS_PER_USER",
    default=50,
    constant="MAX_ACTIVE_GOALS_PER_USER",
    module="app.cognitive.concepts.limits",
    allow_unbounded=True,
)
"""Maximum active goals returned by
:meth:`GoalStackReader.current_goals`. Beyond this, the reader
truncates AND emits an audit row (``cognitive_concept_goal_truncated``)
- audit kind landed at the truncation callsite in Phase 6.3.2."""


MAX_GOAL_LINEAGE_DEPTH: Final[int] = resolve_int_required(
    "CONCEPT_MAX_GOAL_LINEAGE_DEPTH",
    default=8,
    constant="MAX_GOAL_LINEAGE_DEPTH",
    module="app.cognitive.concepts.limits",
)
"""Maximum depth for :meth:`GoalStackReader.goal_lineage`. Mirrors
:data:`app.memory.limits.MAX_LINEAGE_DEPTH` (Phase 6.1.1) +
:data:`app.cognitive.timeline.limits.MAX_CAUSAL_INFERENCE_DEPTH`
(Phase 6.2.1) for discipline consistency."""


MAX_DECISION_PATTERN_MINING_HORIZON_DAYS: Final[int] = resolve_int_required(
    "CONCEPT_MAX_DECISION_PATTERN_MINING_HORIZON_DAYS",
    default=30,
    constant="MAX_DECISION_PATTERN_MINING_HORIZON_DAYS",
    module="app.cognitive.concepts.limits",
)
"""Maximum lookback for
:meth:`DecisionPatternMiner.refresh.since_days`. Bounds the audit
+ reflection scan that drives pattern updates."""


MAX_SIGNAL_DETECTION_MESSAGE_BYTES: Final[int] = resolve_int_required(
    "CONCEPT_MAX_SIGNAL_DETECTION_MESSAGE_BYTES",
    default=16384,
    constant="MAX_SIGNAL_DETECTION_MESSAGE_BYTES",
    module="app.cognitive.concepts.limits",
)
"""Defensive bound on
:meth:`IntentSignalDetector.detect.message` +
:meth:`StressSignalDetector.detect.message` input size. Beyond
this, the detector raises :class:`SignalDetectionMessageTooLarge`
BEFORE running the regex/keyword pass."""


# ---------------------------------------------------------------------------
# Exception hierarchy.
# ---------------------------------------------------------------------------


class ConceptLimitExceeded(Exception):
    """Base for every concept-bounded-execution limit-exceeded exception."""

    error_code: str = "concept_limit_exceeded"
    http_status: int | None = 413


class ActiveGoalsLimitExceeded(ConceptLimitExceeded):
    """Caller's tenant exceeds :data:`MAX_ACTIVE_GOALS_PER_USER`."""

    error_code: str = "concept_active_goals_limit_exceeded"


class GoalLineageDepthExceeded(ConceptLimitExceeded):
    """Lineage walk would exceed :data:`MAX_GOAL_LINEAGE_DEPTH`."""

    error_code: str = "concept_goal_lineage_depth_exceeded"


class DecisionPatternMiningHorizonExceeded(ConceptLimitExceeded):
    """``refresh(since_days=...)`` exceeds
    :data:`MAX_DECISION_PATTERN_MINING_HORIZON_DAYS`."""

    error_code: str = "concept_decision_pattern_mining_horizon_exceeded"


class SignalDetectionMessageTooLarge(ConceptLimitExceeded):
    """``detect(message=...)`` exceeds
    :data:`MAX_SIGNAL_DETECTION_MESSAGE_BYTES`."""

    error_code: str = "concept_signal_detection_message_too_large"


__all__ = [
    "ActiveGoalsLimitExceeded",
    "ConceptLimitExceeded",
    "DecisionPatternMiningHorizonExceeded",
    "GoalLineageDepthExceeded",
    "MAX_ACTIVE_GOALS_PER_USER",
    "MAX_DECISION_PATTERN_MINING_HORIZON_DAYS",
    "MAX_GOAL_LINEAGE_DEPTH",
    "MAX_SIGNAL_DETECTION_MESSAGE_BYTES",
    "SignalDetectionMessageTooLarge",
]
