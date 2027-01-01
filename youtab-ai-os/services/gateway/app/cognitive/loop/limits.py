"""Phase 6.4 Commit 6.4.1 — bounded-execution policies for the
Cognitive Loop substrate.

Operator-locked at 2026-05-16 per PHASE_06_4_DESIGN.md §5. These
constants encode the hard runtime guarantees the cognitive-loop
runtime honours.

Discipline pattern mirrors :mod:`app.memory.limits` (Phase 6.1.1) and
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
  :class:`LoopLimitExceeded`.

Doctrine link (`COGNITIVE_DOCTRINE.md` §16.4): the loop trades raw
iteration headroom for traceable, bounded, restartable progress.
Every limit-exceeded path emits an audit row so dashboards can
detect "system is over-bounding" patterns and surface drift.
"""

from __future__ import annotations

from typing import Final

from app.core.limits_policy import resolve_int, resolve_int_required


# ---------------------------------------------------------------------------
# Limits — 5 constants per PHASE_06_4_DESIGN.md §5.
# ---------------------------------------------------------------------------


MAX_LOOP_STEPS_PER_ITERATION: Final[int] = resolve_int_required(
    "LOOP_MAX_STEPS_PER_ITERATION",
    default=20,
    constant="MAX_LOOP_STEPS_PER_ITERATION",
    module="app.cognitive.loop.limits",
)
"""Maximum number of step transitions allowed in a single iteration
of :meth:`CognitiveLoop.iterate`. The 9 canonical steps run once
each in the baseline path (9 transitions); the headroom (20 - 9 =
11) covers retry, planning sub-iteration, and approval-gate
re-entry. Beyond this, the runner raises
:class:`LoopStepsPerIterationExceeded` AND emits
``cognitive_loop_iteration_stalled``."""


MAX_LOOP_ITERATION_WALL_CLOCK_SECONDS: Final[int] = resolve_int_required(
    "LOOP_MAX_WALL_CLOCK_SECONDS",
    default=300,
    constant="MAX_LOOP_ITERATION_WALL_CLOCK_SECONDS",
    module="app.cognitive.loop.limits",
)
"""Maximum wall-clock duration of a single iteration in seconds
(default 5 minutes). The runner samples elapsed time between steps;
on exceed it captures a checkpoint + raises
:class:`LoopWallClockExceeded` AND emits
``cognitive_loop_iteration_stalled``. Phase 6.4.4 wires the
sampling. The default is intentionally generous — the goal is not
to clip valid long-running reasoning, but to bound runaway loops."""


MAX_REASON_TOKENS_PER_STEP: Final[int] = resolve_int_required(
    "LOOP_MAX_REASON_TOKENS_PER_STEP",
    default=4000,
    constant="MAX_REASON_TOKENS_PER_STEP",
    module="app.cognitive.loop.limits",
)
"""Maximum reasoning-step model output tokens per call. Hard cap
threaded to the model_router request envelope. Cloud-router callers
that exceed this fall back to truncation + audit row. Phase 6.4.3
wires the reason-step plumbing."""


MAX_REFLECTION_CONTEXT_HORIZON_DAYS: Final[int] = resolve_int_required(
    "LOOP_MAX_REFLECTION_HORIZON_DAYS",
    default=7,
    constant="MAX_REFLECTION_CONTEXT_HORIZON_DAYS",
    module="app.cognitive.loop.limits",
)
"""Maximum lookback window for reflection-context recall during
prepare_context. Bounds the memory-recall query so the loop's
contextual reasoning stays grounded in recent reflection rows
rather than dredging the entire reflection history. Mirrors the
Phase 6.1.6 recall-mode discipline. Wider requests raise
:class:`LoopReflectionHorizonExceeded`."""


MAX_REFLECTION_CONTEXT_COUNT: Final[int] = resolve_int_required(
    "LOOP_MAX_REFLECTION_CONTEXT_COUNT",
    default=8,
    constant="MAX_REFLECTION_CONTEXT_COUNT",
    module="app.cognitive.loop.limits",
)
"""Maximum number of reflection rows surfaced into the LoopContext
``reflection_context``. Mirrors the recall-mode top-K discipline.
Beyond this, the loader truncates + emits an audit row."""


# ---------------------------------------------------------------------------
# Phase 6.7 Commit 6.7.1 — approval-substrate limits.
# Per PHASE_06_7_DESIGN.md §6. 4 new constants.
# ---------------------------------------------------------------------------


MAX_PENDING_APPROVALS_PER_TENANT: Final[int | None] = resolve_int(
    "LOOP_MAX_PENDING_APPROVALS_PER_TENANT",
    default=1000,
    constant="MAX_PENDING_APPROVALS_PER_TENANT",
    module="app.cognitive.loop.limits",
    allow_unbounded=True,
)
"""Cap on rows returned by ``ApprovalQueueReader.list_pending(scope)``.
A tenant with >1000 pending approvals has a substrate bug (runaway
escalation); the cap prevents the reader from blowing up the
response. Phase 7.K UI paginates beyond via a 'load older' button.
Wired in Commit 6.7.2."""


APPROVAL_TIMEOUT_HOURS_MIN: Final[int] = 1
APPROVAL_TIMEOUT_HOURS_MAX: Final[int] = 720
"""Bounds on ``ConstraintEnvelope.approval_timeout_hours``
(operator-locked Phase 6.7 Q3-C). 1 hour = 1h; 720 hours = 30 days.
Not env-overridable: changing the bounds is a doctrine decision
requiring a paired design-doc update."""


DECISION_RATIONALE_MAX_LEN: Final[int] = 2048
"""Matches the ``approval_decision.decision_rationale`` VARCHAR(2048)
constraint in migration 0028. Three-way lockstep with the migration
+ ``ApprovalOutcome.rationale`` Pydantic ``max_length`` in
approval_models.py."""


# ---------------------------------------------------------------------------
# Exception hierarchy.
# ---------------------------------------------------------------------------


class LoopLimitExceeded(Exception):
    """Base for every loop-bounded-execution limit-exceeded exception."""

    error_code: str = "loop_limit_exceeded"
    http_status: int | None = 413


class LoopStepsPerIterationExceeded(LoopLimitExceeded):
    """Loop attempted more than :data:`MAX_LOOP_STEPS_PER_ITERATION`
    step transitions in a single iteration."""

    error_code: str = "loop_steps_per_iteration_exceeded"


class LoopWallClockExceeded(LoopLimitExceeded):
    """Single iteration exceeded :data:`MAX_LOOP_ITERATION_WALL_CLOCK_SECONDS`."""

    error_code: str = "loop_wall_clock_exceeded"


class LoopReasonTokensExceeded(LoopLimitExceeded):
    """Reason-step model output exceeded :data:`MAX_REASON_TOKENS_PER_STEP`."""

    error_code: str = "loop_reason_tokens_exceeded"


class LoopReflectionHorizonExceeded(LoopLimitExceeded):
    """Reflection-context recall requested a window exceeding
    :data:`MAX_REFLECTION_CONTEXT_HORIZON_DAYS`."""

    error_code: str = "loop_reflection_horizon_exceeded"


class LoopReflectionCountExceeded(LoopLimitExceeded):
    """Reflection-context recall requested more rows than
    :data:`MAX_REFLECTION_CONTEXT_COUNT`."""

    error_code: str = "loop_reflection_count_exceeded"


__all__ = [
    "APPROVAL_TIMEOUT_HOURS_MAX",
    "APPROVAL_TIMEOUT_HOURS_MIN",
    "DECISION_RATIONALE_MAX_LEN",
    "LoopLimitExceeded",
    "LoopReasonTokensExceeded",
    "LoopReflectionCountExceeded",
    "LoopReflectionHorizonExceeded",
    "LoopStepsPerIterationExceeded",
    "LoopWallClockExceeded",
    "MAX_LOOP_ITERATION_WALL_CLOCK_SECONDS",
    "MAX_LOOP_STEPS_PER_ITERATION",
    "MAX_PENDING_APPROVALS_PER_TENANT",
    "MAX_REASON_TOKENS_PER_STEP",
    "MAX_REFLECTION_CONTEXT_COUNT",
    "MAX_REFLECTION_CONTEXT_HORIZON_DAYS",
]
