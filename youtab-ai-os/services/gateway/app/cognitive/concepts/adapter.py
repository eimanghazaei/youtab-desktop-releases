"""Phase 6.3.6 — capability-layer adapter for Human Concept Understanding.

Wraps the Phase 6.3.2 / 6.3.3 / 6.3.4 production Default* classes
behind plain async functions that take a
:class:`app.cognitive.protocols.tenant_scope.TenantScope` envelope.

**Purpose:** the 6 capability tiers (chatbot / multi-agent /
autonomous-agent / workflow / IDE copilot / code intelligence) +
Phase 6.7 approval workflow consume this adapter rather than
constructing Default* classes directly. Mirrors:

* :mod:`app.cognitive.timeline.adapter` (Phase 6.2.5)
* :mod:`app.cognitive.memory.adapter` (Phase 6.1.9)
* :mod:`app.cognitive.loop.adapter` (Phase 6.4.6)

**Lazy class accessor pattern** — every adapter function resolves
its Default* class via a private ``_<protocol>()`` helper, which
imports lazily. Tests inject mocks via ``patch.object`` /
``patch("app.cognitive.concepts.adapter._<helper>")``.

**Dormant-by-flag rollout preserved:** every adapter function
delegates to the Default* class instance, which performs the
``cognitive_concepts_enabled`` flag check internally. Flag-off
behaviour (``[]`` / ``None``) flows through cleanly.

**Tenancy ironclad:** every adapter function takes
:class:`TenantScope` with no free-form ``tenant_id`` parameter.
The Default* classes enforce tenant binding via session-bound
helpers.

**No new functionality.** Pure wire-through. After Phase 6.3.6
lands, capability-layer + Phase 6.7 consumers import from
``app.cognitive.concepts.adapter`` rather than the protocol
Default* classes directly.

**Behavioural-pattern discipline preserved:** every function
operates on observable behavioural shapes / trust scores / goal
state. No emotional inference. Anti-emotion AST guard
(6.3.3) covers this module via the package-level scan.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from app.cognitive.concepts.models import (
    DecisionPattern,
    Goal,
    IntentSignal,
    StressSignal,
    TrustScore,
)
from app.cognitive.protocols.tenant_scope import TenantScope

if TYPE_CHECKING:
    from app.cognitive.concepts.protocols import (
        DecisionPatternMiner,
        GoalStackReader,
        GoalStackWriter,
        IntentSignalDetector,
        StressSignalDetector,
        TrustScoreReader,
    )


# ---------------------------------------------------------------------------
# Lazy class accessors — keep import-time graph small for tests.
# ---------------------------------------------------------------------------


def _goal_reader() -> "GoalStackReader":
    from app.cognitive.concepts.protocols import DefaultGoalStackReader

    return DefaultGoalStackReader()


def _goal_writer() -> "GoalStackWriter":
    from app.cognitive.concepts.protocols import DefaultGoalStackWriter

    return DefaultGoalStackWriter()


def _intent_detector() -> "IntentSignalDetector":
    from app.cognitive.concepts.protocols import DefaultIntentSignalDetector

    return DefaultIntentSignalDetector()


def _stress_detector() -> "StressSignalDetector":
    from app.cognitive.concepts.protocols import DefaultStressSignalDetector

    return DefaultStressSignalDetector()


def _trust_reader() -> "TrustScoreReader":
    from app.cognitive.concepts.protocols import DefaultTrustScoreReader

    return DefaultTrustScoreReader()


def _pattern_miner() -> "DecisionPatternMiner":
    from app.cognitive.concepts.protocols import DefaultDecisionPatternMiner

    return DefaultDecisionPatternMiner()


# ===========================================================================
# 1. GoalStackReader (Phase 6.3.2).
# ===========================================================================


async def current_goals(
    *,
    scope: TenantScope,
    user_id: str | None = None,
) -> list[Goal]:
    """Return active + blocked goals (optionally filtered by user_id).

    Flag-off returns ``[]``."""
    return _goal_reader().current_goals(scope, user_id=user_id)


async def get_goal(
    *,
    goal_id: str,
    scope: TenantScope,
) -> Goal | None:
    """Return one goal by id; tenant-scoped. Flag-off returns ``None``."""
    return _goal_reader().get_goal(goal_id, scope)


async def goal_lineage(
    *,
    goal_id: str,
    scope: TenantScope,
) -> list[Goal]:
    """Walk parent_goal_id chain upward. Bounded by
    :data:`MAX_GOAL_LINEAGE_DEPTH`. Flag-off returns ``[]``."""
    return _goal_reader().goal_lineage(goal_id, scope)


# ===========================================================================
# 2. GoalStackWriter (Phase 6.3.2).
# ===========================================================================


async def declare_goal(
    *,
    goal: Goal,
    scope: TenantScope,
) -> None:
    """Persist one Goal + emit cognitive_concept_goal_declared audit."""
    _goal_writer().declare_goal(goal, scope)


async def update_goal_status(
    *,
    goal_id: str,
    status: str,
    scope: TenantScope,
) -> None:
    """Update goal.status + emit cognitive_concept_goal_status_changed."""
    _goal_writer().update_status(goal_id, status, scope)


async def link_goal_to_deadline(
    *,
    goal_id: str,
    deadline_id: str,
    scope: TenantScope,
) -> None:
    """Set goal.deadline_id (loose FK to timeline_deadline)."""
    _goal_writer().link_to_deadline(goal_id, deadline_id, scope)


# ===========================================================================
# 3. IntentSignalDetector (Phase 6.3.3).
# ===========================================================================


async def detect_intent(
    *,
    message: str,
    scope: TenantScope,
) -> IntentSignal | None:
    """Heuristic intent-shape detection. Behavioural pattern only —
    NOT emotional inference. Flag-off returns ``None``."""
    return _intent_detector().detect(message, scope)


# ===========================================================================
# 4. StressSignalDetector (Phase 6.3.3).
# ===========================================================================


async def detect_stress(
    *,
    message: str,
    scope: TenantScope,
) -> StressSignal | None:
    """Heuristic urgency-pattern detection. Behavioural pattern only —
    NOT emotional inference. Flag-off returns ``None``."""
    return _stress_detector().detect(message, scope)


# ===========================================================================
# 5. TrustScoreReader (Phase 6.3.4).
# ===========================================================================


async def get_trust_score(
    *,
    user_id: str,
    action_class: str,
    scope: TenantScope,
) -> TrustScore | None:
    """Read trust score for (user, action_class). Flag-off returns ``None``."""
    return _trust_reader().get(user_id, action_class, scope)


async def all_trust_scores_for_user(
    *,
    user_id: str,
    scope: TenantScope,
) -> list[TrustScore]:
    """Read every action_class trust score for the user.
    Flag-off returns ``[]``."""
    return _trust_reader().all_for_user(user_id, scope)


# ===========================================================================
# 6. DecisionPatternMiner (Phase 6.3.4).
# ===========================================================================


async def patterns_for(
    *,
    user_id: str,
    scope: TenantScope,
    role_id: str | None = None,
) -> list[DecisionPattern]:
    """Read stored decision patterns for the user. Flag-off returns ``[]``.

    Phase 6.5.5 — optional ``role_id`` filter seam. v1 no-op (returns
    all patterns); Phase 6.6 permission engine fills actual filtering.
    """
    return _pattern_miner().patterns_for(user_id, scope, role_id=role_id)


async def refresh_patterns(
    *,
    user_id: str,
    scope: TenantScope,
    since_days: int = 30,
) -> list[DecisionPattern]:
    """On-demand pattern mining over recent audit + reflection rows.

    Bounded by :data:`MAX_DECISION_PATTERN_MINING_HORIZON_DAYS`.
    Flag-off returns ``[]``."""
    return _pattern_miner().refresh(user_id, scope, since_days=since_days)


__all__ = [
    "all_trust_scores_for_user",
    "current_goals",
    "declare_goal",
    "detect_intent",
    "detect_stress",
    "get_goal",
    "get_trust_score",
    "goal_lineage",
    "link_goal_to_deadline",
    "patterns_for",
    "refresh_patterns",
    "update_goal_status",
]
