"""Six Human Concept Understanding protocols.

All skeleton-only at Phase 6.0; Phase 6.3 wires the detectors + miner
+ goal-stack store.
"""
from __future__ import annotations

from typing import Protocol

from app.cognitive.concepts.models import (
    DecisionPattern,
    Goal,
    IntentSignal,
    StressSignal,
    TrustScore,
)
from app.cognitive.protocols.errors import NotImplementedYet
from app.cognitive.protocols.tenant_scope import TenantScope


class GoalStackReader(Protocol):
    def current_goals(
        self, scope: TenantScope, *, user_id: str | None = None
    ) -> list[Goal]: ...
    def get_goal(self, goal_id: str, scope: TenantScope) -> Goal | None: ...
    def goal_lineage(
        self, goal_id: str, scope: TenantScope
    ) -> list[Goal]: ...


class GoalStackWriter(Protocol):
    def declare_goal(self, goal: Goal, scope: TenantScope) -> None: ...
    def update_status(
        self, goal_id: str, status: str, scope: TenantScope
    ) -> None: ...
    def link_to_deadline(
        self, goal_id: str, deadline_id: str, scope: TenantScope
    ) -> None: ...


class IntentSignalDetector(Protocol):
    def detect(
        self, message: str, scope: TenantScope
    ) -> IntentSignal | None: ...


class StressSignalDetector(Protocol):
    def detect(
        self, message: str, scope: TenantScope
    ) -> StressSignal | None: ...


class TrustScoreReader(Protocol):
    def get(
        self, user_id: str, action_class: str, scope: TenantScope
    ) -> TrustScore | None: ...
    def all_for_user(
        self, user_id: str, scope: TenantScope
    ) -> list[TrustScore]: ...


class DecisionPatternMiner(Protocol):
    def patterns_for(
        self,
        user_id: str,
        scope: TenantScope,
        *,
        role_id: str | None = None,
    ) -> list[DecisionPattern]: ...
    def refresh(
        self, user_id: str, scope: TenantScope, *, since_days: int = 30
    ) -> list[DecisionPattern]: ...


# ---------------------------------------------------------------------------
# Skeleton defaults.
# ---------------------------------------------------------------------------


_PHASE = "6.3"


class DefaultGoalStackReader:
    """Phase 6.3.2 ★ — production GoalStackReader.

    Delegates to :mod:`app.cognitive.concepts.reader` session-bound
    helpers. Reads ``cognitive_concepts_enabled`` flag first;
    flag-off returns empty / None.
    """

    def current_goals(self, scope, *, user_id=None):
        from app.cognitive.concepts.reader import current_goals_in_session
        from app.cognitive.feature_flags import is_flag_enabled
        from app.db.database import SessionLocal

        if not is_flag_enabled(scope.tenant_id, "cognitive_concepts_enabled"):
            return []
        with SessionLocal() as db:
            return current_goals_in_session(db, scope=scope, user_id=user_id)

    def get_goal(self, goal_id, scope):
        from app.cognitive.concepts.reader import get_goal_in_session
        from app.cognitive.feature_flags import is_flag_enabled
        from app.db.database import SessionLocal

        if not is_flag_enabled(scope.tenant_id, "cognitive_concepts_enabled"):
            return None
        with SessionLocal() as db:
            return get_goal_in_session(db, scope=scope, goal_id=goal_id)

    def goal_lineage(self, goal_id, scope):
        from app.cognitive.concepts.reader import goal_lineage_in_session
        from app.cognitive.feature_flags import is_flag_enabled
        from app.db.database import SessionLocal

        if not is_flag_enabled(scope.tenant_id, "cognitive_concepts_enabled"):
            return []
        with SessionLocal() as db:
            return goal_lineage_in_session(db, scope=scope, goal_id=goal_id)


class DefaultGoalStackWriter:
    """Phase 6.3.2 ★ — production GoalStackWriter.

    Delegates to :mod:`app.cognitive.concepts.writer` session-bound
    helpers. Reads ``cognitive_concepts_enabled`` flag first;
    flag-off returns ``None`` silently (no DB write, no audit).
    """

    def declare_goal(self, goal, scope):
        from app.cognitive.concepts.writer import insert_goal_in_session
        from app.cognitive.feature_flags import is_flag_enabled
        from app.db.database import SessionLocal

        if not is_flag_enabled(scope.tenant_id, "cognitive_concepts_enabled"):
            return None
        with SessionLocal() as db:
            insert_goal_in_session(db, scope=scope, goal=goal)
            db.commit()
        return None

    def update_status(self, goal_id, status, scope):
        from app.cognitive.concepts.writer import update_goal_status_in_session
        from app.cognitive.feature_flags import is_flag_enabled
        from app.db.database import SessionLocal

        if not is_flag_enabled(scope.tenant_id, "cognitive_concepts_enabled"):
            return None
        with SessionLocal() as db:
            update_goal_status_in_session(
                db, scope=scope, goal_id=goal_id, new_status=status
            )
            db.commit()
        return None

    def link_to_deadline(self, goal_id, deadline_id, scope):
        from app.cognitive.concepts.writer import (
            link_goal_to_deadline_in_session,
        )
        from app.cognitive.feature_flags import is_flag_enabled
        from app.db.database import SessionLocal

        if not is_flag_enabled(scope.tenant_id, "cognitive_concepts_enabled"):
            return None
        with SessionLocal() as db:
            link_goal_to_deadline_in_session(
                db, scope=scope, goal_id=goal_id, deadline_id=deadline_id
            )
            db.commit()
        return None


class DefaultIntentSignalDetector:
    """Phase 6.3.3 — production IntentSignalDetector.

    Delegates to :class:`app.cognitive.concepts.detectors.IntentSignalDetectorImpl`.
    Reads ``cognitive_concepts_enabled`` flag first; flag-off returns
    None silently.
    """

    def detect(self, message, scope):
        from app.cognitive.concepts.detectors import IntentSignalDetectorImpl
        from app.cognitive.feature_flags import is_flag_enabled

        if not is_flag_enabled(scope.tenant_id, "cognitive_concepts_enabled"):
            return None
        return IntentSignalDetectorImpl().detect(message, scope)


class DefaultStressSignalDetector:
    """Phase 6.3.3 — production StressSignalDetector.

    Delegates to :class:`app.cognitive.concepts.detectors.StressSignalDetectorImpl`.
    """

    def detect(self, message, scope):
        from app.cognitive.concepts.detectors import StressSignalDetectorImpl
        from app.cognitive.feature_flags import is_flag_enabled

        if not is_flag_enabled(scope.tenant_id, "cognitive_concepts_enabled"):
            return None
        return StressSignalDetectorImpl().detect(message, scope)


class DefaultTrustScoreReader:
    """Phase 6.3.4 — production TrustScoreReader.

    Delegates to :class:`app.cognitive.concepts.trust.TrustScoreReaderImpl`.
    Reads ``cognitive_concepts_enabled`` flag first; flag-off
    returns None / [].
    """

    def get(self, user_id, action_class, scope):
        from app.cognitive.concepts.trust import TrustScoreReaderImpl
        from app.cognitive.feature_flags import is_flag_enabled

        if not is_flag_enabled(scope.tenant_id, "cognitive_concepts_enabled"):
            return None
        return TrustScoreReaderImpl().get(user_id, action_class, scope)

    def all_for_user(self, user_id, scope):
        from app.cognitive.concepts.trust import TrustScoreReaderImpl
        from app.cognitive.feature_flags import is_flag_enabled

        if not is_flag_enabled(scope.tenant_id, "cognitive_concepts_enabled"):
            return []
        return TrustScoreReaderImpl().all_for_user(user_id, scope)


class DefaultDecisionPatternMiner:
    """Phase 6.3.4 — production DecisionPatternMiner.

    Delegates to :class:`app.cognitive.concepts.patterns.DecisionPatternMinerImpl`.
    """

    def patterns_for(self, user_id, scope, *, role_id=None):
        from app.cognitive.concepts.patterns import DecisionPatternMinerImpl
        from app.cognitive.feature_flags import is_flag_enabled

        if not is_flag_enabled(scope.tenant_id, "cognitive_concepts_enabled"):
            return []
        return DecisionPatternMinerImpl().patterns_for(
            user_id, scope, role_id=role_id
        )

    def refresh(self, user_id, scope, *, since_days=30):
        from app.cognitive.concepts.patterns import DecisionPatternMinerImpl
        from app.cognitive.feature_flags import is_flag_enabled

        if not is_flag_enabled(scope.tenant_id, "cognitive_concepts_enabled"):
            return []
        return DecisionPatternMinerImpl().refresh(
            user_id, scope, since_days=since_days
        )


__all__ = [
    "DecisionPatternMiner",
    "DefaultDecisionPatternMiner",
    "DefaultGoalStackReader",
    "DefaultGoalStackWriter",
    "DefaultIntentSignalDetector",
    "DefaultStressSignalDetector",
    "DefaultTrustScoreReader",
    "GoalStackReader",
    "GoalStackWriter",
    "IntentSignalDetector",
    "StressSignalDetector",
    "TrustScoreReader",
]
