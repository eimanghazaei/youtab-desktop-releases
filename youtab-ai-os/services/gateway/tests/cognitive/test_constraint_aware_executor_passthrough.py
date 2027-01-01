"""Fail-closed defaults for the dormant WP11 execution boundary.

The default checker and executor deliberately refuse until a real policy
authority and effect adapter are injected; neither may fabricate clearance or
success for compatibility.
"""

from __future__ import annotations

from app.cognitive.constraint_aware_execution.models import (
    ConstraintEnvelope,
    ExecutableAction,
    PlanOrActionRef,
)
from app.cognitive.constraint_aware_execution.protocols import (
    DefaultConstraintAwareExecutor,
    DefaultConstraintChecker,
)
from app.cognitive.protocols.tenant_scope import TenantScope
from app.cognitive.protocols.errors import NotImplementedYet
import pytest


def _scope() -> TenantScope:
    return TenantScope(tenant_id="t-cae", user_id="u1")


def _envelope() -> ConstraintEnvelope:
    return ConstraintEnvelope(
        envelope_id="env-cae-test",
        tenant_id="t-cae",
        constraints=(),
        traceable_to="iteration:test",
    )


def _action() -> ExecutableAction:
    return ExecutableAction(
        action_id="action-cae-test",
        tenant_id="t-cae",
        action_kind="cognitive_loop_act",
        payload={},
    )


def _plan_ref() -> PlanOrActionRef:
    return PlanOrActionRef(
        kind="action",
        ref_id="action-cae-test",
        tenant_id="t-cae",
    )


# ---------------------------------------------------------------------------
# DefaultConstraintChecker — explicit refusal.
# ---------------------------------------------------------------------------


def test_default_checker_refuses_to_fabricate_policy_clearance() -> None:
    checker = DefaultConstraintChecker()
    with pytest.raises(NotImplementedYet) as exc:
        checker.check(_plan_ref(), _envelope(), _scope())
    assert exc.value.phase == "WP-11"


# ---------------------------------------------------------------------------
# DefaultConstraintAwareExecutor — explicit refusal.
# ---------------------------------------------------------------------------


def test_default_executor_refuses_to_fabricate_success() -> None:
    executor = DefaultConstraintAwareExecutor()
    with pytest.raises(NotImplementedYet) as exc:
        executor.execute_with_envelope(_action(), _envelope(), _scope())
    assert exc.value.phase == "WP-11"
