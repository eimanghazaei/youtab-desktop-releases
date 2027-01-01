"""Phase 6.4.3 — ReasonStepImpl tests (mocked ModelSelector)."""

from __future__ import annotations

from unittest.mock import MagicMock

from app.cognitive.loop.models import (
    LoopContext,
    LoopStepName,
    LoopStepStatus,
)
from app.cognitive.loop.steps.reason import ReasonStepImpl
from app.cognitive.model_router.errors import (
    CloudRouteBlocked,
    IncompleteRoutingContext,
)
from app.cognitive.model_router.models import (
    ModelFamily,
    ModelIdentity,
    RoutingDecision,
    SovereigntyClass,
)
from app.cognitive.protocols.tenant_scope import TenantScope


def _make_ctx(goal: str = "ship the feature") -> LoopContext:
    return LoopContext(
        iteration_id="iter-reason-001",
        tenant_id="t-reason",
        goal_summary=goal,
    )


def _canned_decision(
    tenant_id: str = "t-reason",
    provider: str = "ollama-local",
    family: ModelFamily = ModelFamily.LLAMA,
) -> RoutingDecision:
    return RoutingDecision(
        tenant_id=tenant_id,
        provider=provider,
        model_identity=ModelIdentity(
            provider=provider,
            family=family,
            variant="3.1-8b",
        ),
        runtime=None,
        sovereignty_class=SovereigntyClass.LOCAL,
        estimated_cost_minor_units=0,
        decision_reason="canned for unit test",
    )


# ---------------------------------------------------------------------------
# Happy path.
# ---------------------------------------------------------------------------


def test_execute_returns_succeeded_when_selector_returns_decision() -> None:
    selector = MagicMock()
    selector.select.return_value = _canned_decision()
    step = ReasonStepImpl(model_selector=selector)
    scope = TenantScope(tenant_id="t-reason", user_id="u1")
    result = step.execute(_make_ctx(), scope)
    assert result.status == LoopStepStatus.SUCCEEDED
    assert result.step == LoopStepName.REASON


def test_execute_captures_routing_decision_in_metadata() -> None:
    selector = MagicMock()
    selector.select.return_value = _canned_decision(
        provider="ollama-local",
        family=ModelFamily.LLAMA,
    )
    step = ReasonStepImpl(model_selector=selector)
    scope = TenantScope(tenant_id="t-reason", user_id="u1")
    result = step.execute(_make_ctx(), scope)
    assert result.metadata["provider"] == "ollama-local"
    assert result.metadata["model_family"] == "llama"
    assert result.metadata["sovereignty_class"] == "local"
    assert result.metadata["decision_reason"] == "canned for unit test"
    # Phase 6.8 placeholder is present.
    assert result.metadata["intermediate_thought"] == "phase_6_8_will_populate_this"


def test_execute_passes_correct_routing_context_to_selector() -> None:
    selector = MagicMock()
    selector.select.return_value = _canned_decision()
    step = ReasonStepImpl(model_selector=selector)
    scope = TenantScope(tenant_id="t-reason", user_id="u1")
    ctx = _make_ctx(goal="ship the feature")
    step.execute(ctx, scope)
    # selector.select was called with one positional RoutingContext arg.
    call_args = selector.select.call_args
    routing_ctx = call_args.args[0] if call_args.args else call_args.kwargs.get("ctx")
    assert routing_ctx.tenant_id == "t-reason"
    assert routing_ctx.task_class.value == "chat"
    assert routing_ctx.sovereignty_preference.value == "local_preferred"
    assert routing_ctx.budget_envelope.token_max == 4000
    assert routing_ctx.request["goal_summary"] == "ship the feature"
    assert routing_ctx.request["iteration_id"] == "iter-reason-001"


def test_max_reason_tokens_per_step_threaded_into_budget() -> None:
    """The 4000-token cap from limits.py threads into the BudgetEnvelope."""
    from app.cognitive.loop.limits import MAX_REASON_TOKENS_PER_STEP

    selector = MagicMock()
    selector.select.return_value = _canned_decision()
    step = ReasonStepImpl(model_selector=selector)
    scope = TenantScope(tenant_id="t-reason", user_id="u1")
    step.execute(_make_ctx(), scope)
    routing_ctx = selector.select.call_args.args[0]
    assert routing_ctx.budget_envelope.token_max == MAX_REASON_TOKENS_PER_STEP


# ---------------------------------------------------------------------------
# Failure modes — router errors degrade to FAILED step result.
# ---------------------------------------------------------------------------


def test_incomplete_routing_context_becomes_failed_step() -> None:
    selector = MagicMock()
    selector.select.side_effect = IncompleteRoutingContext(missing_field="task_class")
    step = ReasonStepImpl(model_selector=selector)
    scope = TenantScope(tenant_id="t-reason", user_id="u1")
    result = step.execute(_make_ctx(), scope)
    assert result.status == LoopStepStatus.FAILED
    assert result.output_summary == "router_refused: IncompleteRoutingContext"
    assert result.metadata["exception_class"] == "IncompleteRoutingContext"


def test_cloud_route_blocked_becomes_failed_step() -> None:
    selector = MagicMock()
    selector.select.side_effect = CloudRouteBlocked(
        tenant_id="t-reason",
        provider="openai",
        model_family="gpt-4",
        local_alternative_available=False,
        would_block_capabilities=(),
    )
    step = ReasonStepImpl(model_selector=selector)
    scope = TenantScope(tenant_id="t-reason", user_id="u1")
    result = step.execute(_make_ctx(), scope)
    assert result.status == LoopStepStatus.FAILED
    assert result.metadata["exception_class"] == "CloudRouteBlocked"


# ---------------------------------------------------------------------------
# Reflection-context staging marker (Q4 default).
# ---------------------------------------------------------------------------


def test_empty_reflection_context_threads_pending_marker() -> None:
    selector = MagicMock()
    selector.select.return_value = _canned_decision()
    step = ReasonStepImpl(model_selector=selector)
    scope = TenantScope(tenant_id="t-reason", user_id="u1")
    step.execute(_make_ctx(), scope)
    routing_ctx = selector.select.call_args.args[0]
    assert routing_ctx.request["reflection_context"] == "reflection_context_populator_pending_6_4_5"
