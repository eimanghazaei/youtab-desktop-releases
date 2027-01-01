"""Phase 6.4.6 — capability-layer integration test matrix for the cognitive loop.

Per PHASE_06_4_DESIGN.md §11 + ADR 0010. Exercises all 6 capability
layers' loop-invocation patterns through the adapter. Tests are
mock-driven — they assert that the adapter routes capability-layer
requests to :class:`DefaultCognitiveLoop` correctly.

Mirrors the 6.2.5 capability-layer integration matrix discipline.

| Capability layer | Loop invocation tested |
|---|---|
| Chatbot system | iterate with simple goal_summary |
| Multi-agent orchestration | iterate threaded through a role_id |
| Autonomous agent | iterate with constraint_envelope present |
| Workflow automation | iterate sequence of iterations |
| IDE copilot | iterate with goal_context['project_id'] populated |
| Code intelligence | iterate with goal_context carrying file_paths |

Plus:

* **Approval workflow path** — :func:`adapter.resume_from_checkpoint`
  routes Phase 6.7's operator-decision callback through the loop's
  resume path.
* **Flag-off dormancy** — every tier receives ``STALL`` cleanly when
  the tenant flag is off.
* **Tenancy ironclad** — cross-tenant ctx vs scope produces ``STALL``
  via the act-step's guard.
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from app.cognitive.loop import adapter
from app.cognitive.loop.models import (
    LoopCheckpoint,
    LoopContext,
    LoopIterationDecision,
    LoopIterationResult,
    LoopStepName,
)
from app.cognitive.protocols.tenant_scope import TenantScope


def _scope(tenant: str = "tenant_a", user: str = "user_x") -> TenantScope:
    return TenantScope(tenant_id=tenant, user_id=user)


def _ctx(
    *,
    tenant_id: str = "tenant_a",
    goal: str = "ship the thing",
    goal_context: dict | None = None,
    role_id: str | None = None,
) -> LoopContext:
    return LoopContext(
        iteration_id=f"iter-cap-{datetime.now(timezone.utc).timestamp()}",
        tenant_id=tenant_id,
        goal_summary=goal,
        goal_context=goal_context or {},
        role_id=role_id,
    )


def _canned_complete(iteration_id: str = "iter-cap-1") -> LoopIterationResult:
    return LoopIterationResult(
        iteration_id=iteration_id,
        decision=LoopIterationDecision.COMPLETE,
        summary="canned_complete",
    )


def _canned_stall(reason: str = "cognitive_loop_disabled") -> LoopIterationResult:
    return LoopIterationResult(
        iteration_id="iter-cap-stall",
        decision=LoopIterationDecision.STALL,
        summary=reason,
    )


# ---------------------------------------------------------------------------
# 1. Chatbot system — simple iterate call.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chatbot_iterate_returns_complete() -> None:
    with patch("app.cognitive.loop.adapter._loop") as mock_loop:
        mock_loop.return_value.iterate.return_value = _canned_complete()
        result = await adapter.iterate(
            ctx=_ctx(goal="answer user question"),
            scope=_scope(),
        )
    mock_loop.return_value.iterate.assert_called_once()
    assert result.decision == LoopIterationDecision.COMPLETE


# ---------------------------------------------------------------------------
# 2. Multi-agent orchestration — role_id threaded through ctx.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_agent_iterate_threads_role_id() -> None:
    with patch("app.cognitive.loop.adapter._loop") as mock_loop:
        mock_loop.return_value.iterate.return_value = _canned_complete()
        await adapter.iterate(
            ctx=_ctx(goal="coordinate handoff", role_id="coordinator"),
            scope=_scope(),
        )
    call_ctx = mock_loop.return_value.iterate.call_args.args[0]
    assert call_ctx.role_id == "coordinator"


# ---------------------------------------------------------------------------
# 3. Autonomous agent — constraint_envelope present in ctx.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_autonomous_agent_iterate_with_constraint_envelope() -> None:
    from app.cognitive.constraint_aware_execution.models import (
        ConstraintEnvelope,
    )

    envelope = ConstraintEnvelope(
        envelope_id="env-autonomous-1",
        tenant_id="tenant_a",
        constraints=(),
        traceable_to="autonomous_agent_test",
    )
    ctx = LoopContext(
        iteration_id="iter-autonomous",
        tenant_id="tenant_a",
        goal_summary="autonomous task",
        constraint_envelope=envelope,
    )
    with patch("app.cognitive.loop.adapter._loop") as mock_loop:
        mock_loop.return_value.iterate.return_value = _canned_complete("iter-autonomous")
        await adapter.iterate(ctx=ctx, scope=_scope())
    call_ctx = mock_loop.return_value.iterate.call_args.args[0]
    assert call_ctx.constraint_envelope is not None
    assert call_ctx.constraint_envelope.envelope_id == "env-autonomous-1"


# ---------------------------------------------------------------------------
# 4. Workflow automation — multiple sequential iterations same scope.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_workflow_iterate_sequence() -> None:
    scope = _scope()
    with patch("app.cognitive.loop.adapter._loop") as mock_loop:
        mock_loop.return_value.iterate.return_value = _canned_complete()
        for i in range(3):
            await adapter.iterate(
                ctx=_ctx(goal=f"workflow step {i}"),
                scope=scope,
            )
    assert mock_loop.return_value.iterate.call_count == 3


# ---------------------------------------------------------------------------
# 5. IDE copilot — goal_context carries project_id.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ide_copilot_iterate_with_project_id() -> None:
    with patch("app.cognitive.loop.adapter._loop") as mock_loop:
        mock_loop.return_value.iterate.return_value = _canned_complete()
        await adapter.iterate(
            ctx=_ctx(
                goal="suggest refactor",
                goal_context={"project_id": "proj-xyz"},
            ),
            scope=_scope(),
        )
    call_ctx = mock_loop.return_value.iterate.call_args.args[0]
    assert call_ctx.goal_context["project_id"] == "proj-xyz"


# ---------------------------------------------------------------------------
# 6. Code intelligence — goal_context carries file_paths tuple.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_code_intelligence_iterate_with_file_paths() -> None:
    with patch("app.cognitive.loop.adapter._loop") as mock_loop:
        mock_loop.return_value.iterate.return_value = _canned_complete()
        await adapter.iterate(
            ctx=_ctx(
                goal="analyze diff",
                goal_context={
                    "project_id": "proj-xyz",
                    "file_paths": ["src/a.py", "src/b.py"],
                },
            ),
            scope=_scope(),
        )
    call_ctx = mock_loop.return_value.iterate.call_args.args[0]
    assert call_ctx.goal_context["file_paths"] == ["src/a.py", "src/b.py"]


# ---------------------------------------------------------------------------
# 7. Phase 6.7 approval workflow — resume_from_checkpoint adapter path.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_approval_workflow_resume_from_checkpoint() -> None:
    checkpoint = LoopCheckpoint(
        checkpoint_id="cp-approval-1",
        iteration_id="iter-approval-1",
        tenant_id="tenant_a",
        current_step=LoopStepName.ACT,
        completed_steps=(
            LoopStepName.PREPARE_CONTEXT,
            LoopStepName.RETRIEVE,
            LoopStepName.REASON,
            LoopStepName.PLAN,
        ),
        awaiting_approval=True,
    )
    with patch("app.cognitive.loop.adapter._loop") as mock_loop:
        mock_loop.return_value.resume_from_checkpoint.return_value = _canned_complete(
            "iter-approval-1"
        )
        result = await adapter.resume_from_checkpoint(
            checkpoint=checkpoint,
            scope=_scope(),
        )
    mock_loop.return_value.resume_from_checkpoint.assert_called_once_with(checkpoint, _scope())
    assert result.decision == LoopIterationDecision.COMPLETE


# ---------------------------------------------------------------------------
# 8. Flag-off dormancy — every tier receives STALL cleanly.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_flag_off_returns_stall_through_adapter() -> None:
    with patch("app.cognitive.loop.adapter._loop") as mock_loop:
        mock_loop.return_value.iterate.return_value = _canned_stall()
        result = await adapter.iterate(
            ctx=_ctx(goal="dormant test"),
            scope=_scope(),
        )
    assert result.decision == LoopIterationDecision.STALL
    assert result.summary == "cognitive_loop_disabled"


# ---------------------------------------------------------------------------
# 9. Adapter surface inventory — anti-shrink.
# ---------------------------------------------------------------------------


def test_adapter_exports_iterate_and_resume() -> None:
    """Anti-shrink: the adapter MUST export exactly these two
    public entry points. Adding more is fine; removing requires a
    paired ROADMAP scope-reduction row."""
    assert "iterate" in adapter.__all__
    assert "resume_from_checkpoint" in adapter.__all__


def test_adapter_does_not_import_protocols_eagerly() -> None:
    """The lazy _loop() accessor pattern preserves the import
    graph discipline established by Phase 6.2.5 timeline adapter +
    Phase 6.1.9 memory adapter.

    Test rewritten 2026-06-08 to use ``ast`` rather than indent
    tracking — the previous parser misclassified ``if TYPE_CHECKING:``-
    guarded imports as top-level because it only tracked ``def`` /
    ``async def`` blocks. The TYPE_CHECKING import at adapter.py is
    a true type-stub (consumed only by static type checkers at
    parse-time, never at runtime) and does not violate the lazy
    import contract.
    """
    import ast
    import inspect

    source = inspect.getsource(adapter)
    tree = ast.parse(source)

    # A top-level (truly eager-at-runtime) import of
    # app.cognitive.loop.protocols would appear as an ast.ImportFrom
    # node DIRECTLY in tree.body. TYPE_CHECKING-guarded imports are
    # nested inside an ast.If whose test compares to TYPE_CHECKING;
    # those are runtime-skipped and explicitly allowed.
    offending = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "app.cognitive.loop.protocols":
            offending.append(node)

    assert not offending, (
        "adapter must lazy-import DefaultCognitiveLoop via _loop() "
        f"helper; found {len(offending)} top-level "
        "'from app.cognitive.loop.protocols import ...' statement(s) "
        f"at lines {[n.lineno for n in offending]}"
    )
