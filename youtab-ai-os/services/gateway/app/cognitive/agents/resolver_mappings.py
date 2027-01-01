"""Phase 6.5.2 — in-code resolver mappings.

v1 hard-coded dictionaries per design doc section 8. Phase 6.6
permission engine may convert to DB-backed policy.

**Action → role**: which role kind is the preferred owner for an
``action_class``.

**Workflow → chain**: which sequence of role kinds composes a
named workflow.

**MAX_WORKFLOW_CHAIN_DEPTH bound** — the helper
:func:`resolve_chain_or_none` enforces this at lookup time;
:class:`WorkflowChainDepthExceeded` raises if a workflow's chain
exceeds the limit.
"""
from __future__ import annotations

from app.cognitive.agents.limits import (
    MAX_WORKFLOW_CHAIN_DEPTH,
    WorkflowChainDepthExceeded,
)
from app.cognitive.agents.models import AgentRoleKind


ACTION_TO_ROLE: dict[str, AgentRoleKind] = {
    "code_edit": AgentRoleKind.PROPOSER,
    "code_review": AgentRoleKind.REVIEWER,
    "test_run": AgentRoleKind.TESTER,
    "debug_session": AgentRoleKind.DEBUGGER,
    "refactor": AgentRoleKind.REFACTORER,
    "research_query": AgentRoleKind.RESEARCHER,
    "memory_curate": AgentRoleKind.CURATOR,
    "plan_workflow": AgentRoleKind.PLANNER,
    "approval_decision": AgentRoleKind.APPROVER,
    "safety_check": AgentRoleKind.SAFETY_REVIEWER,
    "build_context": AgentRoleKind.UNDERSTANDER,
}


WORKFLOW_CHAINS: dict[str, tuple[AgentRoleKind, ...]] = {
    "code_change_workflow": (
        AgentRoleKind.UNDERSTANDER,
        AgentRoleKind.PROPOSER,
        AgentRoleKind.REVIEWER,
        AgentRoleKind.TESTER,
    ),
    "refactor_workflow": (
        AgentRoleKind.UNDERSTANDER,
        AgentRoleKind.REFACTORER,
        AgentRoleKind.REVIEWER,
        AgentRoleKind.TESTER,
    ),
    "debug_workflow": (
        AgentRoleKind.UNDERSTANDER,
        AgentRoleKind.DEBUGGER,
        AgentRoleKind.REVIEWER,
    ),
    "research_workflow": (
        AgentRoleKind.RESEARCHER,
        AgentRoleKind.CURATOR,
    ),
    "approval_workflow": (
        AgentRoleKind.SAFETY_REVIEWER,
        AgentRoleKind.APPROVER,
    ),
}


def resolve_role_or_none(action_class: str) -> AgentRoleKind | None:
    """Returns the canonical role for the action_class, or None."""
    return ACTION_TO_ROLE.get(action_class)


def resolve_chain_or_none(workflow_kind: str) -> tuple[AgentRoleKind, ...]:
    """Returns the role chain for the workflow_kind, empty tuple if
    not found. Raises :class:`WorkflowChainDepthExceeded` if the
    configured chain is longer than :data:`MAX_WORKFLOW_CHAIN_DEPTH`
    (defensive check; v1 chains are all <= 4)."""
    chain = WORKFLOW_CHAINS.get(workflow_kind, ())
    if len(chain) > MAX_WORKFLOW_CHAIN_DEPTH:
        raise WorkflowChainDepthExceeded(
            f"workflow {workflow_kind!r} chain length {len(chain)} "
            f"exceeds MAX_WORKFLOW_CHAIN_DEPTH={MAX_WORKFLOW_CHAIN_DEPTH}"
        )
    return chain


__all__ = [
    "ACTION_TO_ROLE",
    "WORKFLOW_CHAINS",
    "resolve_chain_or_none",
    "resolve_role_or_none",
]
