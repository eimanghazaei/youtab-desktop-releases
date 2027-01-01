"""Phase 6.5.3 — 15 v1 canonical tool catalog.

Lazy auto-seeded on first :meth:`ToolRegistry.list_tools` per
tenant when the catalog has zero rows + ``cognitive_roles_enabled``
is on. v1 defaults — tenants extend via Phase 7.M admin surface.

**15 tools across 6 of 7 categories** (model_call category empty
in v1; Phase 6.8 cost-aware router populates with model invocation
tools):

| Category    | Tools                                              | Risk    |
|-------------|----------------------------------------------------|---------|
| memory_op   | memory.recall, .remember, .pin, .forget            | low     |
| timeline_op | timeline.append, .query_events, .declare_deadline  | low/med |
| db_op       | concept.declare_goal, concept.detect_intent        | low     |
| file_op     | code_edit_proposer (HIGH), code_inspector, code_review | high/low |
| shell       | test_runner, build_runner                          | medium  |
| network     | web_search                                         | low     |

**Sandbox defaults:** every catalog row has ``sandbox_default=True``
per ADR 0003 hard merge-block invariant — EXCEPT pure read-only
catalog rows (``memory.recall``, ``timeline.query_events``,
``concept.detect_intent``, ``code_inspector``, ``code_review``)
which are non-mutating and don't require sandboxing.

**Behavioural-pattern discipline:** tool descriptions use
behavioural action verbs. No anthropomorphic framing.
"""
from __future__ import annotations

from app.cognitive.agents.models import (
    ToolCategory,
    ToolRegistration,
    ToolRiskClass,
)


def _tool(
    *,
    tenant_id: str,
    tool_name: str,
    category: ToolCategory,
    sandbox_default: bool = True,
    risk_class: ToolRiskClass = ToolRiskClass.MEDIUM,
    description: str,
) -> ToolRegistration:
    return ToolRegistration(
        tool_id=f"tool_{tool_name.replace('.', '_')}_default",
        tenant_id=tenant_id,
        tool_name=tool_name,
        category=category,
        sandbox_default=sandbox_default,
        risk_class=risk_class,
        description=description,
    )


def build_canonical_seed_tools(tenant_id: str) -> tuple[ToolRegistration, ...]:
    """Return the 15 v1 canonical tool catalog rows for the tenant."""
    return (
        # memory_op (4)
        _tool(
            tenant_id=tenant_id,
            tool_name="memory.recall",
            category=ToolCategory.MEMORY_OP,
            sandbox_default=False,
            risk_class=ToolRiskClass.LOW,
            description="Read-only memory recall via MemoryBus.recall.",
        ),
        _tool(
            tenant_id=tenant_id,
            tool_name="memory.remember",
            category=ToolCategory.MEMORY_OP,
            risk_class=ToolRiskClass.LOW,
            description="Persist a memory row via MemoryBus.remember.",
        ),
        _tool(
            tenant_id=tenant_id,
            tool_name="memory.pin",
            category=ToolCategory.MEMORY_OP,
            risk_class=ToolRiskClass.LOW,
            description="Pin a memory row to prevent decay.",
        ),
        _tool(
            tenant_id=tenant_id,
            tool_name="memory.forget",
            category=ToolCategory.MEMORY_OP,
            risk_class=ToolRiskClass.MEDIUM,
            description="GDPR-aligned memory forget request.",
        ),
        # timeline_op (3)
        _tool(
            tenant_id=tenant_id,
            tool_name="timeline.append",
            category=ToolCategory.TIMELINE_OP,
            risk_class=ToolRiskClass.LOW,
            description="Append one timeline event row.",
        ),
        _tool(
            tenant_id=tenant_id,
            tool_name="timeline.query_events",
            category=ToolCategory.TIMELINE_OP,
            sandbox_default=False,
            risk_class=ToolRiskClass.LOW,
            description="Read-only timeline event query.",
        ),
        _tool(
            tenant_id=tenant_id,
            tool_name="timeline.declare_deadline",
            category=ToolCategory.TIMELINE_OP,
            risk_class=ToolRiskClass.MEDIUM,
            description="Declare a deadline row in the timeline.",
        ),
        # db_op (2)
        _tool(
            tenant_id=tenant_id,
            tool_name="concept.declare_goal",
            category=ToolCategory.DB_OP,
            risk_class=ToolRiskClass.LOW,
            description="Persist a goal stack row.",
        ),
        _tool(
            tenant_id=tenant_id,
            tool_name="concept.detect_intent",
            category=ToolCategory.DB_OP,
            sandbox_default=False,
            risk_class=ToolRiskClass.LOW,
            description="Heuristic intent-shape detection from message text.",
        ),
        # file_op (3)
        _tool(
            tenant_id=tenant_id,
            tool_name="code_edit_proposer",
            category=ToolCategory.FILE_OP,
            sandbox_default=True,
            risk_class=ToolRiskClass.HIGH,
            description="Draft code-edit diffs in a sandbox; never auto-applies.",
        ),
        _tool(
            tenant_id=tenant_id,
            tool_name="code_inspector",
            category=ToolCategory.FILE_OP,
            sandbox_default=False,
            risk_class=ToolRiskClass.LOW,
            description="Read-only code inspection / static analysis surface.",
        ),
        _tool(
            tenant_id=tenant_id,
            tool_name="code_review",
            category=ToolCategory.FILE_OP,
            sandbox_default=False,
            risk_class=ToolRiskClass.LOW,
            description="Read-only review surface; surfaces concerns without mutating.",
        ),
        # shell (2)
        _tool(
            tenant_id=tenant_id,
            tool_name="test_runner",
            category=ToolCategory.SHELL,
            sandbox_default=True,
            risk_class=ToolRiskClass.MEDIUM,
            description="Run test suite in a sandboxed shell environment.",
        ),
        _tool(
            tenant_id=tenant_id,
            tool_name="build_runner",
            category=ToolCategory.SHELL,
            sandbox_default=True,
            risk_class=ToolRiskClass.MEDIUM,
            description="Run build in a sandboxed shell environment.",
        ),
        # network (1)
        _tool(
            tenant_id=tenant_id,
            tool_name="web_search",
            category=ToolCategory.NETWORK,
            sandbox_default=True,
            risk_class=ToolRiskClass.LOW,
            description="Public web search (network egress; researcher role).",
        ),
    )


CANONICAL_TOOL_COUNT: int = 15
"""Sanity constant — must match ``len(build_canonical_seed_tools(t))``."""


__all__ = [
    "CANONICAL_TOOL_COUNT",
    "build_canonical_seed_tools",
]
