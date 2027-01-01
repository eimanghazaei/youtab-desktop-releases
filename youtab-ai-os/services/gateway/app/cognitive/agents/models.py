"""Agent role-contract shapes — Phase 6.0.8 declarative layer.

This sibling captures **role contracts**, not runtime. The existing
:mod:`app.agents` (the production agent runtime) remains canonical;
this layer declares the shape of differentiated roles that Phase 6.5
expands into the full Cognitive OS multi-agent set (planner /
researcher / proposer / reviewer / tester / debugger / refactorer /
curator / approver / safety-reviewer).

Per :doc:`CODING_INTELLIGENCE_DIRECTION` §3 + §5: the role contract
supports the differentiated coding roles (understander / proposer /
reviewer / tester / debugger) needed to make autonomous coding
intelligence non-trivial.
"""
from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.cognitive.constraint_aware_execution.models import (
    ConstraintEnvelope,
)


# ===========================================================================
# Canonical role taxonomy (Phase 6.5 expands; 6.0.8 declares the surface).
# ===========================================================================


class AgentRoleKind(str, Enum):
    """Canonical role types per :doc:`COGNITION_DIRECTION` §3.9 (human-
    like orchestration) + :doc:`CODING_INTELLIGENCE_DIRECTION` §3
    (differentiated coding roles).

    Open enum — Phase 6.5 may extend, but the foundational set is
    declared day-one so role contracts are typed.
    """

    PLANNER = "planner"
    RESEARCHER = "researcher"
    PROPOSER = "proposer"
    """Code-edit proposer — drafts diffs."""
    REVIEWER = "reviewer"
    """Critiques proposer's output before action."""
    TESTER = "tester"
    """Runs builds + tests against proposed diffs."""
    DEBUGGER = "debugger"
    """Reproduces + diagnoses reported issues."""
    REFACTORER = "refactorer"
    UNDERSTANDER = "understander"
    """Read-only, builds context — coding-intelligence split."""
    CURATOR = "curator"
    """Memory curator — long-term continuity."""
    APPROVER = "approver"
    SAFETY_REVIEWER = "safety_reviewer"
    """Phase 6.7 safety-reviewer agent that gates risky actions
    pre-emptively."""


# ===========================================================================
# Tool ACL.
# ===========================================================================


class ToolACL(BaseModel):
    """Per-role tool access control list.

    Per :doc:`COGNITION_DIRECTION` §3.9 + ADR 0003 §6: every role has
    differentiated tool access. The understander gets read-only code
    tools; the proposer can draft diffs but not apply them; the tester
    can run sandboxed test commands; the approver has no tool access
    of its own (it gates others').
    """

    model_config = ConfigDict(frozen=True)

    allowed_tools: tuple[str, ...] = Field(default=())
    """Explicit allow-list of tool names this role may invoke."""

    denied_tools: tuple[str, ...] = Field(default=())
    """Explicit deny — takes precedence over allowed."""

    sandbox_required: bool = True
    """Per ADR 0003 §6 hard merge-block, any tool that mutates files
    or shells out runs in a sandbox by default."""

    network_egress_allowed: bool = False
    """Default deny — egress requires explicit opt-in per tool."""


# ===========================================================================
# Memory scope policy.
# ===========================================================================


class MemoryScopePolicy(BaseModel):
    """Per-role memory access policy."""

    model_config = ConfigDict(frozen=True)

    recall_kinds: tuple[str, ...] = Field(default=())
    """Memory categories this role may recall. Maps to
    :class:`app.memory.types.MemoryKind` values."""

    recall_limit: int = Field(default=10, ge=0, le=200)
    write_kinds: tuple[str, ...] = Field(default=())
    """Memory categories this role may write. Often a subset of
    ``recall_kinds``."""

    cross_user: bool = False
    """If True, the role may recall memory rows from any user in the
    tenant. Default False (per-user scope only)."""


# ===========================================================================
# Reflection policy (consumed by Phase 6.4 cognitive loop + 6.5 roles).
# ===========================================================================


class ReflectionFrequency(str, Enum):
    NEVER = "never"
    ON_FAILURE_ONLY = "on_failure_only"
    ON_APPROVAL_TRANSITION = "on_approval_transition"
    EVERY_ACTION = "every_action"


class ReflectionPolicy(BaseModel):
    """Per-role reflection policy.

    Per :doc:`COGNITION_DIRECTION` §3.4 + addendum 6.0.1.1: every
    meaningful action produces a structured reflection row. The
    policy decides which actions are "meaningful" for this role.
    """

    model_config = ConfigDict(frozen=True)

    frequency: ReflectionFrequency = ReflectionFrequency.ON_FAILURE_ONLY
    mandatory_fields: tuple[str, ...] = Field(default=())
    """Fields the reflection row MUST populate for this role. Maps to
    :class:`app.cognitive.reflection.ReflectionRow` field names."""

    surface_to_next_context: bool = True
    """If True, the role's reflections feed into the
    context-retrieval step of the next similar action."""


# ===========================================================================
# Agent role contract — the load-bearing shape.
# ===========================================================================


class AgentRoleDefinition(BaseModel):
    """Declarative agent-role contract.

    Phase 6.0.8 ships the shape; Phase 6.5 produces concrete instances
    for the canonical roles (planner / proposer / reviewer / tester /
    etc.); Phase 6.6 wires the permission engine that consults the
    role's tool ACL.
    """

    model_config = ConfigDict(frozen=True)

    role_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    kind: AgentRoleKind
    name: str = Field(..., min_length=1, max_length=128)
    description: str = Field(..., min_length=1, max_length=2048)

    tool_acl: ToolACL = Field(default_factory=ToolACL)
    memory_scope: MemoryScopePolicy = Field(default_factory=MemoryScopePolicy)
    reflection_policy: ReflectionPolicy = Field(
        default_factory=ReflectionPolicy
    )
    budget_envelope: ConstraintEnvelope | None = Field(default=None)
    """Per-role envelope. Phase 6.7 approval workflow consults this
    + the action envelope; the stricter of the two wins."""

    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentRoleRef(BaseModel):
    """Lightweight reference for sibling-to-sibling consumption."""

    model_config = ConfigDict(frozen=True)

    role_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)


# ===========================================================================
# Phase 6.5.3 — Tool registry shapes.
# ===========================================================================


class ToolCategory(str, Enum):
    """7 canonical tool categories per PHASE_06_5_DESIGN.md section 9.

    Matches the migration 0027 CHECK constraint on
    ``agent_tool_registry.category``.
    """

    FILE_OP = "file_op"
    NETWORK = "network"
    SHELL = "shell"
    MODEL_CALL = "model_call"
    DB_OP = "db_op"
    MEMORY_OP = "memory_op"
    TIMELINE_OP = "timeline_op"


class ToolRiskClass(str, Enum):
    """3 risk classes per ADR 0012 decision #4."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ToolRegistration(BaseModel):
    """Canonical tool catalog entry.

    Per ADR 0012 decision #4 — sandbox_default invariant: True
    unless explicitly overridden (and the override path is
    audited per the admin-only write surface lock).
    """

    model_config = ConfigDict(frozen=True)

    tool_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    tool_name: str = Field(..., min_length=1, max_length=64)
    category: ToolCategory
    sandbox_default: bool = True
    risk_class: ToolRiskClass = ToolRiskClass.MEDIUM
    description: str = Field(..., min_length=1, max_length=2048)
    metadata: dict[str, Any] = Field(default_factory=dict)


__all__ = [
    "AgentRoleDefinition",
    "AgentRoleKind",
    "AgentRoleRef",
    "MemoryScopePolicy",
    "ReflectionFrequency",
    "ReflectionPolicy",
    "ToolACL",
    "ToolCategory",
    "ToolRegistration",
    "ToolRiskClass",
]
