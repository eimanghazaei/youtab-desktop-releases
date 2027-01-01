"""``cognitive/agents/`` — declarative role-contract layer.

**Not a runtime fork.** The production agent runtime continues to live
in :mod:`app.agents` (Phase 2 substrate). This sibling captures
**role contracts** — the declarative shape of differentiated roles
that Phase 6.5 expands.

Per :doc:`COGNITION_DIRECTION` §3.9 (human-like orchestration) +
:doc:`CODING_INTELLIGENCE_DIRECTION` §3 (differentiated coding roles),
the canonical role set includes: planner, researcher, proposer,
reviewer, tester, debugger, refactorer, understander, curator,
approver, safety-reviewer.

Three protocols (skeleton-only at 6.0.8):

* :class:`RoleRegistry` — declare / lookup / list role contracts.
* :class:`RoleResolver` — action class → preferred role.
* :class:`AgentRoleContract` — read-only view consumed by downstream
  layers (loop / approval workflow / cost-aware router).

Phase 6.5 wires the production role registry; Phase 6.6 wires the
permission engine consuming :class:`ToolACL`.

Depends on :mod:`app.cognitive.code` (per the capability-graph
manifest — coding roles reference code-cognition primitives),
:mod:`app.cognitive.constraint_aware_execution`
(:class:`ConstraintEnvelope` for per-role budget envelopes), and
:mod:`app.cognitive.learning` indirectly via :class:`ReflectionPolicy`.
"""

from __future__ import annotations

from app.cognitive.agents.errors import (
    CognitiveAgentsError,
    CrossTenantRoleRejected,
    RoleAlreadyRegistered,
    RoleContractInvalid,
    RoleNotFound,
    ToolNotInACL,
)
from app.cognitive.agents.models import (
    AgentRoleDefinition,
    AgentRoleKind,
    AgentRoleRef,
    MemoryScopePolicy,
    ReflectionFrequency,
    ReflectionPolicy,
    ToolACL,
    ToolCategory,
    ToolRegistration,
    ToolRiskClass,
)
from app.cognitive.agents.protocols import (
    AgentRoleContract,
    DefaultAgentRoleContract,
    DefaultRoleRegistry,
    DefaultRoleResolver,
    DefaultToolRegistry,
    RoleRegistry,
    RoleResolver,
    ToolRegistry,
)
from app.cognitive.agents.verification import (
    ClaimVerificationOutcome,
    ClaimVerificationVerdict,
    evaluate_claim,
    role_requires_verification,
)


__all__ = [
    "AgentRoleContract",
    "AgentRoleDefinition",
    "AgentRoleKind",
    "AgentRoleRef",
    "ClaimVerificationOutcome",
    "ClaimVerificationVerdict",
    "CognitiveAgentsError",
    "CrossTenantRoleRejected",
    "DefaultAgentRoleContract",
    "DefaultRoleRegistry",
    "DefaultRoleResolver",
    "DefaultToolRegistry",
    "MemoryScopePolicy",
    "ReflectionFrequency",
    "ReflectionPolicy",
    "RoleAlreadyRegistered",
    "RoleContractInvalid",
    "RoleNotFound",
    "RoleRegistry",
    "RoleResolver",
    "ToolACL",
    "ToolCategory",
    "ToolNotInACL",
    "ToolRegistration",
    "ToolRegistry",
    "ToolRiskClass",
    "evaluate_claim",
    "role_requires_verification",
]


# ---------------------------------------------------------------------------
# Phase 6.5.6 — capability-layer adapter wire-through.
# ---------------------------------------------------------------------------

from app.cognitive.agents import adapter as _adapter_module  # noqa: E402

adapter = _adapter_module
__all__ += ["adapter"]

# Phase 6.6.1 — contract impl-shell re-export.
from app.cognitive.agents import contract as _contract_module  # noqa: E402

contract = _contract_module
__all__ += ["contract"]
