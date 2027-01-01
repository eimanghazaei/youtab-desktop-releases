"""ADR-0047 — ``app/agents/tools/**``.

Owns the Tool ACL decision, deny rules, capability binding, the handler
registry, and the per-tool adapters over the *existing* dormant tool
registry. The executor that drives these lives at
:mod:`app.cognitive.agents.executor` and owns the injection boundary,
sandbox, and egress *control flow*.

This is "bind and promote what exists", not a new registry: the
canonical tool taxonomy, risk classes, and ``ToolACL`` shape are
imported from :mod:`app.cognitive.agents.models`, and the contract-backed
ACL gate remains :func:`app.cognitive.agents.adapter.enforce_tool_acl_async`.
"""

from __future__ import annotations

from app.agents.tools.acl import AclDecision, AclVerdict, decide
from app.agents.tools.audit import (
    AuditRecord,
    AuditSink,
    InMemoryAuditSink,
    record_from_outcome,
)
from app.agents.tools.base import RagHit, RagSearchPort, ToolExecContext, ToolHandler
from app.agents.tools.idempotency import (
    IdempotencyStore,
    InMemoryIdempotencyStore,
    idempotency_scope_key,
)
from app.agents.tools.models import (
    EgressPolicy,
    InvocationOrigin,
    RefusalReason,
    RetryClass,
    SandboxProfile,
    ToolCall,
    ToolCapability,
    ToolDescriptor,
    ToolOutcome,
    ToolOutcomeStatus,
    ToolProvenance,
)
from app.agents.tools.registry import (
    IncompatibleToolMajor,
    IncompatibleToolMajorError,
    RegisteredTool,
    ToolHandlerRegistry,
    build_default_registry,
    default_registry,
)

__all__ = [
    "AclDecision",
    "AclVerdict",
    "AuditRecord",
    "AuditSink",
    "EgressPolicy",
    "IdempotencyStore",
    "IncompatibleToolMajorError",
    "IncompatibleToolMajor",
    "InMemoryAuditSink",
    "InMemoryIdempotencyStore",
    "InvocationOrigin",
    "RagHit",
    "RagSearchPort",
    "RefusalReason",
    "RegisteredTool",
    "RetryClass",
    "SandboxProfile",
    "ToolCall",
    "ToolCapability",
    "ToolDescriptor",
    "ToolExecContext",
    "ToolHandler",
    "ToolHandlerRegistry",
    "ToolOutcome",
    "ToolOutcomeStatus",
    "ToolProvenance",
    "build_default_registry",
    "decide",
    "default_registry",
    "idempotency_scope_key",
    "record_from_outcome",
]
