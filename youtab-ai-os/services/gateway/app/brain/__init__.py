"""Simorgh — Youtab's cognitive brain (ADR-0038).

Simorgh owns cognition: identity, context assembly, memory use, the cognitive
decision, the trace, and the explicit outcome of every turn. Engines are
replaceable inference resources it invokes through
:class:`~app.brain.engine_gateway.EngineGateway`, and never own any of the
above.

Public surface::

    from app.brain import BrainRequest, Principal, get_brain

    turn = get_brain().begin(BrainRequest(...))
    context = await turn.prepare(directives=..., history_message_count=...)
    turn.decide(gateway.decision_for(...))
    result = await turn.complete(answer)

Import order note: this package deliberately re-exports only contracts,
identity and the runtime. ``engine_gateway`` is imported directly by callers
that hold an engine, so nothing that merely needs a contract pulls the
executor registry in behind it.
"""

from app.brain.contracts import (
    BRAIN_NAME,
    BRAIN_SCHEMA_VERSION,
    BrainContext,
    BrainDecision,
    BrainIdentity,
    BrainOutcome,
    BrainRequest,
    BrainResult,
    BrainTrace,
    BrainTraceEvent,
    DegradationReason,
    FailureKind,
    MemoryNamespace,
    Principal,
    RecalledMemory,
)
from app.brain.identity import (
    SIMORGH,
    brain_identity,
    identity_payload,
    memory_namespace_for,
    thinking_label,
)
from app.brain.runtime import BrainTurn, SimorghBrain, get_brain, reset_brain

__all__ = [
    "BRAIN_NAME",
    "BRAIN_SCHEMA_VERSION",
    "SIMORGH",
    "BrainContext",
    "BrainDecision",
    "BrainIdentity",
    "BrainOutcome",
    "BrainRequest",
    "BrainResult",
    "BrainTrace",
    "BrainTraceEvent",
    "BrainTurn",
    "DegradationReason",
    "FailureKind",
    "MemoryNamespace",
    "Principal",
    "RecalledMemory",
    "SimorghBrain",
    "brain_identity",
    "get_brain",
    "identity_payload",
    "memory_namespace_for",
    "reset_brain",
    "thinking_label",
]
