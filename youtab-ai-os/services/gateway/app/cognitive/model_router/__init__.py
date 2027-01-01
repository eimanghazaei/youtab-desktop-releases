"""``cognitive/model_router/`` — Amendment §B sovereignty-aware routing.

This sibling is **load-bearing**. The protocol surface here encodes the
operator-locked sovereign-native-intelligence trajectory (Clarification B
at commit ``216b8ae``):

> External models are accelerators and transitional collaborators —
> not the permanent center of the system.

Three structural invariants (Amendment §B):

1. The five-tuple :class:`RoutingContext` cannot lose a dimension.
2. :class:`SovereigntyGate` is invoked structurally inside
   :meth:`ModelSelector.select`. Bypass requires modifying the protocol
   default, not the caller. ``sovereignty_only=true`` tenants block
   cloud routes structurally.
3. :class:`CostAttributionSink` is accepted at construction and
   consulted before every model call. No silent fallback if it raises.

Day-one shapes for the long-term direction:

* :class:`ModelFamily.YOUTAB_1` registered from day one (Stage 4 target).
* :class:`LocalRuntime.VLLM` registered from day one (Phase 9 cluster).
* :data:`DEFAULT_ROUTING_POLICY` exports ``prefer_local=True``.

Phase 6.0.4 ships defaults that encode the invariants but do not
implement production-grade routing. Phase 6.8 (cost-aware model router)
wires real per-tenant policy + capability-aware selection + budget
gates + the actual cost ledger integration.
"""
from __future__ import annotations

from app.cognitive.model_router.errors import (
    BudgetEnvelopeExceeded,
    CloudRouteBlocked,
    CognitiveModelRouterError,
    CostAttributionRefused,
    IncompleteRoutingContext,
    NoEligibleModel,
)
from app.cognitive.model_router.models import (
    DEFAULT_ROUTING_POLICY,
    BudgetEnvelope,
    LocalRuntime,
    ModelCapabilityRow,
    ModelFamily,
    ModelIdentity,
    ProviderHealth,
    Reservation,
    ReservationStatus,
    RoutingContext,
    RoutingDecision,
    SovereigntyClass,
    SovereigntyPreference,
    TaskClass,
    TaskClassExtension,
    TenantRoutingPolicy,
    seed_capability_matrix,
)
from app.cognitive.model_router.protocols import (
    CostAttributionSink,
    DefaultModelSelector,
    DefaultSovereigntyGate,
    DefaultTaskClassClassifier,
    ModelSelector,
    NoOpCostAttributionSink,
    NoOpRouterTelemetry,
    RouterTelemetry,
    SovereigntyGate,
    TaskClassClassifier,
)


__all__ = [
    "BudgetEnvelope",
    "BudgetEnvelopeExceeded",
    "CloudRouteBlocked",
    "CognitiveModelRouterError",
    "CostAttributionRefused",
    "CostAttributionSink",
    "DEFAULT_ROUTING_POLICY",
    "DefaultModelSelector",
    "DefaultSovereigntyGate",
    "DefaultTaskClassClassifier",
    "IncompleteRoutingContext",
    "LocalRuntime",
    "ModelCapabilityRow",
    "ModelFamily",
    "ModelIdentity",
    "ModelSelector",
    "NoEligibleModel",
    "NoOpCostAttributionSink",
    "NoOpRouterTelemetry",
    "ProviderHealth",
    "Reservation",
    "ReservationStatus",
    "RouterTelemetry",
    "RoutingContext",
    "RoutingDecision",
    "SovereigntyClass",
    "SovereigntyGate",
    "SovereigntyPreference",
    "TaskClass",
    "TaskClassClassifier",
    "TaskClassExtension",
    "TenantRoutingPolicy",
    "seed_capability_matrix",
]
