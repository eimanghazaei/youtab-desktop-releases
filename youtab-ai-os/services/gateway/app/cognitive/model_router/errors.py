"""Errors raised under ``app.cognitive.model_router``.

Six typed errors covering the routing surface. Per Amendment §B
invariant #3, ``CostAttributionRefused`` is a refusal — no silent
fallback path. Callers must surface it; the router never proceeds
without a successful reservation.
"""
from __future__ import annotations

from app.cognitive.protocols.errors import CognitiveError


class CognitiveModelRouterError(CognitiveError):
    """Base for every error raised under ``app.cognitive.model_router``."""

    error_code: str = "cognitive_model_router_error"


class IncompleteRoutingContext(CognitiveModelRouterError):
    """Raised when :meth:`ModelSelector.select` is called with a
    :class:`RoutingContext` missing one of the five required tuple
    dimensions.

    Per Amendment §B invariant #1, the five-tuple cannot lose a
    dimension. The error names the missing field so callers can
    correct + retry.
    """

    error_code: str = "cognitive_routing_context_incomplete"
    http_status: int | None = 422

    def __init__(self, missing_field: str) -> None:
        super().__init__(
            f"RoutingContext missing required dimension: {missing_field!r}"
        )
        self.missing_field = missing_field


class CloudRouteBlocked(CognitiveModelRouterError):
    """Raised by :class:`SovereigntyGate` when a tenant has
    ``sovereignty_only=true`` and the proposed route is cloud-classified.

    Carries:

    * ``tenant_id`` — the blocked tenant.
    * ``provider`` / ``model_family`` — what was attempted.
    * ``local_alternative_available`` — whether the router could have
      picked a local model for this task class (operator playbook
      hint).
    * ``would_block_capabilities`` — tuple of capability names the
      block prevents (helps operators decide whether to widen
      ``sovereignty_only`` to ``local_preferred``).
    """

    error_code: str = "cognitive_cloud_route_blocked"
    http_status: int | None = 403

    def __init__(
        self,
        tenant_id: str,
        provider: str,
        model_family: str,
        *,
        local_alternative_available: bool = False,
        would_block_capabilities: tuple[str, ...] = (),
    ) -> None:
        super().__init__(
            f"sovereignty_only tenant {tenant_id!r} cannot route to "
            f"cloud provider={provider!r} family={model_family!r}"
        )
        self.tenant_id = tenant_id
        self.provider = provider
        self.model_family = model_family
        self.local_alternative_available = local_alternative_available
        self.would_block_capabilities = would_block_capabilities


class NoEligibleModel(CognitiveModelRouterError):
    """Raised when the capability matrix contains no model that
    simultaneously satisfies the task class + sovereignty preference +
    capability requirement + provider health filters.
    """

    error_code: str = "cognitive_no_eligible_model"
    http_status: int | None = 503


class BudgetEnvelopeExceeded(CognitiveModelRouterError):
    """Raised before the model call when the estimated cost would
    breach the :class:`BudgetEnvelope`. Distinct from a runtime breach
    of the agent's :class:`BudgetTracker` — this one is preflight.
    """

    error_code: str = "cognitive_budget_envelope_exceeded"
    http_status: int | None = 402


class CostAttributionRefused(CognitiveModelRouterError):
    """Raised when the configured :class:`CostAttributionSink` refuses
    a reservation. Per Amendment §B invariant #3, the router does NOT
    silently fall back — the call surfaces the refusal.
    """

    error_code: str = "cognitive_cost_attribution_refused"
    http_status: int | None = 402


__all__ = [
    "BudgetEnvelopeExceeded",
    "CloudRouteBlocked",
    "CognitiveModelRouterError",
    "CostAttributionRefused",
    "IncompleteRoutingContext",
    "NoEligibleModel",
]
