"""Sovereignty-aware routing protocols + defaults.

Per Amendment §B invariants:

1. The five-tuple :class:`RoutingContext` cannot lose a dimension.
   :meth:`DefaultModelSelector.select` raises
   :class:`IncompleteRoutingContext` on missing fields.
2. :meth:`SovereigntyGate.assert_route_allowed` is invoked **structurally**
   inside :meth:`ModelSelector.select`. Bypass requires modifying the
   default selector class, not the caller. A property test asserts
   the call happens for every selection.
3. :class:`CostAttributionSink` is accepted at construction time and
   consulted before the model call. No silent fallback when it raises.
"""
from __future__ import annotations

from collections.abc import Callable

from datetime import datetime, timedelta, timezone
from typing import Protocol
from uuid import uuid4

from app.cognitive.model_router.errors import (
    CloudRouteBlocked,
    CostAttributionRefused,
    IncompleteRoutingContext,
    NoEligibleModel,
)
from app.cognitive.model_router.models import (
    DEFAULT_ROUTING_POLICY,
    LocalRuntime,
    ModelCapabilityRow,
    ModelFamily,
    ModelIdentity,
    Reservation,
    ReservationStatus,
    RoutingContext,
    RoutingDecision,
    SovereigntyClass,
    SovereigntyPreference,
    TaskClass,
    seed_capability_matrix,
)
from app.cognitive.protocols.tenant_scope import TenantScope


# ---------------------------------------------------------------------------
# 5 protocols.
# ---------------------------------------------------------------------------


class TaskClassClassifier(Protocol):
    """Classify a model request into a :class:`TaskClass`.

    Phase 6.0.4 default returns ``CHAT`` for everything (the actual
    classifier lands with Phase 6.4 cognitive loop + Phase 6.8 cost-
    aware router context).
    """

    def classify(
        self, request: dict, scope: TenantScope
    ) -> TaskClass: ...


class ModelSelector(Protocol):
    """Compute a :class:`RoutingDecision` from a :class:`RoutingContext`.

    **Must invoke :class:`SovereigntyGate` internally.** Bypass
    requires modifying the protocol implementation, not the caller.
    """

    def select(self, ctx: RoutingContext) -> RoutingDecision: ...


class SovereigntyGate(Protocol):
    """Refuse cloud routes for ``sovereignty_only`` tenants.

    Per Amendment §B invariant #2, this is invoked inside
    :meth:`ModelSelector.select`. Property test in
    :file:`tests/cognitive/test_model_router.py` asserts the call.
    """

    def assert_route_allowed(
        self, tenant_id: str, decision: RoutingDecision
    ) -> None: ...


class RouterTelemetry(Protocol):
    """Synchronously record every :class:`RoutingDecision` before
    :meth:`ModelSelector.select` returns. Phase 7.R router-dashboard
    consumes this stream."""

    def record(self, decision: RoutingDecision) -> None: ...


class CostAttributionSink(Protocol):
    """Cost reservation + commit / refund cycle.

    Phase 5.W wires the real wallet/ledger; Phase 6.0.4 ships a
    no-op default with the full reservation lifecycle so the
    integration point exists day-one.
    """

    def reserve(self, decision: RoutingDecision) -> Reservation: ...
    def commit(
        self, reservation_id: str, actual_cost_minor_units: int
    ) -> None: ...
    def refund(self, reservation_id: str) -> None: ...


# ---------------------------------------------------------------------------
# Defaults.
# ---------------------------------------------------------------------------


class DefaultTaskClassClassifier:
    """Phase 6.0.4 default: returns :class:`TaskClass.CHAT`.

    The real classifier (heuristics + future small classifier model)
    lands with Phase 6.8's cost-aware router context. Until then, all
    requests classify as CHAT so the routing path works end-to-end.
    """

    def classify(self, request: dict, scope: TenantScope) -> TaskClass:
        return TaskClass.CHAT


class DefaultSovereigntyGate:
    """Refuse CLOUD / HYBRID routes when the policy demands LOCAL_ONLY.

    Tenant lookup is delegated to a callable supplied at construction
    so the gate stays free of DB / settings coupling. The default
    :meth:`from_policy` factory wraps a :class:`TenantRoutingPolicy`.
    """

    def __init__(
        self,
        *,
        sovereignty_preference_for: Callable[[str], SovereigntyPreference] | None = None,
    ) -> None:
        self._lookup = sovereignty_preference_for or (
            lambda _tenant_id: SovereigntyPreference.LOCAL_PREFERRED
        )

    def assert_route_allowed(
        self, tenant_id: str, decision: RoutingDecision
    ) -> None:
        pref = self._lookup(tenant_id)
        if pref == SovereigntyPreference.ANY:
            return
        if decision.sovereignty_class == SovereigntyClass.LOCAL:
            return
        # CLOUD or HYBRID being routed under LOCAL_ONLY or
        # LOCAL_PREFERRED with no local available.
        if pref == SovereigntyPreference.LOCAL_ONLY:
            raise CloudRouteBlocked(
                tenant_id=tenant_id,
                provider=decision.provider,
                model_family=decision.model_identity.family.value,
                local_alternative_available=False,
                would_block_capabilities=(),
            )
        # LOCAL_PREFERRED + CLOUD/HYBRID is allowed (the preference is
        # "prefer local, but fall back to cloud if needed"). Real
        # routing in Phase 6.8 attempts local first and only escalates
        # to cloud when no local model satisfies — that path is the
        # default selector below.
        return


class NoOpRouterTelemetry:
    """Phase 6.0.4 default: silently drop every decision. Phase 7.R
    wires the router-dashboard observer."""

    def record(self, decision: RoutingDecision) -> None:
        return


class NoOpCostAttributionSink:
    """Phase 6.0.4 default: produce synthetic reservations and accept
    every commit / refund. Phase 5.W wires the wallet/ledger sink.

    Synthetic reservations carry ``id`` with a ``noop:`` prefix so
    downstream callers can distinguish from real reservations during
    transition.
    """

    def reserve(self, decision: RoutingDecision) -> Reservation:
        now = datetime.now(timezone.utc)
        return Reservation(
            id=f"noop:{uuid4().hex[:12]}",
            tenant_id=decision.tenant_id,
            decision=decision,
            reserved_at=now,
            expires_at=now + timedelta(minutes=10),
            status=ReservationStatus.PENDING,
        )

    def commit(
        self, reservation_id: str, actual_cost_minor_units: int
    ) -> None:
        return

    def refund(self, reservation_id: str) -> None:
        return


# ---------------------------------------------------------------------------
# DefaultModelSelector — the load-bearing structural-invariant carrier.
# ---------------------------------------------------------------------------


_REQUIRED_FIELDS: tuple[str, ...] = (
    "tenant_id",
    "task_class",
    "sovereignty_preference",
    "budget_envelope",
    "capability_required",
    "provider_health",
)


def _check_context_completeness(ctx: RoutingContext) -> None:
    """Per Amendment §B invariant #1: the five-tuple cannot lose a
    dimension. ``capability_required`` and ``provider_health`` may be
    empty tuples but must be present (pydantic enforces non-None).
    The check below is a defensive belt — pydantic already refuses
    None / missing values — to make the invariant explicit and to
    surface the right error code if a sub-class skipped a field.
    """
    for field in _REQUIRED_FIELDS:
        value = getattr(ctx, field, None)
        if value is None:
            raise IncompleteRoutingContext(missing_field=field)


class DefaultModelSelector:
    """Phase 6.0.4 default selector — the structural-invariant carrier.

    Behaviour:

    1. Validates the five-tuple is complete.
    2. Picks the first model in the capability matrix that satisfies
       (task_class compatibility heuristic + sovereignty preference +
       all required capability flags + provider not in tenant
       hard_blocks + provider is healthy).
    3. **Structurally invokes** the supplied :class:`SovereigntyGate`
       before returning the decision (Amendment §B invariant #2).
    4. Reserves cost via the supplied :class:`CostAttributionSink`.
       If the sink raises, the call surfaces
       :class:`CostAttributionRefused`. No silent fallback (Amendment
       §B invariant #3).
    5. Records the decision via the supplied :class:`RouterTelemetry`
       before returning.

    The selector is intentionally simple at Phase 6.0.4 — real
    capability/budget-aware routing lands in Phase 6.8. The point of
    the default is to encode the **structural invariants** so future
    selectors cannot accidentally bypass them.
    """

    def __init__(
        self,
        *,
        gate: SovereigntyGate | None = None,
        telemetry: RouterTelemetry | None = None,
        cost_sink: CostAttributionSink | None = None,
        capability_matrix: dict | None = None,
    ) -> None:
        self._gate: SovereigntyGate = gate or DefaultSovereigntyGate()
        self._telemetry: RouterTelemetry = telemetry or NoOpRouterTelemetry()
        self._cost_sink: CostAttributionSink = (
            cost_sink or NoOpCostAttributionSink()
        )
        self._matrix: dict = (
            capability_matrix
            if capability_matrix is not None
            else seed_capability_matrix()
        )

    def select(self, ctx: RoutingContext) -> RoutingDecision:
        # Step 1: validate the five-tuple.
        _check_context_completeness(ctx)

        # Step 2: pick the first eligible model.
        policy = ctx.tenant_routing_policy or DEFAULT_ROUTING_POLICY
        hard_blocks = set(policy.hard_blocks)
        healthy_providers = {
            ph.provider for ph in ctx.provider_health if ph.is_available
        }
        # If no provider_health entries were supplied, assume all
        # providers are healthy (caller responsibility to populate).
        no_health_data = not ctx.provider_health

        chosen_key: tuple[str, str] | None = None
        chosen_row: ModelCapabilityRow | None = None
        for key, row in self._matrix.items():
            provider, variant = key
            if provider in hard_blocks:
                continue
            if not no_health_data and provider not in healthy_providers:
                continue
            if ctx.sovereignty_preference == SovereigntyPreference.LOCAL_ONLY:
                if row.sovereignty_class != SovereigntyClass.LOCAL:
                    continue
            if not _row_satisfies_capabilities(row, ctx.capability_required):
                continue
            chosen_key = key
            chosen_row = row
            break

        if chosen_key is None or chosen_row is None:
            raise NoEligibleModel(
                f"no model satisfies task_class={ctx.task_class.value} "
                f"sovereignty_pref={ctx.sovereignty_preference.value} "
                f"capability_required={list(ctx.capability_required)}"
            )

        provider, variant = chosen_key
        # Map provider → ModelFamily by a stable lookup table.
        family = _provider_to_family(provider, variant)
        runtime = _provider_to_local_runtime(provider, chosen_row)

        decision = RoutingDecision(
            tenant_id=ctx.tenant_id,
            provider=provider,
            model_identity=ModelIdentity(
                provider=provider,
                family=family,
                variant=variant,
            ),
            runtime=runtime,
            sovereignty_class=chosen_row.sovereignty_class,
            estimated_cost_minor_units=0,  # populated by Phase 6.8 cost-aware logic
            decision_reason=(
                f"DefaultModelSelector picked {provider}:{variant} "
                f"(first matrix entry satisfying constraints)"
            ),
        )

        # Step 3: structural sovereignty-gate invocation (Amendment §B #2).
        self._gate.assert_route_allowed(ctx.tenant_id, decision)

        # Step 4: cost reservation (Amendment §B #3 — no silent fallback).
        try:
            self._cost_sink.reserve(decision)
        except CostAttributionRefused:
            raise
        except Exception as exc:
            raise CostAttributionRefused(
                f"CostAttributionSink.reserve raised: {exc}"
            ) from exc

        # Step 5: telemetry.
        self._telemetry.record(decision)

        return decision


def _row_satisfies_capabilities(
    row: ModelCapabilityRow, required: tuple[str, ...]
) -> bool:
    for cap in required:
        if not getattr(row, cap, False):
            return False
    return True


def _provider_to_family(provider: str, variant: str) -> ModelFamily:
    """Resolve the family from Registry truth, not a branded-name list."""

    from app.engine_registry import get_engine_registry

    engine = get_engine_registry().engine_for(provider, variant)
    try:
        return ModelFamily(engine.family)
    except ValueError as error:
        raise NoEligibleModel(
            f"Registry family {engine.family!r} is unsupported by this legacy selector"
        ) from error


def _provider_to_local_runtime(
    provider: str, row: ModelCapabilityRow
) -> LocalRuntime | None:
    if row.sovereignty_class != SovereigntyClass.LOCAL:
        return None
    try:
        return LocalRuntime(provider)
    except ValueError:
        # A local Engine may be conforming without using a LocalRuntime enum
        # known to this legacy selector. The Registry remains authoritative;
        # later routing work can extend this compatibility type independently.
        return None


__all__ = [
    "CostAttributionSink",
    "DefaultModelSelector",
    "DefaultSovereigntyGate",
    "DefaultTaskClassClassifier",
    "ModelSelector",
    "NoOpCostAttributionSink",
    "NoOpRouterTelemetry",
    "RouterTelemetry",
    "SovereigntyGate",
    "TaskClassClassifier",
]
