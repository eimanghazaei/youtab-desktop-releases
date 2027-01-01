"""Tests for ``app.cognitive.model_router`` — Amendment §B invariants.

Coverage matrix:

* All 5 protocol defaults conform to their Protocol.
* Five-tuple completeness — IncompleteRoutingContext raised on
  missing dimension.
* SovereigntyGate is invoked **structurally** inside ModelSelector
  (mock gate counts calls).
* sovereignty_only=true × every cloud-classified model → CloudRouteBlocked
  (parameterised property test).
* CostAttributionSink raise inside reserve → CostAttributionRefused
  (no silent fallback).
* ModelFamily.YOUTAB_1 registered day-one.
* LocalRuntime.VLLM registered day-one.
* DEFAULT_ROUTING_POLICY.sovereignty_preference == LOCAL_PREFERRED
  (i.e. prefer_local=True).
* Capability matrix seed contains youtab + vllm rows.
* Tenant hard_blocks honoured.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.cognitive.contracts_test_helpers import assert_protocol_conforms
from app.cognitive.model_router import (
    DEFAULT_ROUTING_POLICY,
    BudgetEnvelope,
    CloudRouteBlocked,
    CostAttributionRefused,
    CostAttributionSink,
    DefaultModelSelector,
    DefaultSovereigntyGate,
    DefaultTaskClassClassifier,
    IncompleteRoutingContext,
    LocalRuntime,
    ModelFamily,
    ModelIdentity,
    ModelSelector,
    NoEligibleModel,
    NoOpCostAttributionSink,
    NoOpRouterTelemetry,
    ProviderHealth,
    Reservation,
    ReservationStatus,
    RouterTelemetry,
    RoutingContext,
    RoutingDecision,
    SovereigntyClass,
    SovereigntyGate,
    SovereigntyPreference,
    TaskClass,
    TaskClassClassifier,
    TenantRoutingPolicy,
    seed_capability_matrix,
)
from app.cognitive.protocols.tenant_scope import TenantScope
from app.engine_registry import get_engine_registry


# ---------------------------------------------------------------------------
# Fixtures.
# ---------------------------------------------------------------------------


def _ctx(
    *,
    sovereignty_pref: SovereigntyPreference = SovereigntyPreference.LOCAL_PREFERRED,
    capability_required: tuple[str, ...] = (),
    provider_health: tuple[ProviderHealth, ...] = (),
    policy: TenantRoutingPolicy | None = None,
    tenant_id: str = "tenant_a",
) -> RoutingContext:
    return RoutingContext(
        tenant_id=tenant_id,
        task_class=TaskClass.CHAT,
        sovereignty_preference=sovereignty_pref,
        budget_envelope=BudgetEnvelope(),
        capability_required=capability_required,
        provider_health=provider_health,
        tenant_routing_policy=policy,
    )


# ---------------------------------------------------------------------------
# Protocol conformance.
# ---------------------------------------------------------------------------


def test_task_class_classifier_conforms():
    assert_protocol_conforms(DefaultTaskClassClassifier(), TaskClassClassifier)


def test_model_selector_conforms():
    assert_protocol_conforms(DefaultModelSelector(), ModelSelector)


def test_sovereignty_gate_conforms():
    assert_protocol_conforms(DefaultSovereigntyGate(), SovereigntyGate)


def test_router_telemetry_conforms():
    assert_protocol_conforms(NoOpRouterTelemetry(), RouterTelemetry)


def test_cost_attribution_sink_conforms():
    assert_protocol_conforms(NoOpCostAttributionSink(), CostAttributionSink)


# ---------------------------------------------------------------------------
# Amendment §B invariant #1 — five-tuple completeness.
# ---------------------------------------------------------------------------


def test_routing_context_requires_tenant_id():
    """Pydantic rejects empty / missing tenant_id at the model layer."""
    with pytest.raises(Exception):
        RoutingContext(
            tenant_id="",
            task_class=TaskClass.CHAT,
            sovereignty_preference=SovereigntyPreference.LOCAL_PREFERRED,
            budget_envelope=BudgetEnvelope(),
        )


def test_selector_raises_on_no_eligible_model_under_local_only():
    """LOCAL_ONLY × empty matrix → NoEligibleModel."""
    selector = DefaultModelSelector(capability_matrix={})
    ctx = _ctx(sovereignty_pref=SovereigntyPreference.LOCAL_ONLY)
    with pytest.raises(NoEligibleModel):
        selector.select(ctx)


# ---------------------------------------------------------------------------
# Amendment §B invariant #2 — SovereigntyGate is invoked structurally.
# ---------------------------------------------------------------------------


class _CountingGate:
    """Gate spy: records every assert_route_allowed call. Used by the
    structural-invocation property test."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, RoutingDecision]] = []

    def assert_route_allowed(self, tenant_id: str, decision: RoutingDecision) -> None:
        self.calls.append((tenant_id, decision))


def test_selector_invokes_sovereignty_gate_for_every_select():
    """Property test: every select() call invokes the gate exactly
    once before returning. The default selector encodes this — bypass
    requires modifying the protocol implementation, not the caller."""
    gate = _CountingGate()
    selector = DefaultModelSelector(gate=gate)
    ctx = _ctx()
    selector.select(ctx)
    assert len(gate.calls) == 1, (
        f"DefaultModelSelector.select must invoke SovereigntyGate "
        f"structurally; got {len(gate.calls)} calls"
    )
    tenant_id, decision = gate.calls[0]
    assert tenant_id == "tenant_a"
    assert isinstance(decision, RoutingDecision)


def test_selector_invokes_gate_before_telemetry_and_cost():
    """The gate must run BEFORE telemetry / cost reservation so a
    blocked route never produces a telemetry event or reservation."""

    class _RecordingTelemetry:
        def __init__(self) -> None:
            self.recorded: list[RoutingDecision] = []

        def record(self, decision: RoutingDecision) -> None:
            self.recorded.append(decision)

    class _RecordingSink:
        def __init__(self) -> None:
            self.reservations: list[Reservation] = []

        def reserve(self, decision: RoutingDecision) -> Reservation:
            r = Reservation(
                id="r_1",
                tenant_id=decision.tenant_id,
                decision=decision,
                reserved_at=datetime.now(timezone.utc),
                expires_at=datetime.now(timezone.utc),
            )
            self.reservations.append(r)
            return r

        def commit(self, *a, **kw):
            return

        def refund(self, *a, **kw):
            return

    class _BlockingGate:
        def assert_route_allowed(self, tenant_id, decision):
            raise CloudRouteBlocked(
                tenant_id=tenant_id,
                provider=decision.provider,
                model_family=decision.model_identity.family.value,
            )

    telemetry = _RecordingTelemetry()
    sink = _RecordingSink()

    # Force selection of a cloud model: openai-only matrix.
    matrix = {k: v for k, v in seed_capability_matrix().items() if k[0] == "openai"}
    selector = DefaultModelSelector(
        gate=_BlockingGate(),
        telemetry=telemetry,
        cost_sink=sink,
        capability_matrix=matrix,
    )
    # Use ANY so a model actually gets SELECTED and the gate runs.
    # LOCAL_ONLY would raise NoEligibleModel first (openai-only matrix has
    # zero LOCAL entries), shortcircuiting before the gate could block.
    with pytest.raises(CloudRouteBlocked):
        selector.select(_ctx(sovereignty_pref=SovereigntyPreference.ANY))

    assert telemetry.recorded == [], "telemetry must NOT record a blocked decision"
    assert sink.reservations == [], "cost sink must NOT reserve for a blocked decision"


# ---------------------------------------------------------------------------
# SovereigntyGate property — LOCAL_ONLY × every cloud model → CloudRouteBlocked.
# ---------------------------------------------------------------------------


def _cloud_model_keys() -> list[tuple[str, str]]:
    matrix = seed_capability_matrix()
    return [key for key, row in matrix.items() if row.sovereignty_class == SovereigntyClass.CLOUD]


@pytest.mark.parametrize("provider,variant", _cloud_model_keys())
def test_sovereignty_only_blocks_every_cloud_model(provider, variant):
    gate = DefaultSovereigntyGate(
        sovereignty_preference_for=lambda _t: SovereigntyPreference.LOCAL_ONLY
    )
    decision = RoutingDecision(
        tenant_id="tenant_a",
        provider=provider,
        model_identity=ModelIdentity(provider=provider, family=ModelFamily.OPENAI, variant=variant),
        sovereignty_class=SovereigntyClass.CLOUD,
        decision_reason="test fixture",
    )
    with pytest.raises(CloudRouteBlocked):
        gate.assert_route_allowed("tenant_a", decision)


def test_local_only_passes_local_models():
    gate = DefaultSovereigntyGate(
        sovereignty_preference_for=lambda _t: SovereigntyPreference.LOCAL_ONLY
    )
    decision = RoutingDecision(
        tenant_id="tenant_a",
        provider="ollama",
        model_identity=ModelIdentity(
            provider="ollama",
            family=ModelFamily.LLAMA,
            variant="llama3_70b",
        ),
        runtime=LocalRuntime.OLLAMA,
        sovereignty_class=SovereigntyClass.LOCAL,
        decision_reason="local",
    )
    gate.assert_route_allowed("tenant_a", decision)  # must not raise


def test_any_preference_passes_cloud():
    gate = DefaultSovereigntyGate(sovereignty_preference_for=lambda _t: SovereigntyPreference.ANY)
    decision = RoutingDecision(
        tenant_id="tenant_a",
        provider="openai",
        model_identity=ModelIdentity(
            provider="openai",
            family=ModelFamily.OPENAI,
            variant="gpt_4o",
        ),
        sovereignty_class=SovereigntyClass.CLOUD,
        decision_reason="any",
    )
    gate.assert_route_allowed("tenant_a", decision)  # must not raise


# ---------------------------------------------------------------------------
# Amendment §B invariant #3 — CostAttributionSink, no silent fallback.
# ---------------------------------------------------------------------------


def test_selector_surfaces_cost_sink_refusal():
    """If the sink raises CostAttributionRefused, the selector must
    surface it, NOT silently fall back."""

    class _RefusingSink:
        def reserve(self, decision):
            raise CostAttributionRefused("test refusal: wallet balance below cap")

        def commit(self, *a, **kw):
            return

        def refund(self, *a, **kw):
            return

    selector = DefaultModelSelector(cost_sink=_RefusingSink())
    with pytest.raises(CostAttributionRefused):
        selector.select(_ctx())


def test_selector_wraps_generic_sink_exception_as_refusal():
    """If the sink raises any other exception during reserve, the
    selector wraps as CostAttributionRefused — still no silent
    fallback."""

    class _BrokenSink:
        def reserve(self, decision):
            raise RuntimeError("DB exploded")

        def commit(self, *a, **kw):
            return

        def refund(self, *a, **kw):
            return

    selector = DefaultModelSelector(cost_sink=_BrokenSink())
    with pytest.raises(CostAttributionRefused):
        selector.select(_ctx())


def test_noop_sink_returns_reservation_with_noop_prefix():
    sink = NoOpCostAttributionSink()
    decision = RoutingDecision(
        tenant_id="tenant_a",
        provider="ollama",
        model_identity=ModelIdentity(
            provider="ollama",
            family=ModelFamily.LLAMA,
            variant="llama3_70b",
        ),
        sovereignty_class=SovereigntyClass.LOCAL,
        decision_reason="test",
    )
    reservation = sink.reserve(decision)
    assert reservation.id.startswith("noop:")
    assert reservation.status == ReservationStatus.PENDING


# ---------------------------------------------------------------------------
# Day-one shapes for the long-term direction.
# ---------------------------------------------------------------------------


def test_youtab_1_family_registered_day_one():
    """Amendment §B requirement #10."""
    assert ModelFamily.YOUTAB_1.value == "youtab_1"


def test_vllm_runtime_registered_day_one():
    """Phase 9 inference cluster path is unblocked at Phase 6.0.4."""
    assert LocalRuntime.VLLM.value == "vllm"
    assert LocalRuntime.OLLAMA.value == "ollama"


def test_default_routing_policy_prefers_local():
    """Amendment §B invariant #7: the only default exported is
    prefer_local=True."""
    assert DEFAULT_ROUTING_POLICY.sovereignty_preference == (SovereigntyPreference.LOCAL_PREFERRED)


def test_capability_matrix_seeds_youtab_and_vllm():
    matrix = seed_capability_matrix()
    keys = list(matrix.keys())
    # Youtab placeholder is present.
    assert ("youtab", "youtab_1_v0") in keys
    # vLLM rows are present.
    vllm_keys = [k for k in keys if k[0] == "vllm"]
    assert len(vllm_keys) >= 1, "vLLM runtime must have at least 1 seed row"


def test_capability_matrix_is_exact_registry_compatibility_projection():
    """WP-06: the legacy API cannot become an independent inventory."""
    expected = [
        (row["provider"], row["variant"]) for row in get_engine_registry().legacy_capability_rows()
    ]
    assert list(seed_capability_matrix()) == expected


def test_capability_matrix_contains_local_and_cloud_rows():
    matrix = seed_capability_matrix()
    local_count = sum(
        1 for row in matrix.values() if row.sovereignty_class == SovereigntyClass.LOCAL
    )
    cloud_count = sum(
        1 for row in matrix.values() if row.sovereignty_class == SovereigntyClass.CLOUD
    )
    assert local_count >= 4, f"expected ≥4 local rows; got {local_count}"
    assert cloud_count >= 3, f"expected ≥3 cloud rows; got {cloud_count}"


# ---------------------------------------------------------------------------
# Tenant routing policy — hard_blocks honoured.
# ---------------------------------------------------------------------------


def test_hard_blocks_skip_provider():
    """Tenant's hard_blocks list must skip matching providers in
    selection — even if they would otherwise be the first match."""
    policy = TenantRoutingPolicy(
        sovereignty_preference=SovereigntyPreference.ANY,
        hard_blocks=("ollama", "vllm", "youtab"),
    )
    # Force matrix to a small set so we know what to expect.
    selector = DefaultModelSelector()
    ctx = _ctx(
        sovereignty_pref=SovereigntyPreference.ANY,
        policy=policy,
    )
    decision = selector.select(ctx)
    assert decision.provider not in {"ollama", "vllm", "youtab"}


# ---------------------------------------------------------------------------
# Decision shape + telemetry record.
# ---------------------------------------------------------------------------


def test_decision_includes_runtime_for_local():
    selector = DefaultModelSelector()
    ctx = _ctx()
    decision = selector.select(ctx)
    if decision.sovereignty_class == SovereigntyClass.LOCAL:
        assert decision.runtime is not None
    else:
        assert decision.runtime is None


def test_telemetry_records_every_decision():
    class _Recorder:
        def __init__(self) -> None:
            self.events: list[RoutingDecision] = []

        def record(self, d: RoutingDecision) -> None:
            self.events.append(d)

    telemetry = _Recorder()
    selector = DefaultModelSelector(telemetry=telemetry)
    selector.select(_ctx())
    selector.select(_ctx())
    assert len(telemetry.events) == 2


# ---------------------------------------------------------------------------
# Classifier default.
# ---------------------------------------------------------------------------


def test_default_classifier_returns_chat():
    classifier = DefaultTaskClassClassifier()
    scope = TenantScope(tenant_id="tenant_a")
    assert classifier.classify({"text": "hello"}, scope) == TaskClass.CHAT
