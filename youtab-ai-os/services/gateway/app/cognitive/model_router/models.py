"""Sovereignty-aware routing shapes.

Day-one shapes that make the operator-locked sovereign-native-intelligence
trajectory (Clarification B at commit ``216b8ae``) measurable + enforceable:

* :class:`SovereigntyClass` tags every model as ``LOCAL`` / ``CLOUD`` /
  ``HYBRID``. The :class:`SovereigntyGate` consults this tag — bypass
  requires modifying the protocol, not the caller.
* :class:`ModelFamily` carries ``youtab_1`` as a registered value
  **from day one**, so Stage 4 of the training plan (Youtab-1) lands
  into a model-identity registry that has been waiting for it.
* :class:`LocalRuntime` carries ``OLLAMA`` (production) and ``VLLM``
  (future Phase 9). vLLM is the path for high-throughput batched
  inference at the eventual inference-cluster stage.
* :class:`DEFAULT_ROUTING_POLICY` exports ``prefer_local=True`` — the
  only default policy callers get. Cloud routes require an explicit
  policy object, never an implicit fallback.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Open-ended TaskClass (extensible via the TaskClassExtension registry).
# ---------------------------------------------------------------------------


class TaskClass(str, Enum):
    """Coarse routing taxonomy. Open enum — future task classes (e.g.
    ``plc_static_analysis``, ``industrial_diagnostic``) register via
    :class:`TaskClassExtension` without a protocol change."""

    CHAT = "chat"
    REASONING = "reasoning"
    CODE = "code"
    EMBEDDING = "embedding"
    VISION = "vision"
    VOICE = "voice"


class TaskClassExtension(BaseModel):
    """Per-deployment extension to the TaskClass enum.

    Phase 6.0.4 ships the registry shape; Phase 6.8 + downstream phases
    register new task classes (PLC, industrial diagnostic, etc.) by
    appending to a process-wide registry."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(..., min_length=1, max_length=64)
    description: str = Field(..., max_length=256)
    sovereignty_default: "SovereigntyClass | None" = Field(default=None)


# ---------------------------------------------------------------------------
# Sovereignty.
# ---------------------------------------------------------------------------


class SovereigntyClass(str, Enum):
    """Per-model sovereignty tag the :class:`SovereigntyGate` consults."""

    LOCAL = "local"
    """Runs entirely on platform-controlled infrastructure (Ollama,
    vLLM, eventual Youtab-1)."""

    CLOUD = "cloud"
    """Goes out to a third-party AI provider (OpenAI, Anthropic,
    Google, etc.). Blocked for ``sovereignty_only=true`` tenants."""

    HYBRID = "hybrid"
    """Routed through a vendor whose deployment can be self-hosted in
    customer infrastructure (e.g. an enterprise on-prem deployment).
    Treated as cloud unless the operator has whitelisted the specific
    deployment."""


class SovereigntyPreference(str, Enum):
    """Tenant-side sovereignty knob."""

    LOCAL_ONLY = "local_only"
    """Block any non-LOCAL route. ``SovereigntyGate`` raises
    ``CloudRouteBlocked`` for CLOUD / HYBRID."""

    LOCAL_PREFERRED = "local_preferred"
    """Prefer LOCAL; allow CLOUD as fallback if no LOCAL model
    satisfies the task class + capability requirement."""

    ANY = "any"
    """No sovereignty preference."""


# ---------------------------------------------------------------------------
# Model identity.
# ---------------------------------------------------------------------------


class ModelFamily(str, Enum):
    """Registered model families. ``youtab_1`` is the long-term target;
    registering from day one is the operator-locked anti-shrink
    discipline (Amendment §B requirement #10)."""

    LLAMA = "llama"
    QWEN = "qwen"
    QWEN_CODER = "qwen_coder"
    MISTRAL = "mistral"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    GLM = "glm"
    """GLM-lineage family. Originally the Z.ai tiers, including the vision ("V")
    members; those were decommissioned on 2026-08-08 and the family now covers
    the registered Moonshot engines, which declare it. Sight moved with the
    decommission — ``OPENAI`` carries the only image-capable engine now."""
    DEEPSEEK = "deepseek"
    """DeepSeek family. Registered as its own family rather than folded into
    ``OPENAI`` because family is how the executor registry keys a binding: a
    DeepSeek engine wearing the OpenAI family would be indistinguishable from a
    real OpenAI engine at the point where the credential is chosen, which is
    exactly the provider/credential crossing the executor map exists to
    prevent."""
    YOUTAB_1 = "youtab_1"
    """Stage 4 target. Registered day-one per Amendment §B."""


class LocalRuntime(str, Enum):
    """Local serving runtimes. vLLM ships in Phase 9 (inference cluster)
    but is registered day-one so the path is unblocked."""

    OLLAMA = "ollama"
    VLLM = "vllm"


class ModelIdentity(BaseModel):
    """One model row in the capability matrix."""

    model_config = ConfigDict(frozen=True)

    provider: str = Field(..., min_length=1, max_length=32)
    """e.g. ``ollama``, ``vllm``, ``openai``, ``anthropic``."""
    family: ModelFamily
    variant: str = Field(..., min_length=1, max_length=64)
    """e.g. ``llama3_70b``, ``qwen_coder_7b``, ``gpt_4o``,
    ``claude_opus_4_6``."""
    fine_tune_id: str | None = Field(default=None, max_length=64)
    adapter_id: str | None = Field(default=None, max_length=64)
    """Per-tenant LoRA adapter; populated when the tenant has an
    opt-in fine-tuned adapter (Phase 9 inference cluster)."""


# ---------------------------------------------------------------------------
# Capability matrix.
# ---------------------------------------------------------------------------


class ModelCapabilityRow(BaseModel):
    """Per-model capability + sovereignty tag."""

    model_config = ConfigDict(frozen=True)

    context_length: int = Field(..., ge=0)
    supports_tool_calling: bool = False
    supports_vision: bool = False
    supports_function_calling: bool = False
    supports_streaming: bool = False
    supports_local_serving: bool = False

    sovereignty_class: SovereigntyClass
    training_data_recency: str | None = Field(default=None, max_length=32)
    """Free-form e.g. ``2024-04`` / ``2025-q1`` — useful for routing
    recency-sensitive task classes."""

    eval_bench_scores: dict[str, float] = Field(default_factory=dict)
    """Per-benchmark score map populated by Phase 8 eval infrastructure."""


# ---------------------------------------------------------------------------
# Routing tuple.
# ---------------------------------------------------------------------------


class ProviderHealth(BaseModel):
    """Snapshot of provider availability + recent error rate."""

    model_config = ConfigDict(frozen=True)

    provider: str = Field(..., min_length=1, max_length=32)
    is_available: bool = True
    """False = circuit-breaker open."""
    recent_error_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    last_check_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class BudgetEnvelope(BaseModel):
    """Preflight cost + latency envelope. Mirrors agent BudgetTracker
    semantics; consulted before the model call to refuse breaches."""

    model_config = ConfigDict(frozen=True)

    token_max: int | None = Field(default=None, ge=0)
    cost_cents_max: int | None = Field(default=None, ge=0)
    latency_ms_max: int | None = Field(default=None, ge=0)


class TenantRoutingPolicy(BaseModel):
    """Per-tenant routing knobs. Phase 6.0.4 ships the shape; Phase 6.8
    wires the admin surface that creates these per tenant."""

    model_config = ConfigDict(frozen=True)

    sovereignty_preference: SovereigntyPreference = SovereigntyPreference.LOCAL_PREFERRED
    default_task_class_routing: dict[str, str] = Field(default_factory=dict)
    """Map of TaskClass.value → preferred model variant. Empty = use
    the router default."""

    hard_blocks: tuple[str, ...] = Field(default=())
    """Provider names (e.g. ``openai``) the tenant refuses entirely."""

    soft_preferences: tuple[str, ...] = Field(default=())
    """Provider names the tenant prefers (router weighs higher when
    multiple models satisfy)."""

    per_role_overrides: dict[str, str] = Field(default_factory=dict)
    """Per-cognitive-role overrides (e.g. ``coder``: ``qwen_coder_7b``)."""


class RoutingContext(BaseModel):
    """The five-tuple every routing decision is computed from.

    Per Amendment §B invariant #1: the five dimensions cannot be lost.
    :meth:`ModelSelector.select` raises :class:`IncompleteRoutingContext`
    if any dimension is missing — silent default-filling is not allowed.

    Fields:

    1. ``task_class`` — what kind of model call is this.
    2. ``sovereignty_preference`` — tenant's LOCAL_ONLY / LOCAL_PREFERRED / ANY.
    3. ``budget_envelope`` — preflight cost / latency cap.
    4. ``capability_required`` — tuple of capability flags the chosen
       model must have (e.g. ``("supports_tool_calling",
       "supports_streaming")``).
    5. ``provider_health`` — tuple of :class:`ProviderHealth` snapshots
       so the selector can skip unhealthy routes.

    Plus :class:`TenantRoutingPolicy` (the tenant's configured knobs)
    and an optional ``request`` payload for the classifier.
    """

    model_config = ConfigDict(frozen=True)

    tenant_id: str = Field(..., min_length=1, max_length=64)
    task_class: TaskClass
    sovereignty_preference: SovereigntyPreference
    budget_envelope: BudgetEnvelope
    capability_required: tuple[str, ...] = Field(default=())
    provider_health: tuple[ProviderHealth, ...] = Field(default=())

    tenant_routing_policy: TenantRoutingPolicy | None = Field(default=None)
    request: dict[str, Any] | None = Field(default=None)


# ---------------------------------------------------------------------------
# Routing decision + reservation.
# ---------------------------------------------------------------------------


class RoutingDecision(BaseModel):
    """The output of :meth:`ModelSelector.select`."""

    model_config = ConfigDict(frozen=True)

    tenant_id: str = Field(..., min_length=1, max_length=64)
    provider: str = Field(..., min_length=1, max_length=32)
    model_identity: ModelIdentity
    runtime: LocalRuntime | None = Field(default=None)
    """LocalRuntime when sovereignty_class is LOCAL; None for CLOUD /
    HYBRID."""

    sovereignty_class: SovereigntyClass
    estimated_cost_minor_units: int = Field(default=0, ge=0)
    decision_reason: str = Field(..., min_length=1, max_length=256)
    """Why this model was chosen; surfaced to the router telemetry."""

    decided_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ReservationStatus(str, Enum):
    PENDING = "pending"
    COMMITTED = "committed"
    REFUNDED = "refunded"
    EXPIRED = "expired"


class Reservation(BaseModel):
    """Cost reservation handed back by :meth:`CostAttributionSink.reserve`.

    Phase 5.W wires the real wallet/ledger behind this. Phase 6.0.4
    ships the shape with a no-op sink so the router's reservation +
    commit / refund cycle is encoded in the protocol from day one.
    """

    model_config = ConfigDict(frozen=True)

    id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    decision: RoutingDecision
    reserved_at: datetime
    expires_at: datetime
    status: ReservationStatus = ReservationStatus.PENDING


# ---------------------------------------------------------------------------
# Default policy — operator-locked at addendum 6.0.0.2.
# ---------------------------------------------------------------------------


DEFAULT_ROUTING_POLICY: TenantRoutingPolicy = TenantRoutingPolicy(
    sovereignty_preference=SovereigntyPreference.LOCAL_PREFERRED,
)
"""The only default policy exported from this module.

Per Amendment §B invariant #7: ``prefer_local=True``. Any caller that
wants a different default must construct an explicit
:class:`TenantRoutingPolicy` — there is no implicit cloud-first path.
"""


# ---------------------------------------------------------------------------
# Capability matrix compatibility projection — authoritative inventory is WP-06.
# ---------------------------------------------------------------------------


def seed_capability_matrix() -> dict[tuple[str, str], ModelCapabilityRow]:
    """Return the pre-WP-06 matrix as an Engine Registry projection.

    This compatibility API and its exact row order remain stable for existing
    callers. Provider/Engine membership and capability facts now live only in
    the versioned backend Registry. Lifecycle admission is deliberately not
    inferred from this legacy projection.
    """
    from app.engine_registry import get_engine_registry

    matrix: dict[tuple[str, str], ModelCapabilityRow] = {}
    for row in get_engine_registry().legacy_capability_rows():
        key = (str(row["provider"]), str(row["variant"]))
        matrix[key] = ModelCapabilityRow(
            context_length=int(row["context_length"]),
            supports_tool_calling=bool(row["supports_tool_calling"]),
            supports_vision=bool(row["supports_vision"]),
            supports_function_calling=bool(row["supports_function_calling"]),
            supports_streaming=bool(row["supports_streaming"]),
            supports_local_serving=bool(row["supports_local_serving"]),
            sovereignty_class=SovereigntyClass(str(row["sovereignty_class"])),
        )
    return matrix


__all__ = [
    "BudgetEnvelope",
    "DEFAULT_ROUTING_POLICY",
    "LocalRuntime",
    "ModelCapabilityRow",
    "ModelFamily",
    "ModelIdentity",
    "ProviderHealth",
    "Reservation",
    "ReservationStatus",
    "RoutingContext",
    "RoutingDecision",
    "SovereigntyClass",
    "SovereigntyPreference",
    "TaskClass",
    "TaskClassExtension",
    "TenantRoutingPolicy",
    "seed_capability_matrix",
]


# Resolve forward ref now that SovereigntyClass exists.
TaskClassExtension.model_rebuild()
