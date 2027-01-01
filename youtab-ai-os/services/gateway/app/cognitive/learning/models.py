"""Frozen shapes for the 7-plane learning substrate.

This module is the single home for:

* :class:`TenantLearningBoundary` — the structural precondition every
  sink call carries (Amendment §C invariant #1).
* Per-plane row shapes for the four "write something" sinks
  (memory-learning / behavioural-adaptation / retrieval-feedback /
  reflection-via-key).
* Per-row ref shapes for the right-to-erasure ``forget()`` op.
* :class:`EvaluationRun` (with ``local_vs_cloud_delta`` —
  trajectory-tracking field).
* :class:`DatasetManifest` + :class:`DatasetRef`.
* :class:`TenantAdapter` — per-tenant adapter registry seam.
* :class:`ContinualLearningCheckpoint` — auditable fine-tune transitions.
* :class:`PLCEvaluationCase` — specialized PLC learning case shape,
  declared day-one per Amendment §A PLC framing.
* Fine-tuning request / job-ref / status shapes.

**ReflectionRow is not redeclared here.** Per the operator-locked Option A
at addendum 6.0.1.1, ``ReflectionRow`` is owned by
:mod:`app.cognitive.reflection`. The :class:`ReflectionSink` protocol
in :mod:`app.cognitive.learning.protocols` imports it from there.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Boundary — Amendment §C invariant #1.
# ---------------------------------------------------------------------------


class TenantLearningBoundary(BaseModel):
    """Structural precondition carried on every sink call.

    Per ``LEARNING_AND_TRAINING_DIRECTION.md`` §4 and Amendment §C
    invariant #1:

    > Operational data from one tenant does NOT enter another tenant's
    > learning loop. Ever.

    Every sink's ``write`` / ``record_run`` / ``assemble`` / ``submit``
    method takes a ``boundary`` parameter. The default implementation
    refuses any row whose ``tenant_id`` does not match the boundary's.
    """

    model_config = ConfigDict(frozen=True)

    tenant_id: str = Field(..., min_length=1, max_length=64)
    opted_in_at: datetime
    consent_provenance: str = Field(..., min_length=1, max_length=128)
    """Free-form identifier of where consent was captured (e.g.
    ``tenant_onboarding_v3``, ``test_fixture``, ``operator_override:<ticket_id>``)."""


# ---------------------------------------------------------------------------
# Plane #1 — Memory learning.
# ---------------------------------------------------------------------------


class MemoryLearningRow(BaseModel):
    """One memory-learning signal — a structural fact derived from
    interaction the memory system would benefit from remembering long
    term. Distinct from ``ReflectionRow`` (which is action-class
    introspective) and ``BehaviouralTelemetryRow`` (which is outcome
    instrumentation).
    """

    model_config = ConfigDict(frozen=True)

    row_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    user_id: str | None = Field(default=None, max_length=64)
    source: str = Field(..., max_length=64)
    content_pii_redacted: str = Field(..., max_length=8192)
    consent_provenance: str = Field(..., max_length=128)
    written_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemoryLearningRowRef(BaseModel):
    """Ref shape for :meth:`MemoryLearningSink.forget`."""

    model_config = ConfigDict(frozen=True)

    row_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)


# ---------------------------------------------------------------------------
# Plane #2 — Reflection (ReflectionRow imported from cognitive/reflection/).
# ---------------------------------------------------------------------------


class ReflectionRowRef(BaseModel):
    """Ref shape for :meth:`ReflectionSink.forget`. The full row lives
    in :mod:`app.cognitive.reflection` per Option A."""

    model_config = ConfigDict(frozen=True)

    retrieval_key: str = Field(..., min_length=1, max_length=128)
    tenant_id: str = Field(..., min_length=1, max_length=64)


# ---------------------------------------------------------------------------
# Plane #3 — Behavioural adaptation (TYPED-ONLY; no free-text variant
# per LEARNING_AND_TRAINING_DIRECTION §5 anti-pattern).
# ---------------------------------------------------------------------------


class AcceptanceSignal(str, Enum):
    """How a proposed action was received downstream."""

    AUTO_APPLIED = "auto_applied"
    HUMAN_ACCEPTED = "human_accepted"
    HUMAN_MODIFIED = "human_modified"
    HUMAN_REJECTED = "human_rejected"
    REVERTED = "reverted"
    PENDING = "pending"
    NOT_APPLICABLE = "not_applicable"


class BehaviouralTelemetryRow(BaseModel):
    """Per-action structural telemetry.

    Anti-pattern guard: this shape is **typed-only**. No free-text
    variant exists in the protocol surface. Phase 6.0.3 invariant
    locks this — adding a free-text variant requires a ROADMAP
    scope-amendment row.
    """

    model_config = ConfigDict(frozen=True)

    row_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    user_id: str | None = Field(default=None, max_length=64)

    action_class: str = Field(..., min_length=1, max_length=64)
    role: str = Field(..., min_length=1, max_length=64)
    """Producing role: planner / proposer / reviewer / tester / etc."""
    outcome: str = Field(..., min_length=1, max_length=32)
    """Per-role outcome bucket."""

    latency_ms: int = Field(..., ge=0)
    cost_attribution_ref: str | None = Field(default=None, max_length=128)
    """Pointer into the Phase 5.W cost ledger entry, when wired."""
    acceptance_signal: AcceptanceSignal = AcceptanceSignal.NOT_APPLICABLE
    reflection_row_ref: str | None = Field(default=None, max_length=128)
    """Optional pointer back to the reflection retrieval key."""

    observed_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class BehaviouralTelemetryRowRef(BaseModel):
    model_config = ConfigDict(frozen=True)

    row_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)


# ---------------------------------------------------------------------------
# Plane #4 — Retrieval feedback.
# ---------------------------------------------------------------------------


class RetrievalFeedbackRow(BaseModel):
    """Per-query feedback: what was retrieved, what was used, what was
    marked wrong. Feeds future reranker training and query-expansion
    learning."""

    model_config = ConfigDict(frozen=True)

    row_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    user_id: str | None = Field(default=None, max_length=64)

    query: str = Field(..., min_length=1, max_length=2048)
    retrieved_chunks: tuple[str, ...] = Field(default=())
    used_chunks: tuple[str, ...] = Field(default=())
    marked_wrong_chunks: tuple[str, ...] = Field(default=())
    helpful_signal: float | None = Field(default=None, ge=-1.0, le=1.0)
    """Optional caller-supplied helpfulness score in [-1, 1]."""

    observed_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class RetrievalFeedbackRowRef(BaseModel):
    model_config = ConfigDict(frozen=True)

    row_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)


# ---------------------------------------------------------------------------
# Plane #5 — Evaluation infrastructure hook.
# ---------------------------------------------------------------------------


class EvaluationRun(BaseModel):
    """One regression-eval execution.

    The ``local_vs_cloud_delta`` field is the **trajectory-tracking
    field** the operator-locked sovereign-native-intelligence direction
    relies on. Per ``SOVEREIGN_RUNTIME_DIRECTION.md`` and ROADMAP
    Clarification B, the platform progressively closes the gap between
    local-model competence and cloud-model baselines; this field is
    where that delta is recorded run-by-run so the trajectory is
    measurable.
    """

    model_config = ConfigDict(frozen=True)

    run_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)

    benchmark_id: str = Field(..., min_length=1, max_length=64)
    capability_under_test: str = Field(..., min_length=1, max_length=64)
    dataset_manifest_ref: str | None = Field(default=None, max_length=128)

    metric_results: dict[str, float] = Field(default_factory=dict)
    regression_against_baseline: float | None = Field(default=None)
    """Negative = regression; positive = improvement; None = no baseline."""

    local_vs_cloud_delta: float | None = Field(default=None)
    """Trajectory-tracking field. local_score - cloud_score, normalised."""

    started_at: datetime
    completed_at: datetime | None = None


# ---------------------------------------------------------------------------
# Plane #6 — Dataset governance.
# ---------------------------------------------------------------------------


class DatasetManifest(BaseModel):
    """Versioned source manifest for a training dataset.

    Required provenance fields:
    * ``tenant_provenance`` — which tenants the source rows belong to.
    * ``consent_provenance`` — how consent was obtained.
    * ``pii_gate_outcome`` — was the PII detector applied; outcome.

    :meth:`DatasetGovernanceGate.assemble` raises
    :class:`UngovernedDatasetAssembly` when any of these is empty.
    """

    model_config = ConfigDict(frozen=True)

    version: str = Field(..., min_length=1, max_length=32)
    name: str = Field(..., min_length=1, max_length=128)

    source_row_refs: tuple[str, ...] = Field(default=())
    tenant_provenance: tuple[str, ...] = Field(default=())
    """Tenant IDs whose rows contributed. Empty = invalid."""
    pii_gate_outcome: str = Field(default="", max_length=64)
    """Free-form outcome marker; e.g. ``passed_v2``, ``passed_v3_with_redactions``."""
    consent_provenance: str = Field(default="", max_length=128)
    retraining_eligibility: bool = Field(default=False)
    """Whether the dataset can be used for ongoing retraining as
    individual rows get forgotten (right-to-erasure)."""

    assembled_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class DatasetRef(BaseModel):
    model_config = ConfigDict(frozen=True)

    dataset_id: str = Field(..., min_length=1, max_length=64)
    manifest_version: str = Field(..., min_length=1, max_length=32)
    tenant_provenance: tuple[str, ...] = Field(default=())


# ---------------------------------------------------------------------------
# Plane #7 — Fine-tuning pipeline hook.
# ---------------------------------------------------------------------------


class FineTuningRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    request_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)

    base_model_family: str = Field(..., min_length=1, max_length=32)
    """e.g. ``llama``, ``qwen``, ``qwen_coder``, ``mistral``, ``youtab_1``."""
    base_model_variant: str = Field(..., min_length=1, max_length=64)
    dataset_ref: str = Field(..., min_length=1, max_length=64)
    """Pointer to a :class:`DatasetRef`. Must be tenant-isolated."""

    track: str = Field(..., max_length=32)
    """e.g. ``coding_intelligence``, ``voice_stt``, ``voice_tts``,
    ``retrieval_reranker``, ``approval_predictor``,
    ``per_tenant_adapter``, ``plc_specialized``."""

    requested_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class FineTuningJobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    REFUSED = "refused"
    CANCELLED = "cancelled"


class FineTuningJobRef(BaseModel):
    model_config = ConfigDict(frozen=True)

    job_id: str = Field(..., min_length=1, max_length=64)
    request_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    status: FineTuningJobStatus = FineTuningJobStatus.QUEUED


# ---------------------------------------------------------------------------
# Per-tenant adapter registry seam + continual learning checkpoints.
# ---------------------------------------------------------------------------


class TenantAdapterStatus(str, Enum):
    TRAINED = "trained"
    CANDIDATE = "candidate"
    PROMOTED = "promoted"
    RETIRED = "retired"


class TenantAdapter(BaseModel):
    """Per-tenant fine-tuned adapter registry entry.

    Stage 5 of the training plan (inference cluster) consumes this for
    multi-tenant serving. Phase 6.0.3 ships the shape so future fine-
    tuning phases have an auditable transition shape day-one.
    """

    model_config = ConfigDict(frozen=True)

    tenant_id: str = Field(..., min_length=1, max_length=64)
    adapter_id: str = Field(..., min_length=1, max_length=64)
    base_model_family: str = Field(..., min_length=1, max_length=32)
    base_model_variant: str = Field(..., min_length=1, max_length=64)
    adapter_weights_ref: str = Field(..., min_length=1, max_length=256)
    training_run_ref: str = Field(..., min_length=1, max_length=128)
    eval_run_refs: tuple[str, ...] = Field(default=())
    status: TenantAdapterStatus
    promoted_at: datetime | None = None


class ContinualLearningCheckpoint(BaseModel):
    """Auditable fine-tune transition.

    Day-one shape per Amendment §C requirement #3: every fine-tune
    transition has an audit shape that lands in the eval + adapter
    registry path. ``rollback_ref`` points to the previous adapter
    that this checkpoint replaces; an empty string means initial
    training.
    """

    model_config = ConfigDict(frozen=True)

    checkpoint_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)

    model_family: str = Field(..., min_length=1, max_length=32)
    model_variant: str = Field(..., min_length=1, max_length=64)
    dataset_manifest_hash: str = Field(..., min_length=1, max_length=128)
    eval_run_ref: str = Field(..., min_length=1, max_length=128)
    accepted_by_user_id: str | None = Field(default=None, max_length=64)
    rollback_ref: str = Field(default="", max_length=128)

    transitioned_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


# ---------------------------------------------------------------------------
# Specialized — PLC evaluation case shape.
# ---------------------------------------------------------------------------


class PLCEvaluationCase(BaseModel):
    """Specialized evaluation case for PLC / industrial-automation code.

    Per Amendment §A PLC framing: PLC is a specialized extension layer
    under general SE — this shape exists day-one so future PLC-specific
    learning + fine-tuning tracks have a defined evaluation surface,
    without elevating PLC to a parallel intelligence track.
    """

    model_config = ConfigDict(frozen=True)

    case_id: str = Field(..., min_length=1, max_length=64)
    plc_artifact_ref: str = Field(..., min_length=1, max_length=128)
    expected_behaviour: str = Field(..., min_length=1, max_length=2048)
    scan_cycle_outcome: str | None = Field(default=None, max_length=64)
    safety_constraint_violations: tuple[str, ...] = Field(default=())


__all__ = [
    "AcceptanceSignal",
    "BehaviouralTelemetryRow",
    "BehaviouralTelemetryRowRef",
    "ContinualLearningCheckpoint",
    "DatasetManifest",
    "DatasetRef",
    "EvaluationRun",
    "FineTuningJobRef",
    "FineTuningJobStatus",
    "FineTuningRequest",
    "MemoryLearningRow",
    "MemoryLearningRowRef",
    "PLCEvaluationCase",
    "ReflectionRowRef",
    "RetrievalFeedbackRow",
    "RetrievalFeedbackRowRef",
    "TenantAdapter",
    "TenantAdapterStatus",
    "TenantLearningBoundary",
]
