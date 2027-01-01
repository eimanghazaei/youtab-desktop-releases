"""Seven sink protocols + their no-op defaults — the load-bearing
Amendment §C surface.

Every sink:

1. Carries the :class:`TenantLearningBoundary` precondition on every
   write call.
2. Calls :func:`_check_boundary` structurally inside its default
   implementation — bypass requires modifying the default class, not
   the caller.
3. Exposes a :meth:`forget` op for right-to-erasure carry-through.
4. Has a ``sample_rate`` field defaulting to ``0.0`` (no-op) so
   Phase B / C activation is operator-controlled.

The defaults are no-ops at Phase 6.0.3 (the runtime sink that actually
persists rows lives downstream — Phase 6.4 for the cognitive loop's
write paths, Phase 8 for the evaluation harness, Phase 6.x for the
fine-tuning pipeline). The protocol surface is the stability guarantee.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:  # imported lazily at runtime by the defaults
    from app.cognitive.reflection.models import (
        ReflectionRetrievalKey,
        ReflectionRow,
    )

from app.cognitive.learning.errors import (
    CrossTenantLearningLeak,
    UngovernedDatasetAssembly,
)
from app.cognitive.learning.models import (
    BehaviouralTelemetryRow,
    BehaviouralTelemetryRowRef,
    DatasetManifest,
    DatasetRef,
    EvaluationRun,
    FineTuningJobRef,
    FineTuningJobStatus,
    FineTuningRequest,
    MemoryLearningRow,
    MemoryLearningRowRef,
    ReflectionRowRef,
    RetrievalFeedbackRow,
    RetrievalFeedbackRowRef,
    TenantLearningBoundary,
)

# ---------------------------------------------------------------------------
# Structural tenant-boundary precondition — Amendment §C invariant #1.
# ---------------------------------------------------------------------------


def _check_boundary(
    row_tenant_id: str,
    boundary: TenantLearningBoundary,
    sink_kind: str,
) -> None:
    """Refuse rows whose ``tenant_id`` does not match the boundary's.

    Called inside every default sink's write method. Cannot be
    disabled — bypassing this function requires modifying the default
    sink class, not the caller. Property tests verify that every
    default sink invokes it.
    """
    if row_tenant_id != boundary.tenant_id:
        raise CrossTenantLearningLeak(
            row_tenant_id=row_tenant_id,
            boundary_tenant_id=boundary.tenant_id,
            sink_kind=sink_kind,
        )


def _required_provenance_fields() -> tuple[str, ...]:
    """Names of the provenance fields a :class:`DatasetManifest` must
    populate before :meth:`DatasetGovernanceGate.assemble` succeeds."""
    return ("tenant_provenance", "pii_gate_outcome", "consent_provenance")


def _missing_provenance(manifest: DatasetManifest) -> tuple[str, ...]:
    missing: list[str] = []
    if not manifest.tenant_provenance:
        missing.append("tenant_provenance")
    if not manifest.pii_gate_outcome:
        missing.append("pii_gate_outcome")
    if not manifest.consent_provenance:
        missing.append("consent_provenance")
    return tuple(missing)


# ---------------------------------------------------------------------------
# Plane #1 — MemoryLearningSink.
# ---------------------------------------------------------------------------


class MemoryLearningSink(Protocol):
    sink_kind: str
    sample_rate: float

    async def write(
        self,
        row: MemoryLearningRow,
        boundary: TenantLearningBoundary,
    ) -> None: ...

    def forget(self, row_ref: MemoryLearningRowRef) -> None: ...


class DefaultMemoryLearningSink:
    """No-op default. sample_rate=0.0 — no rows actually persist
    until a downstream phase replaces the default."""

    sink_kind: str = "memory_learning"
    sample_rate: float = 0.0

    def write(
        self,
        row: MemoryLearningRow,
        boundary: TenantLearningBoundary,
    ) -> None:
        _check_boundary(row.tenant_id, boundary, self.sink_kind)
        # no-op: the default sink does not persist.

    def forget(self, row_ref: MemoryLearningRowRef) -> None:
        # no-op: right-to-erasure carry-through is a downstream concern
        # when a real sink lands.
        return


# ---------------------------------------------------------------------------
# Plane #2 — ReflectionSink (imports ReflectionRow from reflection sibling).
# ---------------------------------------------------------------------------


class ReflectionSink(Protocol):
    """Sink that consumes :class:`ReflectionRow` produced by
    :mod:`app.cognitive.reflection`.

    Per Option A (addendum 6.0.1.1), the row is imported from the
    reflection sibling. This sink's ``write`` returns a
    :class:`ReflectionRetrievalKey` only when persistence occurred, so future
    similar actions can surface the row in their context. ``None`` is the
    truthful receipt for a configured no-op.
    """

    sink_kind: str
    sample_rate: float

    def write(
        self,
        row: ReflectionRow,
        boundary: TenantLearningBoundary,
    ) -> ReflectionRetrievalKey | None: ...

    def forget(self, row_ref: ReflectionRowRef) -> None: ...


class DefaultReflectionSink:
    """No-op default. Delegates to the reflection sibling's default
    writer for the actual MemoryBus delegation, but only after the
    tenant-boundary precondition check."""

    sink_kind: str = "reflection"
    sample_rate: float = 0.0

    async def write(self, row, boundary):  # types resolved at call site
        _check_boundary(row.tenant_id, boundary, self.sink_kind)
        if self.sample_rate <= 0.0:
            # No-op default at Phase 6.0.3. A retrieval key is evidence of a
            # durable write, so manufacturing one here would turn deliberate
            # non-persistence into fake success.
            return None
        # When a downstream phase turns sample_rate up, the real write
        # delegates to the reflection sibling's writer.
        from app.cognitive.protocols.tenant_scope import TenantScope
        from app.cognitive.reflection.protocols import DefaultReflectionWriter

        writer = DefaultReflectionWriter()
        scope = TenantScope(tenant_id=boundary.tenant_id)
        return await writer.write(row, scope)

    def forget(self, row_ref: ReflectionRowRef) -> None:
        return


# ---------------------------------------------------------------------------
# Plane #3 — BehaviouralAdaptationSink.
# ---------------------------------------------------------------------------


class BehaviouralAdaptationSink(Protocol):
    sink_kind: str
    sample_rate: float

    def write(
        self,
        row: BehaviouralTelemetryRow,
        boundary: TenantLearningBoundary,
    ) -> None: ...

    def forget(self, row_ref: BehaviouralTelemetryRowRef) -> None: ...


class DefaultBehaviouralAdaptationSink:
    sink_kind: str = "behavioural_adaptation"
    sample_rate: float = 0.0

    def write(
        self,
        row: BehaviouralTelemetryRow,
        boundary: TenantLearningBoundary,
    ) -> None:
        _check_boundary(row.tenant_id, boundary, self.sink_kind)

    def forget(self, row_ref: BehaviouralTelemetryRowRef) -> None:
        return


# ---------------------------------------------------------------------------
# Plane #4 — RetrievalFeedbackSink.
# ---------------------------------------------------------------------------


class RetrievalFeedbackSink(Protocol):
    sink_kind: str
    sample_rate: float

    def write(
        self,
        row: RetrievalFeedbackRow,
        boundary: TenantLearningBoundary,
    ) -> None: ...

    def forget(self, row_ref: RetrievalFeedbackRowRef) -> None: ...


class DefaultRetrievalFeedbackSink:
    sink_kind: str = "retrieval_feedback"
    sample_rate: float = 0.0

    def write(
        self,
        row: RetrievalFeedbackRow,
        boundary: TenantLearningBoundary,
    ) -> None:
        _check_boundary(row.tenant_id, boundary, self.sink_kind)

    def forget(self, row_ref: RetrievalFeedbackRowRef) -> None:
        return


# ---------------------------------------------------------------------------
# Plane #5 — EvaluationHarnessHook.
# ---------------------------------------------------------------------------


class EvaluationHarnessHook(Protocol):
    sink_kind: str

    def record_run(
        self,
        run: EvaluationRun,
        boundary: TenantLearningBoundary,
    ) -> None: ...

    def forget(self, run_id: str) -> None: ...


class DefaultEvaluationHarnessHook:
    """No-op default. Phase 8 (evaluation infrastructure) wires the
    real harness; this default is the stable protocol surface."""

    sink_kind: str = "evaluation_harness"

    def record_run(
        self,
        run: EvaluationRun,
        boundary: TenantLearningBoundary,
    ) -> None:
        _check_boundary(run.tenant_id, boundary, self.sink_kind)

    def forget(self, run_id: str) -> None:
        return


# ---------------------------------------------------------------------------
# Plane #6 — DatasetGovernanceGate.
# ---------------------------------------------------------------------------


class DatasetGovernanceGate(Protocol):
    """Per Amendment §C invariant #4: assemble() refuses manifests
    missing required provenance fields."""

    sink_kind: str

    def assemble(
        self,
        manifest: DatasetManifest,
        boundary: TenantLearningBoundary,
    ) -> DatasetRef: ...

    def forget_row_contribution(self, row_ref: Any) -> None: ...


class DefaultDatasetGovernanceGate:
    sink_kind: str = "dataset_governance"

    def assemble(
        self,
        manifest: DatasetManifest,
        boundary: TenantLearningBoundary,
    ) -> DatasetRef:
        # The dataset can span tenants only when the boundary itself
        # authorises it. The default boundary is a single tenant; any
        # tenant in tenant_provenance that does not match raises.
        missing = _missing_provenance(manifest)
        if missing:
            raise UngovernedDatasetAssembly(missing_fields=missing)
        for t in manifest.tenant_provenance:
            if t != boundary.tenant_id:
                raise CrossTenantLearningLeak(
                    row_tenant_id=t,
                    boundary_tenant_id=boundary.tenant_id,
                    sink_kind=self.sink_kind,
                )
        # No-op default: produce a DatasetRef and return it.
        return DatasetRef(
            dataset_id=f"noop:{manifest.version}:{manifest.name}",
            manifest_version=manifest.version,
            tenant_provenance=manifest.tenant_provenance,
        )

    def forget_row_contribution(self, row_ref: Any) -> None:
        # Real implementation: log the request so the retrain pipeline
        # gates on it. Default is no-op.
        return


# ---------------------------------------------------------------------------
# Plane #7 — FineTuningPipelineHook.
# ---------------------------------------------------------------------------


class FineTuningPipelineHook(Protocol):
    sink_kind: str

    def submit(
        self,
        request: FineTuningRequest,
        boundary: TenantLearningBoundary,
    ) -> FineTuningJobRef: ...

    def status(self, job_ref: FineTuningJobRef) -> FineTuningJobStatus: ...


class DefaultFineTuningPipelineHook:
    """No-op default — refuses all submissions until a downstream
    phase wires the real pipeline. Refusal carries
    ``reason="pipeline_not_wired"`` so callers can distinguish from
    runtime refusals when the real pipeline is in place."""

    sink_kind: str = "fine_tuning_pipeline"

    def submit(
        self,
        request: FineTuningRequest,
        boundary: TenantLearningBoundary,
    ) -> FineTuningJobRef:
        from app.cognitive.learning.errors import FineTuningRefused

        _check_boundary(request.tenant_id, boundary, self.sink_kind)
        # Phase 6.0.3 default refuses; downstream replaces with a real
        # submitter.
        raise FineTuningRefused(
            reason="pipeline_not_wired",
            detail=(
                "DefaultFineTuningPipelineHook refuses submissions; "
                "Stage 2 of the training plan wires the real pipeline."
            ),
        )

    def status(self, job_ref: FineTuningJobRef) -> FineTuningJobStatus:
        return FineTuningJobStatus.REFUSED


# ---------------------------------------------------------------------------
# Sink registry — for property tests + future operator-level
# enable/disable controls.
# ---------------------------------------------------------------------------


def all_default_sinks() -> dict[str, Any]:
    """Map of sink_kind → default instance. Used by the property tests
    to assert structural properties across all sinks."""
    return {
        "memory_learning": DefaultMemoryLearningSink(),
        "reflection": DefaultReflectionSink(),
        "behavioural_adaptation": DefaultBehaviouralAdaptationSink(),
        "retrieval_feedback": DefaultRetrievalFeedbackSink(),
        "evaluation_harness": DefaultEvaluationHarnessHook(),
        "dataset_governance": DefaultDatasetGovernanceGate(),
        "fine_tuning_pipeline": DefaultFineTuningPipelineHook(),
    }


__all__ = [
    "BehaviouralAdaptationSink",
    "DatasetGovernanceGate",
    "DefaultBehaviouralAdaptationSink",
    "DefaultDatasetGovernanceGate",
    "DefaultEvaluationHarnessHook",
    "DefaultFineTuningPipelineHook",
    "DefaultMemoryLearningSink",
    "DefaultReflectionSink",
    "DefaultRetrievalFeedbackSink",
    "EvaluationHarnessHook",
    "FineTuningPipelineHook",
    "MemoryLearningSink",
    "ReflectionSink",
    "RetrievalFeedbackSink",
    "all_default_sinks",
]
