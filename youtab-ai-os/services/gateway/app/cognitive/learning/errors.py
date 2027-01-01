"""Errors raised under ``app.cognitive.learning``.

The full set is registered here so the substrate has one canonical
location for the 7-plane sink failure modes (per design doc §4.3).
"""
from __future__ import annotations

from app.cognitive.protocols.errors import CognitiveError


class CognitiveLearningError(CognitiveError):
    """Base for every error raised under ``app.cognitive.learning``."""

    error_code: str = "cognitive_learning_error"


class CrossTenantLearningLeak(CognitiveLearningError):
    """Raised when a sink write would mix tenant boundaries.

    Per Amendment §C invariant #1, every sink call carries a
    :class:`TenantLearningBoundary`. If the row's ``tenant_id`` does
    not match the boundary's ``tenant_id``, the write refuses with
    this exception. **Cannot be disabled** — the precondition is
    structural in :func:`_check_boundary`.
    """

    error_code: str = "cognitive_cross_tenant_learning_leak"
    http_status: int | None = 403

    def __init__(
        self,
        row_tenant_id: str,
        boundary_tenant_id: str,
        sink_kind: str,
    ) -> None:
        super().__init__(
            f"sink={sink_kind!r} refused row(tenant={row_tenant_id!r}) "
            f"with boundary(tenant={boundary_tenant_id!r})"
        )
        self.row_tenant_id = row_tenant_id
        self.boundary_tenant_id = boundary_tenant_id
        self.sink_kind = sink_kind


class UngovernedDatasetAssembly(CognitiveLearningError):
    """Raised when :meth:`DatasetGovernanceGate.assemble` is called
    with a manifest that lacks the required provenance fields.

    Required fields: ``tenant_provenance``, ``consent_provenance``,
    ``pii_gate_outcome``. Aggregations without these stamps cannot
    enter the training pipeline.
    """

    error_code: str = "cognitive_ungoverned_dataset_assembly"
    http_status: int | None = 422

    def __init__(self, missing_fields: tuple[str, ...]) -> None:
        super().__init__(
            f"dataset manifest missing required provenance fields: "
            f"{sorted(missing_fields)!r}"
        )
        self.missing_fields = tuple(sorted(missing_fields))


class MissingConsentProvenance(CognitiveLearningError):
    """Raised when a row enters the learning pipeline without a
    consent-provenance stamp. Distinct from
    :class:`UngovernedDatasetAssembly` because consent is per-row;
    governance is per-dataset.
    """

    error_code: str = "cognitive_missing_consent_provenance"
    http_status: int | None = 422


class PIIInLearningRow(CognitiveLearningError):
    """Raised when a row's free-text field still carries PII at sink
    write time. The sink refuses to persist un-redacted PII.

    Phase 6.0 ships the protocol-level refusal; real PII detection
    integration is wired in by callers via :mod:`app.memory.pii`.
    """

    error_code: str = "cognitive_pii_in_learning_row"
    http_status: int | None = 422


class FineTuningRefused(CognitiveLearningError):
    """Raised when :meth:`FineTuningPipelineHook.submit` refuses a
    request. Reasons (carried in ``.reason``) include:
    ``cross_tenant_dataset``, ``budget_exceeded``, ``insufficient_eval_run``,
    ``model_identity_unknown``, ``adapter_storage_unavailable``.
    """

    error_code: str = "cognitive_fine_tuning_refused"
    http_status: int | None = 409

    def __init__(self, reason: str, detail: str | None = None) -> None:
        super().__init__(f"fine-tuning refused: {reason}")
        self.reason = reason
        self.detail = detail


class EvaluationDriftRegression(CognitiveLearningError):
    """Raised when an :class:`EvaluationRun` exceeds the
    regression-against-baseline tolerance. Phase 8 wires the gating
    behaviour; Phase 6.0 ships the exception shape so callers can
    type-check against it.
    """

    error_code: str = "cognitive_evaluation_drift_regression"
    http_status: int | None = 409


class SinkUnavailable(CognitiveLearningError):
    """Raised when a sink is configured but its underlying backend is
    unavailable (DB down, vector store unreachable, etc.).

    Distinct from :class:`PIIInLearningRow` / :class:`UngovernedDatasetAssembly`
    which are *refusals* — this is a *transient unavailability*.
    """

    error_code: str = "cognitive_learning_sink_unavailable"
    http_status: int | None = 503


__all__ = [
    "CognitiveLearningError",
    "CrossTenantLearningLeak",
    "EvaluationDriftRegression",
    "FineTuningRefused",
    "MissingConsentProvenance",
    "PIIInLearningRow",
    "SinkUnavailable",
    "UngovernedDatasetAssembly",
]
