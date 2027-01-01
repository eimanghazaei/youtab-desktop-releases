"""Tests for the Amendment §C learning substrate.

Coverage matrix:

* All 7 sink defaults conform to their Protocol.
* :func:`_check_boundary` raises ``CrossTenantLearningLeak`` on mismatch.
* Every sink calls :func:`_check_boundary` structurally — property test
  asserts the precondition fires.
* :class:`DatasetGovernanceGate.assemble` raises
  ``UngovernedDatasetAssembly`` on missing provenance fields.
* :class:`DefaultFineTuningPipelineHook.submit` refuses with
  ``FineTuningRefused(reason="pipeline_not_wired")``.
* :class:`ReflectionRow` is imported from
  :mod:`app.cognitive.reflection` (Option A direction lock).
* :class:`EvaluationRun.local_vs_cloud_delta` field is present.
* :class:`BehaviouralTelemetryRow` is typed-only (no ``message`` /
  ``notes`` / free-text field).
* :class:`PLCEvaluationCase` is importable from day one.
* :class:`TenantAdapter` registry shape is importable.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from app.cognitive.contracts_test_helpers import assert_protocol_conforms
from app.cognitive.learning import (
    AcceptanceSignal,
    BehaviouralAdaptationSink,
    BehaviouralTelemetryRow,
    BehaviouralTelemetryRowRef,
    CrossTenantLearningLeak,
    DatasetGovernanceGate,
    DatasetManifest,
    DefaultBehaviouralAdaptationSink,
    DefaultDatasetGovernanceGate,
    DefaultEvaluationHarnessHook,
    DefaultFineTuningPipelineHook,
    DefaultMemoryLearningSink,
    DefaultReflectionSink,
    DefaultRetrievalFeedbackSink,
    EvaluationHarnessHook,
    EvaluationRun,
    FineTuningPipelineHook,
    FineTuningRefused,
    FineTuningRequest,
    MemoryLearningRow,
    MemoryLearningRowRef,
    MemoryLearningSink,
    PLCEvaluationCase,
    ReflectionRowRef,
    ReflectionSink,
    RetrievalFeedbackRow,
    RetrievalFeedbackRowRef,
    RetrievalFeedbackSink,
    TenantAdapter,
    TenantAdapterStatus,
    TenantLearningBoundary,
    UngovernedDatasetAssembly,
)
from app.cognitive.learning.protocols import (
    _check_boundary,
    all_default_sinks,
)

# ---------------------------------------------------------------------------
# Fixtures.
# ---------------------------------------------------------------------------


def _boundary(tenant_id: str = "tenant_a") -> TenantLearningBoundary:
    return TenantLearningBoundary(
        tenant_id=tenant_id,
        opted_in_at=datetime.now(UTC),
        consent_provenance="test_fixture",
    )


def _memory_row(tenant_id: str = "tenant_a") -> MemoryLearningRow:
    return MemoryLearningRow(
        row_id="m_1",
        tenant_id=tenant_id,
        source="chat_turn",
        content_pii_redacted="hello world",
        consent_provenance="test_fixture",
    )


def _behavioural_row(tenant_id: str = "tenant_a") -> BehaviouralTelemetryRow:
    return BehaviouralTelemetryRow(
        row_id="b_1",
        tenant_id=tenant_id,
        action_class="code_edit",
        role="proposer",
        outcome="success",
        latency_ms=42,
    )


def _retrieval_row(tenant_id: str = "tenant_a") -> RetrievalFeedbackRow:
    return RetrievalFeedbackRow(
        row_id="r_1",
        tenant_id=tenant_id,
        query="how do we route SMS in NL?",
    )


def _eval_run(tenant_id: str = "tenant_a") -> EvaluationRun:
    now = datetime.now(UTC)
    return EvaluationRun(
        run_id="run_1",
        tenant_id=tenant_id,
        benchmark_id="bench_swe_v1",
        capability_under_test="code_proposer",
        started_at=now,
    )


def _ft_request(tenant_id: str = "tenant_a") -> FineTuningRequest:
    return FineTuningRequest(
        request_id="ft_1",
        tenant_id=tenant_id,
        base_model_family="qwen_coder",
        base_model_variant="qwen_coder_7b",
        dataset_ref="ds_1",
        track="coding_intelligence",
    )


# ---------------------------------------------------------------------------
# Protocol conformance — all 7 defaults conform to their Protocol.
# ---------------------------------------------------------------------------


def test_memory_learning_sink_conforms():
    assert_protocol_conforms(DefaultMemoryLearningSink(), MemoryLearningSink)


def test_reflection_sink_conforms():
    assert_protocol_conforms(DefaultReflectionSink(), ReflectionSink)


def test_behavioural_adaptation_sink_conforms():
    assert_protocol_conforms(DefaultBehaviouralAdaptationSink(), BehaviouralAdaptationSink)


def test_retrieval_feedback_sink_conforms():
    assert_protocol_conforms(DefaultRetrievalFeedbackSink(), RetrievalFeedbackSink)


def test_evaluation_harness_hook_conforms():
    assert_protocol_conforms(DefaultEvaluationHarnessHook(), EvaluationHarnessHook)


def test_dataset_governance_gate_conforms():
    assert_protocol_conforms(DefaultDatasetGovernanceGate(), DatasetGovernanceGate)


def test_fine_tuning_pipeline_hook_conforms():
    assert_protocol_conforms(DefaultFineTuningPipelineHook(), FineTuningPipelineHook)


# ---------------------------------------------------------------------------
# Amendment §C invariant #1 — TenantLearningBoundary precondition.
# ---------------------------------------------------------------------------


def test_check_boundary_passes_on_match():
    _check_boundary("tenant_a", _boundary("tenant_a"), "test")  # no raise


def test_check_boundary_raises_on_mismatch():
    with pytest.raises(CrossTenantLearningLeak) as exc:
        _check_boundary("tenant_b", _boundary("tenant_a"), "test_sink")
    assert exc.value.error_code == "cognitive_cross_tenant_learning_leak"
    assert exc.value.row_tenant_id == "tenant_b"
    assert exc.value.boundary_tenant_id == "tenant_a"
    assert exc.value.sink_kind == "test_sink"
    assert exc.value.http_status == 403


def test_every_sink_refuses_cross_tenant_row():
    """Property test: each sink default refuses a cross-tenant row."""
    boundary = _boundary("tenant_a")

    pairs = [
        (DefaultMemoryLearningSink(), _memory_row("tenant_b")),
        (DefaultBehaviouralAdaptationSink(), _behavioural_row("tenant_b")),
        (DefaultRetrievalFeedbackSink(), _retrieval_row("tenant_b")),
        (DefaultEvaluationHarnessHook(), _eval_run("tenant_b")),
    ]
    for sink, row in pairs:
        with pytest.raises(CrossTenantLearningLeak) as exc:
            if isinstance(row, EvaluationRun):
                sink.record_run(row, boundary)
            else:
                sink.write(row, boundary)
        assert exc.value.sink_kind == sink.sink_kind

    # Fine-tuning has a slightly different shape; refusal happens before
    # the pipeline-not-wired refusal is raised.
    with pytest.raises(CrossTenantLearningLeak):
        DefaultFineTuningPipelineHook().submit(_ft_request("tenant_b"), boundary)


@pytest.mark.asyncio
async def test_reflection_sink_refuses_cross_tenant_row():
    """ReflectionSink takes a ReflectionRow whose tenant must match the
    boundary. Imported from the reflection sibling per Option A."""
    from app.cognitive.reflection import ReflectionOutcome, ReflectionRow

    boundary = _boundary("tenant_a")
    row = ReflectionRow(
        tenant_id="tenant_b",
        action_class="code_edit",
        outcome=ReflectionOutcome.SUCCESS,
        would_repeat=True,
    )
    with pytest.raises(CrossTenantLearningLeak):
        await DefaultReflectionSink().write(row, boundary)


@pytest.mark.asyncio
async def test_default_reflection_sink_noop_returns_no_persistence_receipt():
    """A disabled sink must not manufacture a key for a write it skipped."""
    from app.cognitive.reflection import ReflectionOutcome, ReflectionRow

    boundary = _boundary("tenant_a")
    row = ReflectionRow(
        tenant_id="tenant_a",
        action_class="code_edit",
        outcome=ReflectionOutcome.SUCCESS,
        would_repeat=True,
    )

    receipt = await DefaultReflectionSink().write(row, boundary)

    assert receipt is None


# ---------------------------------------------------------------------------
# Amendment §C invariant #4 — DatasetGovernanceGate manifest provenance.
# ---------------------------------------------------------------------------


def test_assemble_refuses_missing_provenance():
    gate = DefaultDatasetGovernanceGate()
    boundary = _boundary("tenant_a")
    manifest = DatasetManifest(
        version="v1",
        name="empty",
        # all provenance fields empty
    )
    with pytest.raises(UngovernedDatasetAssembly) as exc:
        gate.assemble(manifest, boundary)
    assert "tenant_provenance" in exc.value.missing_fields
    assert "pii_gate_outcome" in exc.value.missing_fields
    assert "consent_provenance" in exc.value.missing_fields


def test_assemble_refuses_partial_provenance():
    gate = DefaultDatasetGovernanceGate()
    boundary = _boundary("tenant_a")
    manifest = DatasetManifest(
        version="v1",
        name="partial",
        tenant_provenance=("tenant_a",),
        # missing pii_gate_outcome + consent_provenance
    )
    with pytest.raises(UngovernedDatasetAssembly) as exc:
        gate.assemble(manifest, boundary)
    assert "pii_gate_outcome" in exc.value.missing_fields
    assert "consent_provenance" in exc.value.missing_fields
    assert "tenant_provenance" not in exc.value.missing_fields


def test_assemble_refuses_cross_tenant_manifest():
    """Even with all provenance fields populated, a manifest whose
    tenant_provenance contains a tenant other than the boundary's
    must raise CrossTenantLearningLeak."""
    gate = DefaultDatasetGovernanceGate()
    boundary = _boundary("tenant_a")
    manifest = DatasetManifest(
        version="v1",
        name="leaky",
        tenant_provenance=("tenant_a", "tenant_b"),
        pii_gate_outcome="passed_v2",
        consent_provenance="onboarding_v3",
    )
    with pytest.raises(CrossTenantLearningLeak):
        gate.assemble(manifest, boundary)


def test_assemble_succeeds_with_full_provenance():
    gate = DefaultDatasetGovernanceGate()
    boundary = _boundary("tenant_a")
    manifest = DatasetManifest(
        version="v1",
        name="good",
        tenant_provenance=("tenant_a",),
        pii_gate_outcome="passed_v2",
        consent_provenance="onboarding_v3",
    )
    ref = gate.assemble(manifest, boundary)
    assert ref.dataset_id.startswith("noop:v1:good")
    assert ref.manifest_version == "v1"


# ---------------------------------------------------------------------------
# Fine-tuning hook default — refuses at Phase 6.0.3.
# ---------------------------------------------------------------------------


def test_fine_tuning_default_refuses():
    hook = DefaultFineTuningPipelineHook()
    boundary = _boundary("tenant_a")
    with pytest.raises(FineTuningRefused) as exc:
        hook.submit(_ft_request("tenant_a"), boundary)
    assert exc.value.reason == "pipeline_not_wired"


# ---------------------------------------------------------------------------
# ReflectionRow ownership — Option A direction lock.
# ---------------------------------------------------------------------------


def test_reflection_row_imported_from_reflection_sibling():
    """Per addendum 6.0.1.1 Option A, ReflectionRow is owned by
    cognitive.reflection, NOT by cognitive.learning. learning imports
    it for the ReflectionSink protocol."""
    # Importing from learning must NOT re-export ReflectionRow.
    from app.cognitive import learning as learning_module
    from app.cognitive.reflection import ReflectionRow as RowFromReflection

    assert not hasattr(learning_module, "ReflectionRow"), (
        "ReflectionRow must not be exported from cognitive.learning — "
        "it is owned by cognitive.reflection per Option A."
    )

    # Reflection sibling owns it.
    row = RowFromReflection(
        tenant_id="tenant_a",
        action_class="code_edit",
        outcome=__import__(
            "app.cognitive.reflection", fromlist=["ReflectionOutcome"]
        ).ReflectionOutcome.SUCCESS,
        would_repeat=True,
    )
    assert row.tenant_id == "tenant_a"


# ---------------------------------------------------------------------------
# Day-one shapes for the long-term direction.
# ---------------------------------------------------------------------------


def test_evaluation_run_carries_local_vs_cloud_delta():
    """Trajectory-tracking field — operator-locked at addendum 6.0.0.2."""
    run = EvaluationRun(
        run_id="r_1",
        tenant_id="tenant_a",
        benchmark_id="bench",
        capability_under_test="code_proposer",
        started_at=datetime.now(UTC),
        local_vs_cloud_delta=-0.12,
    )
    assert run.local_vs_cloud_delta == pytest.approx(-0.12)


def test_behavioural_telemetry_row_is_typed_only():
    """Amendment §C invariant #2: typed-only. No free-text variant in
    the protocol surface. Test asserts there is no ``message`` or
    ``notes`` field on the row."""
    row = _behavioural_row()
    assert not hasattr(row, "message")
    assert not hasattr(row, "notes")
    assert not hasattr(row, "free_text")


def test_acceptance_signal_enum():
    """Acceptance signal is an enum, not a free-text field."""
    row = BehaviouralTelemetryRow(
        row_id="b_1",
        tenant_id="tenant_a",
        action_class="code_edit",
        role="proposer",
        outcome="accepted",
        latency_ms=10,
        acceptance_signal=AcceptanceSignal.HUMAN_ACCEPTED,
    )
    assert row.acceptance_signal == AcceptanceSignal.HUMAN_ACCEPTED


def test_plc_evaluation_case_present_day_one():
    """Amendment §A PLC framing: PLCEvaluationCase shape is declared
    day-one so future PLC-specific learning has a defined eval
    surface, without elevating PLC to a parallel track."""
    case = PLCEvaluationCase(
        case_id="plc_1",
        plc_artifact_ref="ladder_logic_v1.xml",
        expected_behaviour="motor_starts_after_safety_chain_closes",
    )
    assert case.case_id == "plc_1"


def test_tenant_adapter_registry_shape():
    """Stage 5 inference-cluster ready: TenantAdapter shape exists
    day-one so future fine-tuning phases land into an auditable
    registry."""
    adapter = TenantAdapter(
        tenant_id="tenant_a",
        adapter_id="adapter_1",
        base_model_family="qwen_coder",
        base_model_variant="qwen_coder_7b",
        adapter_weights_ref="s3://adapters/...",
        training_run_ref="ft_job_1",
        status=TenantAdapterStatus.CANDIDATE,
    )
    assert adapter.status == TenantAdapterStatus.CANDIDATE


# ---------------------------------------------------------------------------
# Right-to-erasure carry-through — every sink has forget().
# ---------------------------------------------------------------------------


def test_every_sink_has_forget():
    sinks = all_default_sinks()
    forget_names = {
        "memory_learning": "forget",
        "reflection": "forget",
        "behavioural_adaptation": "forget",
        "retrieval_feedback": "forget",
        "evaluation_harness": "forget",
        "dataset_governance": "forget_row_contribution",
        "fine_tuning_pipeline": None,  # job status, not forget
    }
    for kind, sink in sinks.items():
        expected_attr = forget_names.get(kind)
        if expected_attr is None:
            continue
        assert hasattr(
            sink, expected_attr
        ), f"sink {kind!r} missing right-to-erasure method {expected_attr!r}"


def test_forget_is_no_op_at_phase_6_0_3():
    """Default forget() must not raise — the right-to-erasure surface
    exists structurally; downstream sinks implement the real cascade."""
    DefaultMemoryLearningSink().forget(MemoryLearningRowRef(row_id="m_1", tenant_id="tenant_a"))
    DefaultReflectionSink().forget(ReflectionRowRef(retrieval_key="k_1", tenant_id="tenant_a"))
    DefaultBehaviouralAdaptationSink().forget(
        BehaviouralTelemetryRowRef(row_id="b_1", tenant_id="tenant_a")
    )
    DefaultRetrievalFeedbackSink().forget(
        RetrievalFeedbackRowRef(row_id="r_1", tenant_id="tenant_a")
    )
    DefaultEvaluationHarnessHook().forget("run_1")
    DefaultDatasetGovernanceGate().forget_row_contribution("any_ref")


# ---------------------------------------------------------------------------
# Sample rate floor — Amendment §C readiness.
# ---------------------------------------------------------------------------


def test_all_writeable_sinks_default_sample_rate_zero():
    """Phase 6.0.3 defaults must keep sample_rate=0.0 so production
    behaviour does not change on deploy. Phase B operator enablement
    is the only path that turns rates up."""
    writeable_sinks = [
        DefaultMemoryLearningSink(),
        DefaultReflectionSink(),
        DefaultBehaviouralAdaptationSink(),
        DefaultRetrievalFeedbackSink(),
    ]
    for sink in writeable_sinks:
        assert sink.sample_rate == 0.0, (
            f"sink {sink.sink_kind!r} sample_rate must default to 0.0; " f"got {sink.sample_rate}"
        )


# ---------------------------------------------------------------------------
# TenantLearningBoundary shape — required fields and frozen.
# ---------------------------------------------------------------------------


def test_boundary_frozen():
    b = _boundary()
    with pytest.raises(Exception):
        b.tenant_id = "mutated"


def test_boundary_requires_consent_provenance():
    with pytest.raises(Exception):
        TenantLearningBoundary(
            tenant_id="tenant_a",
            opted_in_at=datetime.now(UTC),
            # consent_provenance missing
        )


def test_boundary_requires_tenant_id():
    with pytest.raises(Exception):
        TenantLearningBoundary(
            tenant_id="",  # empty
            opted_in_at=datetime.now(UTC),
            consent_provenance="onboarding",
        )
