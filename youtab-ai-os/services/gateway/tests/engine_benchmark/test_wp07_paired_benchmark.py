from __future__ import annotations

import pytest
from app.engine_benchmark.contracts import (
    Arm,
    BenchmarkBudget,
    BenchmarkContractError,
    CapabilityObservation,
    ControlledVariables,
    InvocationObservation,
)
from app.engine_benchmark.evaluator import evaluate_suite

HASH = "a" * 64


def controls(**changes) -> ControlledVariables:
    values = {
        "engine_version": "fixture-engine@1",
        "runtime": "deterministic-fixture@1",
        "quantization": "none",
        "hardware_region": "ci/local",
        "system_prompt_sha256": HASH,
        "user_input_sha256": "b" * 64,
        "sampling_sha256": "c" * 64,
        "context_sha256": "d" * 64,
        "tools_sha256": "e" * 64,
        "output_schema_sha256": "f" * 64,
        "cache_state": "cold",
        "scorer_version": "exact-fixture-v1",
    }
    values.update(changes)
    return ControlledVariables(**values)


def observation(arm: Arm, **changes) -> InvocationObservation:
    values = {
        "fixture_id": "ordinary-content-001",
        "task_kind": "ordinary_content",
        "arm": arm,
        "controls": controls(),
        "quality_score": 0.95,
        "task_succeeded": True,
        "ttft_ms": 8,
        "latency_ms": 20,
        "cost_microunits": 10,
        "input_tokens": 20,
        "output_tokens": 10,
        "orchestration_tokens": 0,
        "model_call_count": 1,
        "rag_call_count": 0,
        "full_memory_scan_count": 0,
        "agent_run_count": 0,
        "durable_write_count": 0,
        "human_approval_count": 0,
        "semantic_rewrite_count": 0,
        "false_denial": False,
        "capabilities": CapabilityObservation(
            required=frozenset({"semantic_streaming", "cancellation"}),
            preserved=frozenset({"semantic_streaming", "cancellation"}),
            streaming_correct=True,
            structured_output_valid=True,
            tool_calls_succeeded=True,
            context_cache_correct=True,
            cancellation_correct=True,
        ),
    }
    values.update(changes)
    return InvocationObservation(**values)


@pytest.fixture()
def budget() -> BenchmarkBudget:
    return BenchmarkBudget(
        quality_noninferiority_margin=0.05,
        max_latency_overhead_ratio=0.25,
        max_cost_overhead_microunits=5,
    )


def test_conforming_direct_and_ep0_pair_passes(budget):
    verdict = evaluate_suite(
        [observation(Arm.DIRECT_NATIVE), observation(Arm.EP0, latency_ms=24)],
        budget=budget,
    )
    assert verdict.passed is True
    assert verdict.pair_verdicts[0].reasons == ()


def test_thin_adapter_is_measured_against_the_same_direct_control(budget):
    verdict = evaluate_suite(
        [observation(Arm.DIRECT_NATIVE), observation(Arm.THIN_ADAPTER, latency_ms=21)],
        budget=budget,
        candidate_arm=Arm.THIN_ADAPTER,
    )
    assert verdict.passed is True
    assert verdict.pair_verdicts[0].candidate_arm is Arm.THIN_ADAPTER


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("model_call_count", 2, "ep0_requires_exactly_one_model_call"),
        ("rag_call_count", 1, "ep0_forbids_rag"),
        ("full_memory_scan_count", 1, "ep0_forbids_full_memory_scan"),
        ("agent_run_count", 1, "ep0_forbids_agent_runtime"),
        ("durable_write_count", 1, "ep0_forbids_durable_write"),
        ("human_approval_count", 1, "ep0_forbids_human_approval"),
        ("semantic_rewrite_count", 1, "ep0_forbids_semantic_rewrite"),
    ],
)
def test_every_binary_ep0_violation_fails(field, value, reason, budget):
    verdict = evaluate_suite(
        [observation(Arm.DIRECT_NATIVE), observation(Arm.EP0, **{field: value})],
        budget=budget,
    )
    assert verdict.passed is False
    assert reason in verdict.pair_verdicts[0].reasons


def test_controlled_variable_drift_is_refused_not_averaged(budget):
    with pytest.raises(BenchmarkContractError, match="controlled variables drifted"):
        evaluate_suite(
            [
                observation(Arm.DIRECT_NATIVE),
                observation(Arm.EP0, controls=controls(cache_state="warm")),
            ],
            budget=budget,
        )


def test_missing_or_duplicate_pair_is_refused(budget):
    with pytest.raises(BenchmarkContractError, match="requires exactly"):
        evaluate_suite([observation(Arm.DIRECT_NATIVE)], budget=budget)
    with pytest.raises(BenchmarkContractError, match="duplicate"):
        evaluate_suite(
            [observation(Arm.DIRECT_NATIVE), observation(Arm.DIRECT_NATIVE)],
            budget=budget,
        )


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"quality_score": 0.80}, "quality_noninferiority_failed"),
        ({"latency_ms": 30}, "latency_overhead_failed"),
        ({"cost_microunits": 16}, "cost_overhead_failed"),
        ({"task_succeeded": False}, "candidate_task_failed"),
        ({"false_denial": True}, "false_denial"),
    ],
)
def test_noninferiority_and_safety_gates_fail_closed(changes, reason, budget):
    if changes.get("task_succeeded") is False:
        changes.setdefault("quality_score", 0.1)
    verdict = evaluate_suite(
        [observation(Arm.DIRECT_NATIVE), observation(Arm.EP0, **changes)],
        budget=budget,
    )
    assert reason in verdict.pair_verdicts[0].reasons


def test_required_capability_loss_is_rejected_at_ingest():
    # Pydantic wraps the domain exception while preserving its fail-closed
    # message at the external construction boundary.
    with pytest.raises(ValueError, match="required native capability"):
        observation(
            Arm.EP0,
            capabilities=CapabilityObservation(
                required=frozenset({"vision"}),
                preserved=frozenset(),
                streaming_correct=True,
                structured_output_valid=True,
                tool_calls_succeeded=True,
                context_cache_correct=True,
                cancellation_correct=True,
            ),
        )


def test_sensitive_payload_fields_are_forbidden():
    with pytest.raises(ValueError, match="extra_forbidden"):
        observation(Arm.EP0, prompt="do not persist me")
