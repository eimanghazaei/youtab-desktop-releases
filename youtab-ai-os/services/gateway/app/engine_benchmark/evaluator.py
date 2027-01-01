"""Fail-closed evaluation for the WP-07 paired benchmark."""

from __future__ import annotations

from collections.abc import Iterable

from app.engine_benchmark.contracts import (
    Arm,
    BenchmarkBudget,
    BenchmarkContractError,
    InvocationObservation,
    PairVerdict,
    SuiteVerdict,
)


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        raise BenchmarkContractError("benchmark suite has no latency observations")
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int((len(ordered) - 1) * percentile + 0.5)))
    return ordered[index]


def _ep0_reasons(observation: InvocationObservation) -> list[str]:
    if observation.arm is not Arm.EP0:
        return []
    reasons: list[str] = []
    exact_zero = {
        "second_semantic_model_call": max(0, observation.model_call_count - 1),
        "rag": observation.rag_call_count,
        "full_memory_scan": observation.full_memory_scan_count,
        "agent_runtime": observation.agent_run_count,
        "durable_write": observation.durable_write_count,
        "human_approval": observation.human_approval_count,
        "semantic_rewrite": observation.semantic_rewrite_count,
    }
    if observation.model_call_count != 1:
        reasons.append("ep0_requires_exactly_one_model_call")
    reasons.extend(f"ep0_forbids_{name}" for name, count in exact_zero.items() if count)
    return reasons


def evaluate_suite(
    observations: Iterable[InvocationObservation],
    *,
    budget: BenchmarkBudget,
    control_arm: Arm = Arm.DIRECT_NATIVE,
    candidate_arm: Arm = Arm.EP0,
) -> SuiteVerdict:
    """Compare exactly one control and candidate observation per fixture.

    ``paired_all_cases`` is intentionally stricter than a mean-only gate: each
    fixture must remain within the pre-registered quality margin. A large gain
    on easy cases cannot hide a capability loss on a hard one.
    """

    rows = tuple(observations)
    if not rows:
        raise BenchmarkContractError("benchmark suite is empty")
    grouped: dict[str, dict[Arm, InvocationObservation]] = {}
    for row in rows:
        arms = grouped.setdefault(row.fixture_id, {})
        if row.arm in arms:
            raise BenchmarkContractError(
                f"duplicate {row.arm.value} observation for {row.fixture_id}"
            )
        arms[row.arm] = row

    verdicts: list[PairVerdict] = []
    for fixture_id, arms in sorted(grouped.items()):
        if set(arms) != {control_arm, candidate_arm}:
            raise BenchmarkContractError(
                f"{fixture_id} requires exactly {control_arm.value} and {candidate_arm.value}"
            )
        control = arms[control_arm]
        candidate = arms[candidate_arm]
        if control.controls != candidate.controls:
            raise BenchmarkContractError(f"controlled variables drifted for {fixture_id}")

        reasons = _ep0_reasons(candidate)
        if candidate.quality_score + budget.quality_noninferiority_margin < control.quality_score:
            reasons.append("quality_noninferiority_failed")
        if control.latency_ms == 0:
            if candidate.latency_ms != 0:
                reasons.append("latency_overhead_failed")
        elif candidate.latency_ms > control.latency_ms * (1 + budget.max_latency_overhead_ratio):
            reasons.append("latency_overhead_failed")
        if (
            candidate.cost_microunits - control.cost_microunits
            > budget.max_cost_overhead_microunits
        ):
            reasons.append("cost_overhead_failed")
        if not candidate.task_succeeded:
            reasons.append("candidate_task_failed")
        if candidate.false_denial:
            reasons.append("false_denial")
        capability = candidate.capabilities
        for name, passed in (
            ("streaming", capability.streaming_correct),
            ("structured_output", capability.structured_output_valid),
            ("tool_calls", capability.tool_calls_succeeded),
            ("context_cache", capability.context_cache_correct),
            ("cancellation", capability.cancellation_correct),
        ):
            if not passed:
                reasons.append(f"{name}_conformance_failed")
        verdicts.append(
            PairVerdict(
                fixture_id=fixture_id,
                control_arm=control_arm,
                candidate_arm=candidate_arm,
                passed=not reasons,
                reasons=tuple(reasons),
            )
        )

    latencies = [row.latency_ms for row in rows]
    return SuiteVerdict(
        passed=all(verdict.passed for verdict in verdicts),
        pair_verdicts=tuple(verdicts),
        p50_latency_ms=_percentile(latencies, 0.50),
        p95_latency_ms=_percentile(latencies, 0.95),
        p99_latency_ms=_percentile(latencies, 0.99),
        total_cost_microunits=sum(row.cost_microunits for row in rows),
    )
