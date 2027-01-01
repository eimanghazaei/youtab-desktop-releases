"""Deterministic, fail-closed WP-09 Engine policy evaluation."""

from __future__ import annotations

from collections.abc import Iterable

from .contracts import (
    EngineCandidate,
    EvaluatedRouteRequest,
    EvaluatedRouteResult,
    RequiredCapabilities,
    RouterRefusalError,
)


def _preserves(candidate: EngineCandidate, required: RequiredCapabilities) -> bool:
    boolean_capabilities = (
        "structured_output",
        "tool_calling",
        "function_calling",
        "native_state",
        "prompt_cache",
        "semantic_streaming",
        "cancellation",
        "retry",
        "usage_accounting",
    )
    return (
        candidate.context_window >= required.min_context_window
        and required.modalities.issubset(candidate.modalities)
        and required.native_extensions.issubset(candidate.native_extensions)
        and all(
            not getattr(required, name) or getattr(candidate, name) for name in boolean_capabilities
        )
    )


def _eligible(
    candidate: EngineCandidate,
    request: EvaluatedRouteRequest,
    *,
    policy_id: str,
    policy_epoch: int,
) -> bool:
    policy = request.policy
    evidence = candidate.evaluation
    return (
        candidate.policy_admitted
        and candidate.admission_policy_id == policy_id
        and candidate.admission_policy_epoch == policy_epoch
        and candidate.enabled
        and request.tenant_id in candidate.tenant_ids
        and candidate.deployment_mode in policy.permitted_deployment_modes
        and request.execution_region in policy.permitted_regions
        and request.execution_region in candidate.regions
        and (policy.allow_data_egress or not candidate.data_egress)
        and evidence.evaluated_at <= request.evaluated_at < evidence.valid_until
        and evidence.quality_score >= policy.min_quality_score
        and evidence.p95_latency_ms <= policy.max_p95_latency_ms
        and evidence.cost_microunits <= policy.max_cost_microunits
        and evidence.availability_ppm >= policy.min_availability_ppm
        and _preserves(candidate, request.required)
    )


def select_engine(
    request: EvaluatedRouteRequest,
    candidates: Iterable[EngineCandidate],
) -> EvaluatedRouteResult:
    """Select by measured fitness; provider identity never contributes to quality.

    The iterable is bounded before evaluation to prevent untrusted Registry data
    from turning one request into unbounded work. No eligible candidate is a
    refusal, never a false-success result or an implicit downgrade.
    """

    bounded: list[EngineCandidate] = []
    engine_ids: set[str] = set()
    for candidate in candidates:
        if len(bounded) >= request.policy.max_candidates:
            raise RouterRefusalError("candidate_limit_exceeded")
        if candidate.engine_id in engine_ids:
            raise RouterRefusalError("duplicate_engine_candidate")
        engine_ids.add(candidate.engine_id)
        bounded.append(candidate)
    if not bounded:
        raise RouterRefusalError("candidate_set_empty")
    by_id = {candidate.engine_id: candidate for candidate in bounded}
    if request.previous_engine_id is not None and request.previous_engine_id not in by_id:
        raise RouterRefusalError("previous_engine_unknown")

    eligible = [
        candidate
        for candidate in bounded
        if candidate.engine_id in request.policy.admitted_engine_ids
        and candidate.rollback_target is not None
        and _eligible(
            candidate,
            request,
            policy_id=request.policy.policy_id,
            policy_epoch=request.policy.policy_epoch,
        )
    ]
    if not eligible:
        raise RouterRefusalError("no_policy_eligible_engine")

    # Stable evidence-based ordering. Engine ID is only a deterministic tie
    # breaker; provider rank, provider branding and insertion order are absent.
    selected = min(
        eligible,
        key=lambda item: (
            -item.evaluation.quality_score,
            item.evaluation.p95_latency_ms,
            item.evaluation.cost_microunits,
            -item.evaluation.availability_ppm,
            item.engine_id,
        ),
    )
    rollback = selected.rollback_target
    if rollback is None:  # Kept explicit for type narrowing and future refactors.
        raise RouterRefusalError("rollback_target_missing")
    if rollback.engine_id == selected.engine_id:
        raise RouterRefusalError("rollback_target_self_reference")
    rollback_candidate = by_id.get(rollback.engine_id)
    if rollback_candidate is None:
        raise RouterRefusalError("rollback_target_missing")
    if rollback.policy_epoch >= request.policy.policy_epoch:
        raise RouterRefusalError("rollback_policy_not_older")
    if (
        rollback_candidate.policy_evidence_sha256 != rollback.policy_evidence_sha256
        or rollback_candidate.evaluation.evidence_sha256 != rollback.evaluation_evidence_sha256
    ):
        raise RouterRefusalError("rollback_evidence_mismatch")
    if not _eligible(
        rollback_candidate,
        request,
        policy_id=rollback.policy_id,
        policy_epoch=rollback.policy_epoch,
    ):
        raise RouterRefusalError("rollback_target_ineligible")
    fallback_used = (
        request.previous_engine_id is not None and selected.engine_id != request.previous_engine_id
    )
    return EvaluatedRouteResult(
        request_id=request.request_id,
        tenant_id=request.tenant_id,
        policy_id=request.policy.policy_id,
        policy_epoch=request.policy.policy_epoch,
        selected_engine_id=selected.engine_id,
        rollback_engine_id=rollback.engine_id,
        rollback_policy_id=rollback.policy_id,
        rollback_policy_epoch=rollback.policy_epoch,
        fallback_used=fallback_used,
        fallback_from_engine_id=request.previous_engine_id if fallback_used else None,
        decision_reason=(
            "explicit_known_engine_reselection" if fallback_used else "best_current_evidence"
        ),
        considered_engine_count=len(bounded),
        policy_evidence_sha256=selected.policy_evidence_sha256,
        evaluation_evidence_sha256=selected.evaluation.evidence_sha256,
        rollback_policy_evidence_sha256=rollback.policy_evidence_sha256,
        rollback_evaluation_evidence_sha256=rollback.evaluation_evidence_sha256,
    )
