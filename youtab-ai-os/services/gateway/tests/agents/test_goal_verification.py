from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from app.agents.goal_contracts import (
    BooleanPostcondition,
    BoundedExecutionPolicy,
    DelegationRequest,
    ExactPostcondition,
    GoalContract,
    NumericBoundedPostcondition,
    VerifierPolicy,
)
from app.agents.verification import (
    GoalVerificationStatus,
    VerificationContext,
    VerificationEvidence,
    VerificationReason,
    verify_goal,
)
from pydantic import ValidationError

# Short local alias keeps the remaining assertions focused on enum members while
# the production contract uses the clearer non-terminal-aware class name.
TerminalGoalStatus = GoalVerificationStatus

NOW = datetime(2026, 8, 18, 12, 0, tzinfo=UTC)


def goal() -> GoalContract:
    return GoalContract(
        tenant_id="tenant-001",
        user_id="user-001",
        goal_id="goal-001",
        objective_sha256="0" * 64,
        agent_id="agent-001",
        delegation=DelegationRequest(
            lease_id="lease-001",
            capabilities=("read_rag",),
            ttl_seconds=60,
        ),
        execution_policy=BoundedExecutionPolicy(
            max_iterations=10,
            max_elapsed_seconds=60,
            max_cost_microunits=1_000,
            max_input_tokens=2_000,
            max_output_tokens=1_000,
            max_retries=2,
        ),
        verifier_policy=VerifierPolicy(
            verifier_id="verifier-001",
            verifier_version="verifier-v1",
            policy_version="policy-v1",
            max_evidence_age_seconds=30,
        ),
        success_postconditions=(
            BooleanPostcondition(criterion_id="record-created", expected=True),
            ExactPostcondition(criterion_id="record-state", expected="active"),
            NumericBoundedPostcondition(criterion_id="record-count", minimum=1, maximum=1),
        ),
        failure_postconditions=(
            BooleanPostcondition(criterion_id="unauthorized-effect", expected=True),
        ),
    )


def context(**updates: object) -> VerificationContext:
    values: dict[str, object] = {
        "run_id": "run-001",
        "attempt": 1,
        "evaluated_at": NOW,
        "iterations_used": 3,
        "elapsed_seconds": 10,
        "cost_microunits": 500,
        "input_tokens": 1_000,
        "output_tokens": 500,
        "retries_used": 1,
    }
    values.update(updates)
    return VerificationContext.model_validate(values)


def evidence(
    criterion_id: str,
    observation: str | int | bool,
    *,
    evidence_id: str | None = None,
    **updates: object,
) -> VerificationEvidence:
    values: dict[str, object] = {
        "evidence_id": evidence_id or f"evidence-{criterion_id}",
        "tenant_id": "tenant-001",
        "user_id": "user-001",
        "run_id": "run-001",
        "goal_id": "goal-001",
        "attempt": 1,
        "criterion_id": criterion_id,
        "verifier_id": "verifier-001",
        "verifier_version": "verifier-v1",
        "policy_version": "policy-v1",
        "observed_at": NOW - timedelta(seconds=5),
        "valid_until": NOW + timedelta(seconds=5),
        "observation": observation,
    }
    values.update(updates)
    return VerificationEvidence.model_validate(values)


def success_evidence() -> tuple[VerificationEvidence, ...]:
    return (
        evidence("record-created", True),
        evidence("record-state", "active"),
        evidence("record-count", 1),
    )


def assert_blocked(
    result_reason: VerificationReason, result_reasons: tuple[VerificationReason, ...]
) -> None:
    assert result_reason in result_reasons


def test_all_required_criteria_from_independent_verifier_are_needed_for_success() -> None:
    result = verify_goal(goal(), context(), success_evidence())
    assert result.status is GoalVerificationStatus.SUCCEEDED
    assert result.reasons == (VerificationReason.VERIFIED,)
    assert result.evidence_ids == (
        "evidence-record-count",
        "evidence-record-created",
        "evidence-record-state",
    )


def test_verifier_defaults_to_blocked_without_evidence() -> None:
    result = verify_goal(goal(), context())
    assert result.status is GoalVerificationStatus.CONTINUE
    assert_blocked(VerificationReason.MISSING_REQUIRED_EVIDENCE, result.reasons)


def test_missing_one_required_criterion_is_blocked() -> None:
    result = verify_goal(goal(), context(), success_evidence()[:-1])
    assert result.status is GoalVerificationStatus.CONTINUE
    assert_blocked(VerificationReason.MISSING_REQUIRED_EVIDENCE, result.reasons)


@pytest.mark.parametrize(
    ("replacement", "reason", "status"),
    [
        (
            evidence("record-created", False),
            VerificationReason.SUCCESS_POSTCONDITION_NOT_MET,
            GoalVerificationStatus.CONTINUE,
        ),
        (
            evidence("record-created", 1),
            VerificationReason.OBSERVATION_TYPE_MISMATCH,
            GoalVerificationStatus.BLOCKED,
        ),
    ],
)
def test_false_or_wrongly_typed_success_is_never_success(
    replacement: VerificationEvidence,
    reason: VerificationReason,
    status: GoalVerificationStatus,
) -> None:
    items = (replacement, *success_evidence()[1:])
    result = verify_goal(goal(), context(), items)
    assert result.status is status
    assert reason in result.reasons


def test_matching_failure_postcondition_forces_failed() -> None:
    result = verify_goal(
        goal(), context(), (*success_evidence(), evidence("unauthorized-effect", True))
    )
    assert result.status is TerminalGoalStatus.FAILED
    assert result.reasons == (VerificationReason.FAILURE_POSTCONDITION_MET,)


def test_nonmatching_failure_postcondition_does_not_prevent_proven_success() -> None:
    result = verify_goal(
        goal(), context(), (*success_evidence(), evidence("unauthorized-effect", False))
    )
    assert result.status is TerminalGoalStatus.SUCCEEDED


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tenant_id", "tenant-002"),
        ("user_id", "user-002"),
        ("run_id", "run-002"),
        ("goal_id", "goal-002"),
        ("attempt", 2),
    ],
)
def test_cross_boundary_evidence_is_refused(field: str, value: object) -> None:
    poisoned = evidence("record-created", True, **{field: value})
    result = verify_goal(goal(), context(), (poisoned, *success_evidence()[1:]))
    assert result.status is TerminalGoalStatus.BLOCKED
    assert_blocked(VerificationReason.EVIDENCE_BINDING_MISMATCH, result.reasons)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("verifier_id", "agent-001"),
        ("verifier_version", "verifier-v2"),
        ("policy_version", "policy-v2"),
    ],
)
def test_agent_or_wrong_verifier_policy_cannot_self_assert(field: str, value: str) -> None:
    poisoned = evidence("record-created", True, **{field: value})
    result = verify_goal(goal(), context(), (poisoned, *success_evidence()[1:]))
    assert result.status is TerminalGoalStatus.BLOCKED
    assert_blocked(VerificationReason.UNTRUSTED_VERIFIER, result.reasons)


@pytest.mark.parametrize(
    "updates",
    [
        {"observed_at": NOW - timedelta(seconds=31)},
        {"valid_until": NOW - timedelta(microseconds=1)},
        {"valid_until": NOW - timedelta(seconds=10), "observed_at": NOW - timedelta(seconds=5)},
    ],
)
def test_stale_or_invalid_validity_window_is_refused(updates: dict[str, object]) -> None:
    poisoned = evidence("record-created", True, **updates)
    result = verify_goal(goal(), context(), (poisoned, *success_evidence()[1:]))
    assert result.status is TerminalGoalStatus.BLOCKED
    assert_blocked(VerificationReason.STALE_EVIDENCE, result.reasons)


def test_future_evidence_is_refused() -> None:
    poisoned = evidence("record-created", True, observed_at=NOW + timedelta(microseconds=1))
    result = verify_goal(goal(), context(), (poisoned, *success_evidence()[1:]))
    assert result.status is TerminalGoalStatus.BLOCKED
    assert_blocked(VerificationReason.FUTURE_EVIDENCE, result.reasons)


def test_duplicate_evidence_id_in_request_is_replay() -> None:
    duplicate = evidence("record-state", "active", evidence_id="evidence-record-created")
    result = verify_goal(
        goal(), context(), (success_evidence()[0], duplicate, success_evidence()[2])
    )
    assert result.status is TerminalGoalStatus.BLOCKED
    assert_blocked(VerificationReason.REPLAYED_EVIDENCE, result.reasons)


def test_previously_consumed_evidence_is_replay() -> None:
    result = verify_goal(
        goal(),
        context(),
        success_evidence(),
        consumed_evidence_ids=frozenset({"evidence-record-created"}),
    )
    assert result.status is TerminalGoalStatus.BLOCKED
    assert_blocked(VerificationReason.REPLAYED_EVIDENCE, result.reasons)


def test_contradictory_observations_are_refused() -> None:
    contradiction = evidence("record-created", False, evidence_id="evidence-contradiction")
    result = verify_goal(goal(), context(), (*success_evidence(), contradiction))
    assert result.status is TerminalGoalStatus.BLOCKED
    assert_blocked(VerificationReason.CONTRADICTORY_EVIDENCE, result.reasons)


def test_unknown_criterion_poisoning_is_refused() -> None:
    result = verify_goal(
        goal(), context(), (*success_evidence(), evidence("unknown-criterion", True))
    )
    assert result.status is TerminalGoalStatus.BLOCKED
    assert_blocked(VerificationReason.UNKNOWN_CRITERION, result.reasons)


@pytest.mark.parametrize(
    ("criterion", "observation"),
    [("record-state", "inactive"), ("record-count", 0), ("record-count", 2)],
)
def test_exact_and_numeric_boundaries_fail_deterministically(
    criterion: str, observation: str | int
) -> None:
    items = tuple(
        evidence(item.criterion_id, observation) if item.criterion_id == criterion else item
        for item in success_evidence()
    )
    result = verify_goal(goal(), context(), items)
    assert result.status is GoalVerificationStatus.CONTINUE
    assert result.reasons == (VerificationReason.SUCCESS_POSTCONDITION_NOT_MET,)


@pytest.mark.parametrize("count", [1, 1])
def test_numeric_boundaries_are_inclusive(count: int) -> None:
    items = (*success_evidence()[:2], evidence("record-count", count))
    assert verify_goal(goal(), context(), items).status is TerminalGoalStatus.SUCCEEDED


@pytest.mark.parametrize(
    "updates",
    [
        {"iterations_used": 11},
        {"cost_microunits": 1_001},
        {"input_tokens": 2_001},
        {"output_tokens": 1_001},
        {"retries_used": 3},
    ],
)
def test_non_time_budget_exhaustion_is_failed(updates: dict[str, object]) -> None:
    result = verify_goal(goal(), context(**updates), success_evidence())
    assert result.status is TerminalGoalStatus.FAILED
    assert result.reasons == (VerificationReason.EXECUTION_BUDGET_EXHAUSTED,)


def test_time_budget_exhaustion_is_expired() -> None:
    result = verify_goal(goal(), context(elapsed_seconds=61), success_evidence())
    assert result.status is TerminalGoalStatus.EXPIRED
    assert result.reasons == (VerificationReason.TIME_BUDGET_EXHAUSTED,)


def test_all_budget_limits_are_inclusive() -> None:
    exact_limits = context(
        iterations_used=10,
        elapsed_seconds=60,
        cost_microunits=1_000,
        input_tokens=2_000,
        output_tokens=1_000,
        retries_used=2,
    )
    assert (
        verify_goal(goal(), exact_limits, success_evidence()).status is TerminalGoalStatus.SUCCEEDED
    )


def test_cancellation_is_typed_and_cannot_be_overridden_by_success_evidence() -> None:
    result = verify_goal(goal(), context(cancellation_requested=True), success_evidence())
    assert result.status is TerminalGoalStatus.CANCELLED
    assert result.reasons == (VerificationReason.CANCELLED,)


def test_agent_cannot_be_configured_as_its_own_verifier() -> None:
    values = goal().model_dump()
    values["verifier_policy"]["verifier_id"] = "agent-001"
    with pytest.raises(ValidationError, match="agent_cannot_verify_its_own_goal"):
        GoalContract.model_validate(values)


def test_success_and_failure_criteria_cannot_overlap() -> None:
    values = goal().model_dump()
    values["failure_postconditions"][0]["criterion_id"] = "record-created"
    with pytest.raises(ValidationError, match="postcondition_criterion_ids_must_be_unique"):
        GoalContract.model_validate(values)


def test_success_and_failure_postconditions_are_both_mandatory() -> None:
    for field in ("success_postconditions", "failure_postconditions"):
        values = goal().model_dump()
        values[field] = []
        with pytest.raises(ValidationError):
            GoalContract.model_validate(values)


def test_arbitrary_predicate_fields_and_payloads_are_refused() -> None:
    condition = BooleanPostcondition(criterion_id="safe-condition", expected=True)
    with pytest.raises(ValidationError):
        BooleanPostcondition.model_validate({**condition.model_dump(), "eval": "rm -rf /"})
    item = evidence("record-created", True)
    with pytest.raises(ValidationError):
        VerificationEvidence.model_validate({**item.model_dump(), "payload": {"claim": True}})


def test_exact_conditions_and_evidence_refuse_oversized_scalar_text() -> None:
    oversized = "x" * 100_001
    with pytest.raises(ValidationError):
        ExactPostcondition(criterion_id="bounded-text", expected=oversized)
    item = evidence("record-state", "active")
    with pytest.raises(ValidationError):
        VerificationEvidence.model_validate({**item.model_dump(), "observation": oversized})


def test_timestamps_must_be_timezone_aware() -> None:
    item = evidence("record-created", True).model_dump()
    item["observed_at"] = datetime(2026, 8, 18, 12, 0)  # noqa: DTZ001
    with pytest.raises(ValidationError, match="timezone"):
        VerificationEvidence.model_validate(item)


def test_models_are_immutable_and_do_not_coerce_scalar_types() -> None:
    item = evidence("record-created", True)
    with pytest.raises(ValidationError):
        VerificationEvidence.model_validate({**item.model_dump(), "attempt": "1"})
    with pytest.raises(ValidationError):
        item.observation = False  # type: ignore[misc]
