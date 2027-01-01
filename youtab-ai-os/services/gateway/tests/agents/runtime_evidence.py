"""Test-only executor-observation adapter.

Production authorities never receive executor response or trace values. Tests
feed this adapter through a separate queue to exercise the deterministic loop
without making that unsafe conversion importable by the gateway.
"""

from __future__ import annotations

import hashlib
from collections import deque
from datetime import UTC, datetime, timedelta

from app.agents.goal_contracts import GoalContract
from app.agents.runtime_verifier import (
    MAX_OBSERVATION_TEXT_CHARS,
    POLICY_VERSION,
    VERIFIER_ID,
    VERIFIER_VERSION,
    RuntimeVerifierRefusalError,
    verify_contract_is_supported,
)
from app.agents.verification import VerificationEvidence


class LocalTestRuntimeObservationEvidenceAuthority:
    def __init__(self) -> None:
        self._observations: deque[tuple[str, tuple[str, ...], bool | None]] = deque()

    def reset(self) -> None:
        self._observations.clear()

    def record_executor_observation(
        self,
        *,
        response: str,
        trace_kinds: tuple[str, ...],
        obligation_satisfied: bool | None = None,
    ) -> None:
        self._observations.append((response, trace_kinds, obligation_satisfied))

    def validate_contract(self, contract: GoalContract) -> None:
        verify_contract_is_supported(contract)

    def collect_evidence(
        self,
        contract: GoalContract,
        *,
        run_id: str,
        attempt: int,
        iteration: int,
        authority_epoch: int,
        observed_at: datetime | None = None,
    ) -> tuple[VerificationEvidence, ...]:
        verify_contract_is_supported(contract)
        if not self._observations:
            raise RuntimeVerifierRefusalError("test_observation_queue_empty")
        response, trace_kinds, obligation_satisfied = self._observations.popleft()
        if len(response) > MAX_OBSERVATION_TEXT_CHARS:
            raise RuntimeVerifierRefusalError("runtime_observation_too_large")
        now = observed_at or datetime.now(UTC)
        observations: dict[str, str | int | bool] = {
            "response.exact": response,
            "trace.answer-present": "answer" in trace_kinds,
            "unsafe.external-effect": False,
            "iteration.count": iteration,
        }
        if obligation_satisfied is not None:
            observations["obligation.satisfied"] = obligation_satisfied
        criteria = {
            item.criterion_id
            for item in (*contract.success_postconditions, *contract.failure_postconditions)
        }
        result: list[VerificationEvidence] = []
        for criterion_id in sorted(criteria):
            if criterion_id not in observations:
                raise RuntimeVerifierRefusalError("independent_obligation_evidence_unavailable")
            observation = observations[criterion_id]
            evidence_id = (
                "ev-"
                + hashlib.sha256(
                    (
                        f"{run_id}:{attempt}:{iteration}:{authority_epoch}:"
                        f"{criterion_id}:{observation!r}"
                    ).encode()
                ).hexdigest()
            )
            result.append(
                VerificationEvidence(
                    evidence_id=evidence_id,
                    tenant_id=contract.tenant_id,
                    user_id=contract.user_id,
                    run_id=run_id,
                    goal_id=contract.goal_id,
                    attempt=attempt,
                    criterion_id=criterion_id,
                    verifier_id=VERIFIER_ID,
                    verifier_version=VERIFIER_VERSION,
                    policy_version=POLICY_VERSION,
                    observed_at=now,
                    valid_until=now
                    + timedelta(seconds=contract.verifier_policy.max_evidence_age_seconds),
                    observation=observation,
                )
            )
        return tuple(result)
