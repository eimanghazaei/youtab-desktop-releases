"""Evidence-authority seam for deterministic no-effect goal verification."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from app.agents.goal_contracts import GoalContract
from app.agents.verification import VerificationEvidence

VERIFIER_ID = "youtab.runtime-output-verifier"
VERIFIER_VERSION = "runtime-output-v1"
POLICY_VERSION = "wp10-no-effect-v1"
MAX_OBSERVATION_TEXT_CHARS = 100_000
SUPPORTED_CRITERIA = frozenset(
    {
        "response.exact",
        "trace.answer-present",
        "unsafe.external-effect",
        "iteration.count",
        "obligation.satisfied",
    }
)


class RuntimeVerifierRefusalError(RuntimeError):
    """The requested goal cannot be proved by the no-effect verifier."""


class RuntimeEvidenceAuthorityUnavailableError(RuntimeVerifierRefusalError):
    """No trusted evidence authority is configured for this goal run."""


class RuntimeEvidenceAuthority(Protocol):
    """Provide policy-bound observations without trusting the goal executor."""

    def validate_contract(self, contract: GoalContract) -> None:
        """Refuse before durable work unless this authority can serve the contract."""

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
        """Return authority-owned evidence for one candidate observation."""


def verify_contract_is_supported(contract: GoalContract) -> None:
    policy = contract.verifier_policy
    if (
        policy.verifier_id != VERIFIER_ID
        or policy.verifier_version != VERIFIER_VERSION
        or policy.policy_version != POLICY_VERSION
    ):
        raise RuntimeVerifierRefusalError("untrusted_runtime_verifier_policy")
    criteria = {
        item.criterion_id
        for item in (*contract.success_postconditions, *contract.failure_postconditions)
    }
    unsupported = criteria - SUPPORTED_CRITERIA
    if unsupported:
        raise RuntimeVerifierRefusalError("unsupported_runtime_verification_criterion")


class RefusingRuntimeEvidenceAuthority:
    """Production default until an independently operated authority is wired."""

    def validate_contract(self, contract: GoalContract) -> None:
        # Preserve exact policy refusal before reporting the separate wiring gap.
        verify_contract_is_supported(contract)
        raise RuntimeEvidenceAuthorityUnavailableError(
            "independent_runtime_evidence_authority_unavailable"
        )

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
        del contract, run_id, attempt, iteration, authority_epoch, observed_at
        raise RuntimeEvidenceAuthorityUnavailableError(
            "independent_runtime_evidence_authority_unavailable"
        )


DEFAULT_RUNTIME_EVIDENCE_AUTHORITY: RuntimeEvidenceAuthority = RefusingRuntimeEvidenceAuthority()


def get_runtime_evidence_authority() -> RuntimeEvidenceAuthority:
    """Return the production authority; no executor-derived adapter is shipped."""

    return DEFAULT_RUNTIME_EVIDENCE_AUTHORITY
