"""Runtime execution truth tests for an adopted artifact."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from app.learning_authority.service import LearningAuthorityError

from .conftest import DIGEST_A, adopt_request, binding, policy


def test_runtime_receipt_names_exact_adopted_artifact(authorized_candidate) -> None:
    """Adoption alone never masquerades as exact provider execution proof.

    The current governed provider path does not return a provider-authenticated
    receipt bound to the adopted artifact digest. The only truthful result is
    UNKNOWN, and no synthetic evidence row may be persisted to make it green.
    The test name is retained because it is a canonical WP-13 evidence node;
    its proof is intentionally negative until an actual adapter supports the
    exact-artifact receipt contract.
    """
    from app.db.learning_adoption_models import LearningEvidence
    from app.learning_authority.execution import verify_execution_receipt

    session, authority, eligibility_id = authorized_candidate
    authority.adopt(adopt_request("candidate-a", eligibility_id), policy())
    session.flush()

    verified = verify_execution_receipt(binding(), None, session=session)

    assert verified.outcome == "unknown"
    assert verified.receipt is None
    assert verified.reason == "provider_artifact_execution_evidence_unavailable"
    assert (
        session.query(LearningEvidence)
        .filter(LearningEvidence.evidence_type == "provider_execution_receipt")
        .count()
        == 0
    )


def test_missing_or_mismatched_execution_receipt_is_partial_unknown_not_success(
    authorized_candidate,
) -> None:
    from app.learning_authority.contracts import ExecutionReceipt
    from app.learning_authority.execution import verify_execution_receipt

    session, authority, eligibility_id = authorized_candidate
    authority.adopt(adopt_request("candidate-a", eligibility_id), policy())
    session.flush()

    missing = verify_execution_receipt(binding(), None, session=session)
    assert missing.outcome == "unknown"
    assert missing.outcome != "success"

    # A model, caller, or test can construct receipt-shaped data, but there is
    # no adapter-backed resolver today. Such data must never become success.
    fabricated = ExecutionReceipt(
        evidence_id="fabricated-evidence",
        execution_id="execution-2",
        adoption_event_id="fabricated-event",
        candidate_id="candidate-a",
        artifact_digest=DIGEST_A,
        provider_receipt_ref="provider://receipt/2",
        outcome="success",
        issuer_id="provider-adapter-a",
        observed_at=datetime.now(UTC),
        authentication_tag="f" * 64,
    )
    with pytest.raises(
        LearningAuthorityError,
        match="provider_artifact_execution_proof_unsupported",
    ):
        verify_execution_receipt(binding(), fabricated, session=session)
