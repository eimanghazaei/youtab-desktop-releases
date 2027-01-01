"""Adversarial tests for the non-ingress Learning authority boundary."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
from app.db.learning_adoption_models import (
    LearningCandidate,
    LearningContributionLineage,
    LearningEligibilityReceipt,
    LearningEvaluation,
    LearningEvidence,
    LearningRightsEvent,
)
from app.learning_authority import internal_service, internal_transport, routes
from app.learning_authority.contracts import (
    CandidateRegistration,
    EligibilityRequest,
    EvaluationDecision,
    EvaluationVerdict,
    EvidenceReference,
    EvidenceRegistration,
    semantic_digest,
)
from app.learning_authority.schemas import (
    CandidateIntakeBody,
    ContributionBody,
    EligibilityBody,
    EvaluationBody,
    EvidenceBody,
    IntakeResponse,
)
from fastapi import HTTPException
from fastapi.testclient import TestClient

PRODUCER_SERVICE_KEY = "internal-learning-producer-test-key-0000000000000001"
VERIFIER_SERVICE_KEY = "internal-learning-verifier-test-key-0000000000000001"
ACTOR = {
    "user_id": "user-a",
    "tenant_id": "tenant-a",
    "role": "super_admin",
    "principal_type": "user",
}


def _candidate_body() -> CandidateIntakeBody:
    return CandidateIntakeBody(
        candidate=CandidateRegistration(
            candidate_id="internal-candidate",
            tenant_id="tenant-a",
            product_id="simorgh",
            owner_type="user",
            owner_user_id="user-a",
            learning_plane="adapter",
            candidate_kind="adapter",
            artifact_ref="artifact://internal-candidate",
            artifact_digest="a" * 64,
            provenance_digest="b" * 64,
            producer_principal_id="user:user-a",
            metadata={},
        ),
        contributions=(
            ContributionBody(
                contribution_id="internal-contribution",
                source_kind="test",
                source_ref="source://internal-candidate",
                source_digest="a" * 64,
                epistemic_class="observation",
                rights_basis="test_authority",
                authority_ref="authority://internal-candidate",
                effective_at=datetime.now(UTC),
            ),
        ),
    )


def _evidence_body() -> EvidenceBody:
    now = datetime.now(UTC)
    return EvidenceBody(
        evidence=EvidenceRegistration(
            evidence_id="internal-evidence",
            tenant_id="tenant-a",
            candidate_id="internal-candidate",
            evidence_type="artifact_identity_receipt",
            epistemic_class="tool_result",
            source_ref="receipt://artifact-verifier/internal",
            source_digest="c" * 64,
            issuer_type="deterministic",
            issuer_id="user:user-a",
            rights_basis="owner_consent",
            consent_ref="consent://internal/1",
            evidence_digest="d" * 64,
            observed_at=now,
            valid_until=None,
            detail={"passed": False, "obligations": []},
        )
    )


def _evaluation_body(evidence: EvidenceRegistration) -> EvaluationBody:
    reference = EvidenceReference(
        **evidence.model_dump(include=set(EvidenceReference.model_fields))
    )
    return EvaluationBody(
        evaluation=EvaluationDecision(
            evaluation_id="internal-evaluation",
            tenant_id="tenant-a",
            candidate_id="internal-candidate",
            verdict=EvaluationVerdict.FAIL,
            evaluator_type="deterministic",
            evaluator_id="user:user-a",
            producer_principal_id="user:producer-a",
            engine_identity="deterministic-verifier-v1",
            evidence=(reference,),
            evaluated_at=datetime.now(UTC),
        )
    )


def _eligibility_body() -> EligibilityBody:
    now = datetime.now(UTC)
    return EligibilityBody(
        eligibility=EligibilityRequest(
            eligibility_id="internal-eligibility",
            tenant_id="tenant-a",
            candidate_id="internal-candidate",
            evaluation_id="internal-pass-evaluation",
            rights_bundle_digest="1" * 64,
            provenance_bundle_digest="2" * 64,
            rollback_plan_digest="3" * 64,
            deployment_safety_digest="4" * 64,
            authority_snapshot_digest="5" * 64,
            issued_by="user:user-a",
            valid_from=now,
            valid_until=None,
        )
    )


def _candidate_rows(body: CandidateIntakeBody) -> dict[tuple[type, str], SimpleNamespace]:
    candidate = body.candidate
    candidate_values = candidate.model_dump()
    metadata = candidate_values.pop("metadata")
    contribution = body.contributions[0]
    payload = contribution.model_dump(mode="json")
    contribution_digest = semantic_digest({"candidate_id": candidate.candidate_id, **payload})
    event_actor = {"actor_user_id": "user-a", "actor_agent_id": None}
    rights_payload = {
        "tenant_id": candidate.tenant_id,
        "contribution_id": contribution.contribution_id,
        "event_kind": "grant",
        "authority_ref": contribution.authority_ref,
        **event_actor,
        "effective_at": contribution.effective_at.isoformat(),
    }
    rights_event_id = f"rights-{semantic_digest(rights_payload)[:32]}"
    return {
        (LearningCandidate, candidate.candidate_id): SimpleNamespace(
            **candidate_values,
            metadata_json=metadata,
            initial_state="quarantined",
        ),
        (LearningContributionLineage, contribution.contribution_id): SimpleNamespace(
            contribution_id=contribution.contribution_id,
            tenant_id=candidate.tenant_id,
            candidate_id=candidate.candidate_id,
            source_kind=contribution.source_kind,
            source_ref=contribution.source_ref,
            source_digest=contribution.source_digest,
            epistemic_class=contribution.epistemic_class,
            rights_basis=contribution.rights_basis,
            consent_ref=contribution.consent_ref,
            contribution_digest=contribution_digest,
            contribution_sequence=body.contribution_batch_offset,
            contribution_batch_offset=body.contribution_batch_offset,
            contribution_batch_length=len(body.contributions),
            contribution_batch_digest=routes._contribution_batch_digest(body),
        ),
        (LearningRightsEvent, rights_event_id): SimpleNamespace(
            rights_event_id=rights_event_id,
            **{key: value for key, value in rights_payload.items() if key != "effective_at"},
            event_digest=semantic_digest(rights_payload),
            reason="governed candidate intake rights grant",
            effective_at=contribution.effective_at,
        ),
    }


def _session_for(rows: dict[tuple[type, str], SimpleNamespace]) -> Mock:
    session = Mock()
    session.get.side_effect = lambda model, object_id: rows.get((model, object_id))
    return session


def _signed_request(
    operation: str,
    body: dict,
    *,
    actor: dict | None = None,
    audience: str = "producer",
    key: str = PRODUCER_SERVICE_KEY,
    authority_instance_id: str | None = None,
    timestamp: str | None = None,
) -> tuple[bytes, dict]:
    path = f"{internal_transport.AUTHORITY_PATH_PREFIX}/{operation}"
    payload = internal_transport.canonical_body(
        {
            "authority_instance_id": authority_instance_id
            or str(internal_service._AUTHORITY_INSTANCE_ID),
            "request_id": str(uuid4()),
            "actor": actor
            or {
                "user_id": "user-a",
                "tenant_id": "tenant-a",
                "role": "super_admin",
                "principal_type": "user",
            },
            "body": body,
        }
    )
    timestamp = timestamp or str(int(time.time()))
    return payload, {
        "content-type": "application/json",
        "x-youtab-authority-audience": audience,
        "x-youtab-authority-timestamp": timestamp,
        "x-youtab-authority-signature": internal_transport.request_signature(
            key=key, audience=audience, path=path, timestamp=timestamp, body=payload
        ),
    }


def test_modified_or_stale_internal_request_cannot_become_authority() -> None:
    body, headers = _signed_request("candidates", _candidate_body().model_dump(mode="json"))
    assert not internal_transport.verify_request_signature(
        key=PRODUCER_SERVICE_KEY,
        audience="producer",
        path=f"{internal_transport.AUTHORITY_PATH_PREFIX}/evidence",
        timestamp=headers["x-youtab-authority-timestamp"],
        body=body,
        signature=headers["x-youtab-authority-signature"],
    )


@pytest.mark.parametrize(
    ("offset", "accepted"), ((-31, False), (-30, True), (30, True), (31, False))
)
def test_internal_signature_enforces_exact_clock_skew_boundary(offset, accepted) -> None:
    now = int(time.time())
    timestamp = str(now + offset)
    body, headers = _signed_request(
        "candidates", _candidate_body().model_dump(mode="json"), timestamp=timestamp
    )
    assert (
        internal_transport.verify_request_signature(
            key=PRODUCER_SERVICE_KEY,
            audience="producer",
            path=f"{internal_transport.AUTHORITY_PATH_PREFIX}/candidates",
            timestamp=timestamp,
            body=body,
            signature=headers["x-youtab-authority-signature"],
            now=now,
        )
        is accepted
    )


@pytest.mark.parametrize(
    ("role", "operation", "audience", "wrong_key", "settings_fields"),
    (
        (
            "learning-verifier-api",
            "evidence",
            "verifier",
            PRODUCER_SERVICE_KEY,
            {"learning_verifier_service_key": VERIFIER_SERVICE_KEY},
        ),
        (
            "learning-producer-api",
            "candidates",
            "producer",
            VERIFIER_SERVICE_KEY,
            {"learning_producer_service_key": PRODUCER_SERVICE_KEY},
        ),
    ),
)
def test_sibling_authority_credential_cannot_cross_authenticate(
    monkeypatch, role, operation, audience, wrong_key, settings_fields
) -> None:
    """A compromised authority sidecar cannot turn its sibling into a deputy."""

    monkeypatch.setattr(
        internal_service,
        "get_settings",
        lambda: SimpleNamespace(process_role=role, **settings_fields),
    )
    body, headers = _signed_request(
        operation,
        {},
        audience=audience,
        key=wrong_key,
    )
    response = TestClient(internal_service.app).post(
        f"{internal_transport.AUTHORITY_PATH_PREFIX}/{operation}",
        content=body,
        headers=headers,
    )
    assert response.status_code == 401
    assert response.json()["detail"] == "learning_authority_request_unauthenticated"


def test_producer_api_refuses_every_verifier_operation(monkeypatch) -> None:
    monkeypatch.setattr(
        internal_service,
        "get_settings",
        lambda: SimpleNamespace(
            process_role="learning-producer-api",
            learning_producer_service_key=PRODUCER_SERVICE_KEY,
        ),
    )
    body, headers = _signed_request("evidence", {})
    response = TestClient(internal_service.app).post(
        f"{internal_transport.AUTHORITY_PATH_PREFIX}/evidence",
        content=body,
        headers=headers,
    )
    assert response.status_code == 403
    assert response.json()["detail"] == "learning_authority_operation_forbidden"


def test_internal_service_requires_gateway_authentication_and_exact_actor(monkeypatch) -> None:
    monkeypatch.setattr(
        internal_service,
        "get_settings",
        lambda: SimpleNamespace(
            process_role="learning-producer-api",
            learning_producer_service_key=PRODUCER_SERVICE_KEY,
        ),
    )
    client = TestClient(internal_service.app)
    unsigned = client.post(f"{internal_transport.AUTHORITY_PATH_PREFIX}/candidates", json={})
    assert unsigned.status_code == 401

    body, headers = _signed_request(
        "candidates",
        _candidate_body().model_dump(mode="json"),
        actor={
            "user_id": "user-a",
            "tenant_id": "tenant-a",
            "role": "super_admin",
            "principal_type": "user",
            "model_claimed_admin": True,
        },
    )
    invalid_actor = client.post(
        f"{internal_transport.AUTHORITY_PATH_PREFIX}/candidates",
        content=body,
        headers=headers,
    )
    assert invalid_actor.status_code == 422
    assert invalid_actor.json()["detail"] == "learning_authority_request_invalid"


def test_internal_service_rejects_oversized_body_before_authentication(monkeypatch) -> None:
    """Untrusted peers cannot force signature or JSON work over an unbounded body."""

    monkeypatch.setattr(
        internal_service,
        "get_settings",
        lambda: SimpleNamespace(
            process_role="learning-producer-api",
            learning_producer_service_key=PRODUCER_SERVICE_KEY,
        ),
    )
    response = TestClient(internal_service.app).post(
        f"{internal_transport.AUTHORITY_PATH_PREFIX}/candidates",
        content=b"x" * (internal_service.MAX_AUTHORITY_REQUEST_BYTES + 1),
    )
    assert response.status_code == 413
    assert response.json()["detail"] == "learning_authority_request_too_large"

    boundary = TestClient(internal_service.app).post(
        f"{internal_transport.AUTHORITY_PATH_PREFIX}/candidates",
        content=b"x" * internal_service.MAX_AUTHORITY_REQUEST_BYTES,
    )
    assert boundary.status_code == 401
    assert boundary.json()["detail"] == "learning_authority_request_unauthenticated"


def test_internal_service_refuses_malformed_content_length(monkeypatch) -> None:
    monkeypatch.setattr(
        internal_service,
        "get_settings",
        lambda: SimpleNamespace(
            process_role="learning-producer-api",
            learning_producer_service_key=PRODUCER_SERVICE_KEY,
        ),
    )
    response = TestClient(internal_service.app).post(
        f"{internal_transport.AUTHORITY_PATH_PREFIX}/candidates",
        content=b"{}",
        headers={"content-length": "invalid"},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "learning_authority_content_length_invalid"


def test_signed_internal_request_id_is_consumed_once(monkeypatch) -> None:
    """A captured envelope cannot replay during its valid clock window."""

    session = Mock()
    monkeypatch.setattr(
        internal_service,
        "get_settings",
        lambda: SimpleNamespace(
            process_role="learning-producer-api",
            learning_producer_service_key=PRODUCER_SERVICE_KEY,
        ),
    )
    monkeypatch.setattr(internal_service, "LearningProducerSessionLocal", lambda: session)
    monkeypatch.setattr(
        internal_service.routes,
        "register_candidate",
        lambda *_args, **_kwargs: IntakeResponse(
            object_id="internal-candidate", authority_state="quarantined"
        ),
    )
    body, headers = _signed_request("candidates", _candidate_body().model_dump(mode="json"))
    client = TestClient(internal_service.app)
    first = client.post(
        f"{internal_transport.AUTHORITY_PATH_PREFIX}/candidates",
        content=body,
        headers=headers,
    )
    replay = client.post(
        f"{internal_transport.AUTHORITY_PATH_PREFIX}/candidates",
        content=body,
        headers=headers,
    )
    assert first.status_code == 200
    assert replay.status_code == 409
    assert replay.json()["detail"] == "learning_authority_request_replayed"
    session.close.assert_called_once_with()


def test_signed_request_cannot_cross_generation_or_survive_restart(monkeypatch) -> None:
    """A valid old envelope is cryptographically scoped to one process lifetime."""

    old_instance = str(internal_service._AUTHORITY_INSTANCE_ID)
    body, headers = _signed_request(
        "candidates",
        _candidate_body().model_dump(mode="json"),
        authority_instance_id=old_instance,
    )
    monkeypatch.setattr(internal_service, "_AUTHORITY_INSTANCE_ID", uuid4())
    monkeypatch.setattr(
        internal_service,
        "get_settings",
        lambda: SimpleNamespace(
            process_role="learning-producer-api",
            learning_producer_service_key=PRODUCER_SERVICE_KEY,
        ),
    )
    session_factory = Mock()
    monkeypatch.setattr(internal_service, "LearningProducerSessionLocal", session_factory)

    response = TestClient(internal_service.app).post(
        f"{internal_transport.AUTHORITY_PATH_PREFIX}/candidates",
        content=body,
        headers=headers,
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "learning_authority_instance_changed"
    session_factory.assert_not_called()


def test_producer_api_executes_only_with_its_local_session(monkeypatch) -> None:
    session = Mock()
    actor_seen: list[dict] = []
    monkeypatch.setattr(
        internal_service,
        "get_settings",
        lambda: SimpleNamespace(
            process_role="learning-producer-api",
            learning_producer_service_key=PRODUCER_SERVICE_KEY,
        ),
    )
    monkeypatch.setattr(internal_service, "LearningProducerSessionLocal", lambda: session)
    monkeypatch.setattr(internal_service, "LearningVerifierSessionLocal", None)

    def register(_body, *, actor, _step_up, session):
        actor_seen.append(actor)
        assert _step_up is None
        return IntakeResponse(object_id="internal-candidate", authority_state="quarantined")

    monkeypatch.setattr(internal_service.routes, "register_candidate", register)
    body, headers = _signed_request("candidates", _candidate_body().model_dump(mode="json"))
    response = TestClient(internal_service.app).post(
        f"{internal_transport.AUTHORITY_PATH_PREFIX}/candidates",
        content=body,
        headers=headers,
    )
    assert response.status_code == 200
    assert response.json()["object_id"] == "internal-candidate"
    assert actor_seen == [
        {
            "user_id": "user-a",
            "tenant_id": "tenant-a",
            "role": "super_admin",
            "principal_type": "user",
        }
    ]
    session.close.assert_called_once_with()


def test_gateway_does_not_forward_extra_auth_or_model_claims(monkeypatch) -> None:
    observed: dict = {}

    def get(_url, *, timeout):
        assert timeout == 10.0
        return SimpleNamespace(
            status_code=200,
            json=lambda: {
                "status": "ok",
                "authority": "learning-producer-api",
                "authority_instance_id": str(uuid4()),
            },
        )

    def post(_url, *, content, headers, timeout):
        observed.update(json.loads(content))
        assert timeout == 10.0
        return SimpleNamespace(status_code=200, json=lambda: {"ok": True})

    monkeypatch.setattr(internal_transport.httpx, "get", get)
    monkeypatch.setattr(internal_transport.httpx, "post", post)
    result = internal_transport.call_internal_authority(
        service_url="http://learning-producer-authority:8000",
        service_key=PRODUCER_SERVICE_KEY,
        audience="producer",
        operation="candidates",
        body={"candidate": {}},
        actor={
            "user_id": "user-a",
            "tenant_id": "tenant-a",
            "role": "super_admin",
            "username": "not-authority",
            "model_claimed_admin": True,
        },
    )
    assert result == {"ok": True}
    assert observed["actor"] == {
        "user_id": "user-a",
        "tenant_id": "tenant-a",
        "role": "super_admin",
        "principal_type": "user",
    }
    assert UUID(observed["authority_instance_id"])


def test_remote_success_without_exact_durable_postcondition_is_not_completion(monkeypatch) -> None:
    body = _candidate_body()
    monkeypatch.setattr(
        routes,
        "get_settings",
        lambda: SimpleNamespace(
            learning_producer_service_url="http://learning-producer-authority:8000",
            learning_verifier_service_url="http://learning-verifier-authority:8000",
            learning_producer_service_key=PRODUCER_SERVICE_KEY,
            learning_verifier_service_key=VERIFIER_SERVICE_KEY,
        ),
    )
    monkeypatch.setattr(
        routes,
        "call_internal_authority",
        lambda **_: {"object_id": "internal-candidate", "authority_state": "quarantined"},
    )
    session = Mock()
    session.get.return_value = None
    monkeypatch.setattr(routes, "LearningAdoptionSessionLocal", lambda: session)
    monkeypatch.setattr(routes, "_bind_principal", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(routes, "_require_adoption_database_identity", lambda _session: None)
    with pytest.raises(HTTPException) as exc:
        routes._remote_authority(
            "candidates",
            body,
            {"user_id": "user-a", "tenant_id": "tenant-a", "role": "super_admin"},
            expected_object_id="internal-candidate",
            tenant_id="tenant-a",
            producer=True,
        )
    assert exc.value.status_code == 502
    assert exc.value.detail == "learning_authority_postcondition_unverified"
    session.close.assert_called_once_with()


def test_remote_candidate_completion_requires_exact_candidate_lineage_and_rights(
    monkeypatch,
) -> None:
    body = _candidate_body()
    monkeypatch.setattr(
        routes,
        "get_settings",
        lambda: SimpleNamespace(
            learning_producer_service_url="http://learning-producer-authority:8000",
            learning_verifier_service_url="http://learning-verifier-authority:8000",
            learning_producer_service_key=PRODUCER_SERVICE_KEY,
            learning_verifier_service_key=VERIFIER_SERVICE_KEY,
        ),
    )
    monkeypatch.setattr(
        routes,
        "call_internal_authority",
        lambda **_: {"object_id": "internal-candidate", "authority_state": "quarantined"},
    )
    session = _session_for(_candidate_rows(body))
    monkeypatch.setattr(routes, "LearningAdoptionSessionLocal", lambda: session)
    monkeypatch.setattr(routes, "_bind_principal", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(routes, "_require_adoption_database_identity", lambda _session: None)
    result = routes._remote_authority(
        "candidates",
        body,
        {"user_id": "user-a", "tenant_id": "tenant-a", "role": "super_admin"},
        expected_object_id="internal-candidate",
        tenant_id="tenant-a",
        producer=True,
    )
    assert result.object_id == "internal-candidate"
    session.close.assert_called_once_with()


@pytest.mark.parametrize("defect", ("candidate_semantics", "lineage_semantics", "rights_missing"))
def test_candidate_postcondition_rejects_partial_or_wrong_durable_effects(
    monkeypatch, defect: str
) -> None:
    body = _candidate_body()
    rows = _candidate_rows(body)
    contribution = body.contributions[0]
    if defect == "candidate_semantics":
        rows[(LearningCandidate, body.candidate.candidate_id)].artifact_digest = "0" * 64
    elif defect == "lineage_semantics":
        rows[
            (LearningContributionLineage, contribution.contribution_id)
        ].source_ref = "source://different"
    else:
        rights_key = next(key for key in rows if key[0] is LearningRightsEvent)
        rows.pop(rights_key)
    session = _session_for(rows)
    monkeypatch.setattr(routes, "LearningAdoptionSessionLocal", lambda: session)
    monkeypatch.setattr(routes, "_bind_principal", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(routes, "_require_adoption_database_identity", lambda _session: None)

    with pytest.raises(HTTPException) as exc:
        routes._verify_remote_postcondition(
            operation="candidates", body=body, tenant_id="tenant-a", actor=ACTOR
        )

    assert (exc.value.status_code, exc.value.detail) == (
        502,
        "learning_authority_postcondition_unverified",
    )
    session.close.assert_called_once_with()


def test_evidence_postcondition_binds_every_persisted_claim(monkeypatch) -> None:
    body = _evidence_body()
    evidence = body.evidence
    row = SimpleNamespace(**evidence.model_dump())
    session = _session_for({(LearningEvidence, evidence.evidence_id): row})
    monkeypatch.setattr(routes, "LearningAdoptionSessionLocal", lambda: session)
    monkeypatch.setattr(routes, "_bind_principal", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(routes, "_require_adoption_database_identity", lambda _session: None)

    routes._verify_remote_postcondition(
        operation="evidence", body=body, tenant_id="tenant-a", actor=ACTOR
    )
    row.source_digest = "0" * 64
    with pytest.raises(HTTPException, match="learning_authority_postcondition_unverified"):
        routes._verify_remote_postcondition(
            operation="evidence", body=body, tenant_id="tenant-a", actor=ACTOR
        )


def _evaluation_rows(
    body: EvaluationBody, evidence: EvidenceRegistration
) -> dict[tuple[type, str], SimpleNamespace]:
    decision = body.evaluation
    candidate = SimpleNamespace(
        candidate_id=decision.candidate_id,
        tenant_id=decision.tenant_id,
        artifact_digest="a" * 64,
    )
    evidence_row = SimpleNamespace(**evidence.model_dump())
    authoritative = [
        {
            "evidence_id": evidence.evidence_id,
            "evidence_type": evidence.evidence_type,
            "epistemic_class": evidence.epistemic_class,
            "evidence_digest": evidence.evidence_digest,
            "source_ref": evidence.source_ref,
            "source_digest": evidence.source_digest,
            "issuer_id": evidence.issuer_id,
            "obligations": sorted(evidence.detail.get("obligations", [])),
        }
    ]
    bundle_digest = semantic_digest(
        {"decision": decision.model_dump(mode="json"), "evidence": authoritative}
    )
    evaluation = SimpleNamespace(
        evaluation_id=decision.evaluation_id,
        tenant_id=decision.tenant_id,
        candidate_id=decision.candidate_id,
        artifact_digest=candidate.artifact_digest,
        evaluation_bundle_digest=bundle_digest,
        obligation_set_digest=routes.LEARNING_ADOPTION_POLICY.obligation_set_digest,
        verdict=decision.verdict.db_value,
        evaluator_type=decision.evaluator_type,
        evaluator_id=decision.evaluator_id,
        producer_principal_id=decision.producer_principal_id,
        independent=True,
        policy_epoch=routes.LEARNING_ADOPTION_POLICY.policy_epoch,
        engine_identity=decision.engine_identity,
        receipt_refs=[evidence.evidence_id],
        evaluated_at=decision.evaluated_at,
    )
    return {
        (LearningCandidate, decision.candidate_id): candidate,
        (LearningEvidence, evidence.evidence_id): evidence_row,
        (LearningEvaluation, decision.evaluation_id): evaluation,
    }


@pytest.mark.parametrize("defect", (None, "evidence_missing", "bundle_digest"))
def test_evaluation_postcondition_binds_request_evidence_and_derived_digest(
    monkeypatch, defect: str | None
) -> None:
    evidence = _evidence_body().evidence
    body = _evaluation_body(evidence)
    rows = _evaluation_rows(body, evidence)
    if defect == "evidence_missing":
        rows.pop((LearningEvidence, evidence.evidence_id))
    elif defect == "bundle_digest":
        rows[(LearningEvaluation, body.evaluation.evaluation_id)].evaluation_bundle_digest = (
            "0" * 64
        )
    session = _session_for(rows)
    monkeypatch.setattr(routes, "LearningAdoptionSessionLocal", lambda: session)
    monkeypatch.setattr(routes, "_bind_principal", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(routes, "_require_adoption_database_identity", lambda _session: None)

    if defect is None:
        routes._verify_remote_postcondition(
            operation="evaluations", body=body, tenant_id="tenant-a", actor=ACTOR
        )
    else:
        with pytest.raises(HTTPException, match="learning_authority_postcondition_unverified"):
            routes._verify_remote_postcondition(
                operation="evaluations", body=body, tenant_id="tenant-a", actor=ACTOR
            )


@pytest.mark.parametrize("defect", (None, "evaluation_not_pass", "receipt_semantics"))
def test_eligibility_postcondition_requires_exact_receipt_and_independent_pass(
    monkeypatch, defect: str | None
) -> None:
    body = _eligibility_body()
    request = body.eligibility
    candidate = SimpleNamespace(
        candidate_id=request.candidate_id,
        tenant_id=request.tenant_id,
        artifact_digest="a" * 64,
    )
    evaluation = SimpleNamespace(
        evaluation_id=request.evaluation_id,
        tenant_id=request.tenant_id,
        candidate_id=request.candidate_id,
        artifact_digest=candidate.artifact_digest,
        verdict="pass",
        independent=True,
        policy_epoch=routes.LEARNING_ADOPTION_POLICY.policy_epoch,
        obligation_set_digest=routes.LEARNING_ADOPTION_POLICY.obligation_set_digest,
    )
    receipt = SimpleNamespace(
        **request.model_dump(), policy_epoch=routes.LEARNING_ADOPTION_POLICY.policy_epoch
    )
    if defect == "evaluation_not_pass":
        evaluation.verdict = "uncertain"
    elif defect == "receipt_semantics":
        receipt.rollback_plan_digest = "0" * 64
    session = _session_for(
        {
            (LearningCandidate, request.candidate_id): candidate,
            (LearningEvaluation, request.evaluation_id): evaluation,
            (LearningEligibilityReceipt, request.eligibility_id): receipt,
        }
    )
    monkeypatch.setattr(routes, "LearningAdoptionSessionLocal", lambda: session)
    monkeypatch.setattr(routes, "_bind_principal", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(routes, "_require_adoption_database_identity", lambda _session: None)

    if defect is None:
        routes._verify_remote_postcondition(
            operation="eligibility", body=body, tenant_id="tenant-a", actor=ACTOR
        )
    else:
        with pytest.raises(HTTPException, match="learning_authority_postcondition_unverified"):
            routes._verify_remote_postcondition(
                operation="eligibility", body=body, tenant_id="tenant-a", actor=ACTOR
            )


@pytest.mark.parametrize(
    "response",
    (
        {"object_id": "internal-candidate", "authority_state": "recorded"},
        {
            "object_id": "internal-candidate",
            "authority_state": "quarantined",
            "training_started": True,
        },
    ),
)
def test_remote_response_cannot_claim_wrong_state_or_unobserved_training(
    monkeypatch, response: dict
) -> None:
    body = _candidate_body()
    monkeypatch.setattr(
        routes,
        "get_settings",
        lambda: SimpleNamespace(
            learning_producer_service_url="http://learning-producer-authority:8000",
            learning_verifier_service_url="http://learning-verifier-authority:8000",
            learning_producer_service_key=PRODUCER_SERVICE_KEY,
            learning_verifier_service_key=VERIFIER_SERVICE_KEY,
        ),
    )
    monkeypatch.setattr(routes, "call_internal_authority", lambda **_: response)

    with pytest.raises(HTTPException) as exc:
        routes._remote_authority(
            "candidates",
            body,
            ACTOR,
            expected_object_id="internal-candidate",
            tenant_id="tenant-a",
            producer=True,
        )

    assert (exc.value.status_code, exc.value.detail) == (
        502,
        "learning_authority_response_state_mismatch",
    )
