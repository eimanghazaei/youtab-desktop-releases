"""Portable candidate and governed-export contract evidence."""

from __future__ import annotations

import inspect

import pytest
from app.learning_authority.contracts import CandidateRegistration, RightsLifecycleRequest
from app.learning_authority.service import LearningAuthorityService
from pydantic import ValidationError

from .conftest import DIGEST_A, registration


def test_candidate_is_quarantined_with_immutable_artifact_and_provenance() -> None:
    candidate = registration()
    assert candidate.artifact_digest == DIGEST_A
    assert candidate.provenance_digest != candidate.artifact_digest
    assert candidate.model_config["frozen"] is True
    with pytest.raises(ValidationError):
        candidate.artifact_digest = "f" * 64  # type: ignore[misc]
    source = inspect.getsource(LearningAuthorityService.register_candidate)
    assert '"initial_state": "quarantined"' in source
    assert "artifact_digest" not in inspect.getsource(LearningAuthorityService.adopt)


def test_memory_and_retrieval_never_auto_enrol_training_data() -> None:
    fields = CandidateRegistration.model_fields
    assert "candidate_id" in fields
    assert "producer_principal_id" in fields
    assert "artifact_digest" in fields
    assert not ({"memory_id", "retrieval_id", "prompt_text", "raw_content"} & fields.keys())
    assert "register_candidate" not in inspect.getsource(LearningAuthorityService.__init__)


def test_training_export_requires_rights_consent_purpose_and_content_digest() -> None:
    try:
        from app.learning_authority.contracts import TrainingExportManifest
    except ImportError as exc:
        pytest.fail(f"governed TrainingExportManifest is missing: {exc}")
    required = {"rights_basis", "consent_ref", "purpose", "content_digest", "source_refs"}
    assert required <= TrainingExportManifest.model_fields.keys()


def test_training_export_rejects_raw_paths_secrets_and_unresolved_sources() -> None:
    try:
        from app.learning_authority.contracts import TrainingExportManifest
    except ImportError as exc:
        pytest.fail(f"governed TrainingExportManifest is missing: {exc}")
    base = {
        "export_id": "export-1",
        "rights_basis": "owner_consent",
        "consent_ref": "consent://1",
        "purpose": "adapter_evaluation",
        "content_digest": DIGEST_A,
        "source_refs": ("memory://verified/1",),
    }
    TrainingExportManifest(**base)
    for unsafe in (
        base | {"source_refs": ("/etc/passwd",)},
        base | {"source_refs": ("memory://unresolved/missing",)},
        base | {"secret": "provider-token"},
    ):
        with pytest.raises(ValidationError):
            TrainingExportManifest(**unsafe)


def test_rights_lifecycle_contract_cannot_mint_grants_or_self_supply_two_actors() -> None:
    request = {
        "event_id": "rights-withdraw-1",
        "tenant_id": "tenant-a",
        "contribution_id": "contribution-1",
        "event_kind": "withdraw",
        "authority_ref": "consent://withdrawal/1",
        "actor_user_id": "user-a",
        "reason": "owner withdrew learning rights",
    }
    RightsLifecycleRequest(**request)
    with pytest.raises(ValidationError):
        RightsLifecycleRequest(**(request | {"event_kind": "grant"}))
    with pytest.raises(ValidationError):
        RightsLifecycleRequest(**(request | {"actor_agent_id": "agent:a"}))
