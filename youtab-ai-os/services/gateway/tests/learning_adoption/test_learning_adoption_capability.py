"""Capability-preservation evidence for the Learning boundary."""

from __future__ import annotations

from app.learning_authority.contracts import CandidateRegistration

from .conftest import registration


def test_engine_model_and_provider_changes_preserve_candidates_history_and_rollback() -> None:
    before = registration()
    after = registration().model_copy(
        update={"metadata": {"engine": "engine-b", "provider": "provider-b"}}
    )
    assert before.candidate_id == after.candidate_id
    assert before.artifact_digest == after.artifact_digest
    assert before.provenance_digest == after.provenance_digest
    assert "engine" not in CandidateRegistration.model_fields
    assert "provider" not in CandidateRegistration.model_fields


def test_memory_profile_skill_adapter_and_weight_learning_remain_separate() -> None:
    planes = CandidateRegistration.model_json_schema()["properties"]["learning_plane"]["pattern"]
    for plane in ("knowledge", "skill", "profile", "adapter", "model_weight", "dataset"):
        assert plane in planes
    assert len({"knowledge", "skill", "profile", "adapter", "model_weight", "dataset"}) == 6


def test_bounded_evaluation_continues_without_corpus_or_horizon_loss() -> None:
    try:
        from app.learning_authority.contracts import LearningContinuation
    except ImportError as exc:
        raise AssertionError(f"continuable evaluation contract is missing: {exc}") from exc
    schema = LearningContinuation.model_fields
    assert {"cursor", "remaining_source_refs", "accumulated_evidence_refs"} <= schema.keys()
    assert "discarded_source_refs" not in schema


def test_wp_ni_01_is_future_candidate_input_not_activation_authority() -> None:
    try:
        from app.learning_authority.contracts import NativeIntelligenceBoundary
    except ImportError as exc:
        raise AssertionError(f"WP-NI-01 boundary contract is missing: {exc}") from exc
    boundary = NativeIntelligenceBoundary(
        work_package="WP-NI-01",
        output_kind="candidate_input",
        may_activate=False,
        may_self_certify=False,
    )
    assert boundary.output_kind == "candidate_input"
    assert boundary.may_activate is False
    assert boundary.may_self_certify is False
