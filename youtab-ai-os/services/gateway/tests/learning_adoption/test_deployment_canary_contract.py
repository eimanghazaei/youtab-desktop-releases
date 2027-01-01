from types import SimpleNamespace

import pytest
from app.db.learning_adoption_models import LearningCandidate
from app.learning_authority.contracts import BindingKey, CandidateRegistration
from app.learning_authority.deployment_canary import (
    CANARY_BINDING_KEY,
    CANARY_PRODUCER_ID,
    CANARY_TENANT_ID,
    require_reserved_canary,
)
from app.learning_authority.routes import _authority_digest, _event_actor
from app.learning_authority.service import LearningAuthorityError
from sqlalchemy import inspect


def test_reserved_canary_collision_refuses_non_canary_state():
    legitimate = SimpleNamespace(
        candidate_kind="production_probe",
        artifact_ref="artifact://wp13-production-canary/known",
        metadata_json={"reserved_binding": CANARY_BINDING_KEY},
    )
    require_reserved_canary(legitimate, CANARY_BINDING_KEY)

    for unsafe in (
        None,
        SimpleNamespace(
            candidate_kind="adapter",
            artifact_ref="artifact://customer/model",
            metadata_json={},
        ),
    ):
        with pytest.raises(LearningAuthorityError, match="^reserved_canary_binding_collision$"):
            require_reserved_canary(unsafe, CANARY_BINDING_KEY)


def test_transient_real_candidate_collision_is_denied_without_persistence():
    collision = LearningCandidate(
        candidate_id="forbidden-collision",
        tenant_id=CANARY_TENANT_ID,
        product_id="simorgh",
        owner_type="agent",
        owner_agent_id=CANARY_PRODUCER_ID,
        learning_plane="adapter",
        candidate_kind="adapter",
        artifact_ref="artifact://non-canary/forbidden-collision",
        artifact_digest="0" * 64,
        provenance_digest="0" * 64,
        producer_principal_id=f"agent:{CANARY_PRODUCER_ID}",
        metadata_json={"reserved_binding": CANARY_BINDING_KEY},
    )

    assert inspect(collision).transient
    with pytest.raises(LearningAuthorityError, match="^reserved_canary_binding_collision$"):
        require_reserved_canary(collision, CANARY_BINDING_KEY)
    assert inspect(collision).transient


def test_canary_scope_satisfies_canonical_agent_owned_contracts():
    binding = BindingKey(
        tenant_id=CANARY_TENANT_ID,
        product_id="simorgh",
        learning_plane="adapter",
        binding_key=CANARY_BINDING_KEY,
    )
    candidate = CandidateRegistration(
        candidate_id="wp13-probe-contract",
        tenant_id=binding.tenant_id,
        product_id=binding.product_id,
        owner_type="agent",
        owner_agent_id=CANARY_PRODUCER_ID,
        learning_plane=binding.learning_plane,
        candidate_kind="production_probe",
        artifact_ref="artifact://wp13-production-canary/contract",
        artifact_digest="a" * 64,
        provenance_digest="b" * 64,
        producer_principal_id=f"agent:{CANARY_PRODUCER_ID}",
        metadata={"reserved_binding": binding.binding_key},
    )

    assert candidate.owner_type == "agent"
    assert candidate.owner_agent_id == CANARY_PRODUCER_ID


def test_agent_canary_attribution_cannot_alias_a_user_principal():
    binding = BindingKey(
        tenant_id="platform",
        product_id="simorgh",
        learning_plane="adapter",
        binding_key=CANARY_BINDING_KEY,
    )
    agent = {
        "user_id": "deployment-probe-producer",
        "role": "deployment_probe",
        "principal_type": "agent",
    }
    user = {**agent, "principal_type": "user"}

    assert _event_actor(agent) == {
        "actor_user_id": None,
        "actor_agent_id": "agent:deployment-probe-producer",
    }
    assert _authority_digest(agent, binding) != _authority_digest(user, binding)
