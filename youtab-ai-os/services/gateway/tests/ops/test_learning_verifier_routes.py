from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from app.learning_authority import routes
from app.learning_authority.contracts import (
    BindingKey,
    CandidateRegistration,
    EvaluationDecision,
    EvaluationVerdict,
    EvidenceReference,
)
from app.learning_authority.routes import record_evaluation, register_candidate
from app.learning_authority.schemas import (
    AdoptBody,
    CandidateIntakeBody,
    ContributionBody,
    EvaluationBody,
    RevokeBody,
    RollbackBody,
)
from fastapi import HTTPException

DIGEST = "a" * 64


def _candidate(*, producer: str) -> CandidateIntakeBody:
    now = datetime.now(UTC)
    return CandidateIntakeBody(
        candidate=CandidateRegistration(
            candidate_id="candidate-route-a",
            tenant_id="tenant-a",
            product_id="simorgh",
            owner_type="user",
            owner_user_id="producer-a",
            learning_plane="adapter",
            candidate_kind="adapter",
            artifact_ref="artifact://sha256/a",
            artifact_digest=DIGEST,
            provenance_digest="b" * 64,
            producer_principal_id=producer,
            metadata={},
        ),
        contributions=(
            ContributionBody(
                contribution_id="contribution-a",
                source_kind="verified_run",
                source_ref="evidence://run/a",
                source_digest="c" * 64,
                epistemic_class="tool_result",
                rights_basis="owner_consent",
                consent_ref="consent://a",
                authority_ref="authority://owner/a",
                effective_at=now,
            ),
        ),
    )


def test_candidate_producer_is_bound_to_authenticated_actor() -> None:
    with pytest.raises(HTTPException) as exc:
        register_candidate(
            _candidate(producer="user:somebody-else"),
            actor={"tenant_id": "tenant-a", "user_id": "producer-a", "role": "super_admin"},
            _step_up={},
            session=Mock(),
        )
    assert exc.value.status_code == 403
    assert exc.value.detail == "candidate_producer_must_be_authenticated_actor"


def test_producer_cannot_submit_own_pass_evaluation() -> None:
    now = datetime.now(UTC)
    body = EvaluationBody(
        evaluation=EvaluationDecision(
            evaluation_id="evaluation-a",
            tenant_id="tenant-a",
            candidate_id="candidate-a",
            verdict=EvaluationVerdict.FAIL,
            evaluator_type="human",
            evaluator_id="user:producer-a",
            producer_principal_id="user:producer-a",
            evidence=(
                EvidenceReference(
                    evidence_id="evidence-a",
                    evidence_digest=DIGEST,
                    source_ref="receipt://test/a",
                    source_digest="b" * 64,
                    issuer_id="user:producer-a",
                    observed_at=now,
                    valid_until=now + timedelta(hours=1),
                ),
            ),
            evaluated_at=now,
        )
    )
    with pytest.raises(HTTPException) as exc:
        record_evaluation(
            body,
            actor={"tenant_id": "tenant-a", "user_id": "producer-a", "role": "super_admin"},
            _step_up={},
            session=Mock(),
        )
    assert exc.value.status_code == 403
    assert exc.value.detail == "producer_cannot_self_verify"


def test_candidate_intake_requires_at_least_one_rights_bound_contribution() -> None:
    candidate = _candidate(producer="user:producer-a").candidate
    with pytest.raises(ValueError):
        CandidateIntakeBody(candidate=candidate, contributions=())


class _ExpiringRecord:
    def __init__(self, session, **values):
        self._session = session
        self._values = values

    def __getattr__(self, name):
        if self._session.committed:
            raise AssertionError("an RLS-scoped ORM row was read after commit")
        return self._values[name]


class _CommittingSession:
    committed = False

    def commit(self):
        self.committed = True

    def rollback(self):  # pragma: no cover - failure path assertion aid
        raise AssertionError("the successful mutation was rolled back")


def test_verifier_response_is_materialized_before_rls_scope_expires(monkeypatch) -> None:
    session = _CommittingSession()
    row = _ExpiringRecord(session, evidence_id="evidence-a")
    monkeypatch.setattr(routes, "_bind_principal", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(routes, "_require_verifier_database_identity", lambda _session: None)
    monkeypatch.setattr(routes, "_service", lambda _session: object())

    response = routes._run_verifier_mutation(
        session,
        tenant_id="tenant-a",
        actor={"user_id": "verifier-a"},
        operation=lambda _service: row,
        response=lambda result: result.evidence_id,
    )

    assert response == "evidence-a"
    assert session.committed is True


def test_adoption_response_is_materialized_before_rls_scope_expires(monkeypatch) -> None:
    session = _CommittingSession()
    event = _ExpiringRecord(
        session,
        event_id="event-a",
        event_kind="adopt",
        sequence=1,
        event_hash=DIGEST,
    )
    monkeypatch.setattr(routes, "_bind_principal", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(routes, "_require_adoption_database_identity", lambda _session: None)
    monkeypatch.setattr(routes, "_service", lambda _session: object())

    response = routes._run_mutation(
        session,
        SimpleNamespace(tenant_id="tenant-a"),
        {"user_id": "producer-a"},
        lambda _service: event,
    )

    assert response.event_id == "event-a"
    assert response.event_kind == "adopt"
    assert session.committed is True


def _cross_tenant_binding() -> BindingKey:
    return BindingKey(
        tenant_id="tenant-b",
        product_id="simorgh",
        learning_plane="adapter",
        binding_key="production-primary",
    )


def _tenant_a_super_admin() -> dict[str, str]:
    return {
        "tenant_id": "tenant-a",
        "user_id": "admin-a",
        "role": "super_admin",
        "principal_type": "user",
    }


@pytest.mark.parametrize(
    ("route", "body"),
    (
        (
            routes.adopt,
            AdoptBody(
                event_id="event-adopt-a",
                binding=_cross_tenant_binding(),
                candidate_id="candidate-a",
                eligibility_id="eligibility-a",
                expected_generation=0,
                idempotency_key="idempotency-adopt-a",
                reason="cross tenant denial test",
            ),
        ),
        (
            routes.rollback,
            RollbackBody(
                event_id="event-rollback-a",
                binding=_cross_tenant_binding(),
                expected_generation=1,
                exact_target_event_id="event-adopt-a",
                idempotency_key="idempotency-rollback-a",
                reason="cross tenant denial test",
            ),
        ),
        (
            routes.revoke,
            RevokeBody(
                event_id="event-revoke-a",
                binding=_cross_tenant_binding(),
                expected_generation=1,
                idempotency_key="idempotency-revoke-a",
                reason="cross tenant denial test",
            ),
        ),
    ),
    ids=("adopt", "rollback", "revoke"),
)
def test_adoption_mutation_routes_deny_cross_tenant_super_admin_before_rls_binding(
    monkeypatch, route, body
) -> None:
    bind = Mock(side_effect=AssertionError("RLS context must not bind cross-tenant input"))
    identity = Mock(side_effect=AssertionError("DB authority must remain unreachable"))
    service = Mock(side_effect=AssertionError("authority service must remain unreachable"))
    monkeypatch.setattr(routes, "apply_database_principal", bind)
    monkeypatch.setattr(routes, "_require_adoption_database_identity", identity)
    monkeypatch.setattr(routes, "_service", service)

    with pytest.raises(HTTPException) as exc:
        route(body, actor=_tenant_a_super_admin(), _step_up={}, session=Mock())

    assert exc.value.status_code == 403
    assert exc.value.detail == "learning_adoption_tenant_authority_mismatch"
    bind.assert_not_called()
    identity.assert_not_called()
    service.assert_not_called()


def test_resolve_binding_denies_cross_tenant_super_admin_before_rls_binding(
    monkeypatch,
) -> None:
    bind = Mock(side_effect=AssertionError("RLS context must not bind cross-tenant input"))
    service = Mock(side_effect=AssertionError("authority service must remain unreachable"))
    monkeypatch.setattr(routes, "apply_database_principal", bind)
    monkeypatch.setattr(routes, "_service", service)

    with pytest.raises(HTTPException) as exc:
        routes.resolve_binding(
            tenant_id="tenant-b",
            product_id="simorgh",
            learning_plane="adapter",
            binding_key="production-primary",
            actor=_tenant_a_super_admin(),
            session=Mock(),
        )

    assert exc.value.status_code == 403
    assert exc.value.detail == "learning_adoption_tenant_authority_mismatch"
    bind.assert_not_called()
    service.assert_not_called()
