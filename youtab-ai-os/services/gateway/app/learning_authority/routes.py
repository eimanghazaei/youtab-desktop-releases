"""Fail-closed owner routes for the canonical Learning adoption ledger.

These endpoints record authority only. They never train a model, activate an
artifact in an Engine, or mint an execution receipt. Database RLS additionally
requires the dedicated adoption identity; the normal HTTP runtime therefore
cannot turn a stolen admin session into production Learning authority.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from app.auth.dependencies import require_role
from app.auth.step_up_dep import require_step_up
from app.auth.step_up_models import SCOPE_LEARNING_ADOPTION, SCOPE_LEARNING_VERIFICATION
from app.core.settings import get_settings
from app.db.database import (
    LearningAdoptionSessionLocal,
    LearningProducerSessionLocal,
    LearningVerifierSessionLocal,
    SessionLocal,
)
from app.db.learning_adoption_models import (
    LearningAdoptionEvent,
    LearningAdoptionStream,
    LearningCandidate,
    LearningContributionLineage,
    LearningEligibilityReceipt,
    LearningEvaluation,
    LearningEvidence,
    LearningRightsEvent,
)
from app.db.principal_context import DatabasePrincipalContext, apply_database_principal
from app.learning_authority.contracts import (
    AdoptionRequest,
    BindingKey,
    RevokeRequest,
    RightsLifecycleRequest,
    RollbackRequest,
    semantic_digest,
)
from app.learning_authority.internal_transport import call_internal_authority
from app.learning_authority.policy import (
    LearningPolicy,
    ObligationEvidenceRule,
    authenticated_learning_evidence_resolver,
)
from app.learning_authority.rights import RightsLifecycleService, candidate_rights_are_current
from app.learning_authority.schemas import (
    AdoptBody,
    AuthorityEventResponse,
    BindingResponse,
    CandidateIntakeBody,
    EligibilityBody,
    EvaluationBody,
    EvidenceBody,
    IntakeResponse,
    RevokeBody,
    RightsLifecycleBody,
    RightsLifecycleResponse,
    RollbackBody,
)
from app.learning_authority.service import (
    LearningAuthorityError,
    LearningAuthorityModels,
    LearningAuthorityService,
)
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

router = APIRouter(prefix="/v1/superadmin/learning-adoption", tags=["learning-adoption"])

LEARNING_ADOPTION_DB_ROLE = "youtab_learning_adoption"
LEARNING_PRODUCER_DB_ROLE = "youtab_learning_producer"
LEARNING_VERIFIER_DB_ROLE = "youtab_learning_verifier"
LEARNING_ADOPTION_POLICY = LearningPolicy(
    policy_epoch="wp13-learning-adoption-v1",
    required_obligation_ids=(
        "artifact_identity_verified",
        "independent_evaluation_passed",
        "rights_and_provenance_current",
        "rollback_plan_verified",
    ),
    obligation_evidence_rules=(
        ObligationEvidenceRule(
            obligation_id="artifact_identity_verified",
            evidence_types=("artifact_identity_receipt",),
            epistemic_classes=("tool_result", "verified_fact"),
            issuer_types=("deterministic",),
            source_prefixes=("receipt://artifact-verifier/",),
        ),
        ObligationEvidenceRule(
            obligation_id="independent_evaluation_passed",
            evidence_types=("independent_evaluation_receipt",),
            epistemic_classes=("tool_result", "verified_fact"),
            issuer_types=("deterministic",),
            source_prefixes=("receipt://evaluation-verifier/",),
        ),
        ObligationEvidenceRule(
            obligation_id="rights_and_provenance_current",
            evidence_types=("rights_authority_receipt",),
            epistemic_classes=("verified_fact",),
            issuer_types=("authority",),
            source_prefixes=("authority://learning-rights/",),
        ),
        ObligationEvidenceRule(
            obligation_id="rollback_plan_verified",
            evidence_types=("rollback_verification_receipt",),
            epistemic_classes=("tool_result", "verified_fact"),
            issuer_types=("deterministic",),
            source_prefixes=("receipt://rollback-verifier/",),
        ),
    ),
)

_MODELS = LearningAuthorityModels(
    candidate=LearningCandidate,
    evidence=LearningEvidence,
    evaluation=LearningEvaluation,
    eligibility=LearningEligibilityReceipt,
    stream=LearningAdoptionStream,
    adoption_event=LearningAdoptionEvent,
)


def db() -> Iterator[Session]:
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def adoption_db() -> Iterator[Session]:
    """Yield only the separately provisioned mutation authority session."""

    if LearningAdoptionSessionLocal is None:
        raise HTTPException(status_code=503, detail="learning_adoption_authority_unavailable")
    session = LearningAdoptionSessionLocal()
    try:
        yield session
    finally:
        session.close()


def verifier_db() -> Iterator[Session]:
    """Yield only the independent evidence-verifier identity."""

    if LearningVerifierSessionLocal is None:
        raise HTTPException(status_code=503, detail="learning_verifier_authority_unavailable")
    session = LearningVerifierSessionLocal()
    try:
        yield session
    finally:
        session.close()


def verifier_db_or_remote() -> Iterator[Session | None]:
    """Use local verifier DB only inside its authority process; Gateway proxies."""

    if LearningVerifierSessionLocal is None:
        yield None
        return
    yield from verifier_db()


def producer_db() -> Iterator[Session]:
    """Yield only candidate-intake authority, never evidence signing authority."""

    if LearningProducerSessionLocal is None:
        raise HTTPException(status_code=503, detail="learning_producer_authority_unavailable")
    session = LearningProducerSessionLocal()
    try:
        yield session
    finally:
        session.close()


def producer_db_or_remote() -> Iterator[Session | None]:
    """Use local producer DB only inside its authority process; Gateway proxies."""

    if LearningProducerSessionLocal is None:
        yield None
        return
    yield from producer_db()


def _remote_authority(
    operation: str,
    body: Any,
    actor: dict[str, Any],
    *,
    expected_object_id: str,
    tenant_id: str,
    producer: bool = False,
) -> IntakeResponse:
    settings = get_settings()
    service_url = (
        settings.learning_producer_service_url
        if producer
        else settings.learning_verifier_service_url
    )
    service_key = (
        settings.learning_producer_service_key
        if producer
        else settings.learning_verifier_service_key
    )
    audience = "producer" if producer else "verifier"
    result = call_internal_authority(
        service_url=service_url,
        service_key=service_key,
        audience=audience,
        operation=operation,
        body=body.model_dump(mode="json"),
        actor=actor,
    )
    response = IntakeResponse.model_validate(result)
    if response.object_id != expected_object_id:
        raise HTTPException(status_code=502, detail="learning_authority_response_identity_mismatch")
    expected_state = {
        "candidates": "quarantined",
        "evidence": "recorded",
        "evaluations": body.evaluation.verdict.db_value if operation == "evaluations" else "",
        "eligibility": "eligible",
    }.get(operation)
    if (
        expected_state is None
        or response.authority_state != expected_state
        or response.training_started
    ):
        raise HTTPException(status_code=502, detail="learning_authority_response_state_mismatch")
    _verify_remote_postcondition(
        operation=operation,
        body=body,
        tenant_id=tenant_id,
        actor=actor,
    )
    return response


def _verify_remote_postcondition(
    *, operation: str, body: Any, tenant_id: str, actor: dict[str, Any]
) -> None:
    """Prove the authority service committed the exact requested semantics.

    An authenticated HTTP response is not itself durable completion evidence.
    Gateway therefore checks the complete request projection and every required
    durable side effect through its read-only side of the adoption identity
    before reporting success.  This identity can observe the authority ledger
    but cannot manufacture producer/verifier rows.
    """

    if operation not in {"candidates", "evidence", "evaluations", "eligibility"}:
        raise HTTPException(status_code=503, detail="learning_authority_postcondition_unavailable")
    if LearningAdoptionSessionLocal is None:
        raise HTTPException(status_code=503, detail="learning_authority_postcondition_unavailable")
    session = LearningAdoptionSessionLocal()
    try:
        _bind_principal(session, tenant_id=tenant_id, actor=actor)
        _require_adoption_database_identity(session)
        if operation == "candidates":
            _verify_candidate_postcondition(session, body, actor)
        elif operation == "evidence":
            _verify_evidence_postcondition(session, body)
        elif operation == "evaluations":
            _verify_evaluation_postcondition(session, body)
        else:
            _verify_eligibility_postcondition(session, body)
    finally:
        session.close()


def _postcondition_unverified() -> HTTPException:
    return HTTPException(status_code=502, detail="learning_authority_postcondition_unverified")


def _require_exact_row(
    session: Session, model: type[Any], object_id: str, expected: dict[str, Any]
) -> Any:
    row = session.get(model, object_id)
    if row is None or any(
        getattr(row, field, object()) != value for field, value in expected.items()
    ):
        raise _postcondition_unverified()
    return row


def _verify_candidate_postcondition(
    session: Session, body: CandidateIntakeBody, actor: dict[str, Any]
) -> None:
    candidate = body.candidate
    candidate_values = candidate.model_dump()
    metadata = candidate_values.pop("metadata")
    _require_exact_row(
        session,
        LearningCandidate,
        candidate.candidate_id,
        {**candidate_values, "metadata_json": metadata, "initial_state": "quarantined"},
    )
    event_actor = _event_actor(actor)
    batch_digest = _contribution_batch_digest(body)
    for contribution_sequence, contribution in enumerate(
        body.contributions, start=body.contribution_batch_offset
    ):
        payload = contribution.model_dump(mode="json")
        contribution_digest = semantic_digest({"candidate_id": candidate.candidate_id, **payload})
        _require_exact_row(
            session,
            LearningContributionLineage,
            contribution.contribution_id,
            {
                "contribution_id": contribution.contribution_id,
                "tenant_id": candidate.tenant_id,
                "candidate_id": candidate.candidate_id,
                "source_kind": contribution.source_kind,
                "source_ref": contribution.source_ref,
                "source_digest": contribution.source_digest,
                "epistemic_class": contribution.epistemic_class,
                "rights_basis": contribution.rights_basis,
                "consent_ref": contribution.consent_ref,
                "contribution_digest": contribution_digest,
                "contribution_sequence": contribution_sequence,
                "contribution_batch_offset": body.contribution_batch_offset,
                "contribution_batch_length": len(body.contributions),
                "contribution_batch_digest": batch_digest,
            },
        )
        rights_payload = {
            "tenant_id": candidate.tenant_id,
            "contribution_id": contribution.contribution_id,
            "event_kind": "grant",
            "authority_ref": contribution.authority_ref,
            **event_actor,
            "effective_at": contribution.effective_at.isoformat(),
        }
        rights_event_id = f"rights-{semantic_digest(rights_payload)[:32]}"
        _require_exact_row(
            session,
            LearningRightsEvent,
            rights_event_id,
            {
                "rights_event_id": rights_event_id,
                **{key: value for key, value in rights_payload.items() if key != "effective_at"},
                "event_digest": semantic_digest(rights_payload),
                "reason": "governed candidate intake rights grant",
                "effective_at": contribution.effective_at,
            },
        )


def _contribution_values(candidate_id: str, contribution: Any) -> tuple[dict[str, Any], str]:
    payload = contribution.model_dump(mode="json")
    digest = semantic_digest({"candidate_id": candidate_id, **payload})
    return payload, digest


def _contribution_batch_digest(body: CandidateIntakeBody) -> str:
    digests = [
        _contribution_values(body.candidate.candidate_id, contribution)[1]
        for contribution in body.contributions
    ]
    return digests[0] if len(digests) == 1 else semantic_digest({"contributions": digests})


def _plan_contribution_batch(
    body: CandidateIntakeBody,
    *,
    durable_count: int,
    existing_by_id: dict[str, Any],
    durable_slice: list[Any],
) -> tuple[tuple[Any, ...], int]:
    """Bind a bounded batch to its exact immutable durable sequence slice."""

    offset = body.contribution_batch_offset
    if offset > durable_count:
        raise LearningAuthorityError("contribution_batch_gap_retryable")

    batch_ids = [str(item.contribution_id) for item in body.contributions]
    if len(set(batch_ids)) != len(batch_ids):
        raise LearningAuthorityError("contribution_batch_duplicate_id")

    for contribution in body.contributions:
        payload, contribution_digest = _contribution_values(
            body.candidate.candidate_id, contribution
        )
        old = existing_by_id.get(contribution.contribution_id)
        if old is None:
            continue
        expected = {
            "tenant_id": body.candidate.tenant_id,
            "candidate_id": body.candidate.candidate_id,
            "source_kind": contribution.source_kind,
            "source_ref": contribution.source_ref,
            "source_digest": contribution.source_digest,
            "epistemic_class": contribution.epistemic_class,
            "rights_basis": contribution.rights_basis,
            "consent_ref": contribution.consent_ref,
            "contribution_digest": contribution_digest,
        }
        if any(getattr(old, name, object()) != value for name, value in expected.items()):
            raise LearningAuthorityError("contribution_id_conflict")

    if offset < durable_count:
        end = offset + len(body.contributions)
        if end > durable_count:
            raise LearningAuthorityError("contribution_batch_offset_stale_retryable")
        batch_digest = _contribution_batch_digest(body)
        if (
            len(durable_slice) != len(body.contributions)
            or [int(row.contribution_sequence) for row in durable_slice] != list(range(offset, end))
            or any(int(row.contribution_batch_offset) != offset for row in durable_slice)
            or any(
                int(row.contribution_batch_length) != len(body.contributions)
                for row in durable_slice
            )
            or any(str(row.contribution_batch_digest) != batch_digest for row in durable_slice)
            or batch_ids != [str(row.contribution_id) for row in durable_slice]
        ):
            raise LearningAuthorityError("contribution_batch_idempotency_mismatch")
        return (), end

    # A new batch is an append. Existing IDs at the tail would reuse immutable
    # sequence positions and are refused even if their payloads match.
    if any(contribution_id in existing_by_id for contribution_id in batch_ids):
        raise LearningAuthorityError("contribution_batch_idempotency_mismatch")
    return body.contributions, durable_count + len(body.contributions)


def _verify_evidence_postcondition(session: Session, body: EvidenceBody) -> None:
    evidence = body.evidence
    _require_exact_row(
        session,
        LearningEvidence,
        evidence.evidence_id,
        evidence.model_dump(),
    )


def _verify_evaluation_postcondition(session: Session, body: EvaluationBody) -> None:
    decision = body.evaluation
    candidate = _require_exact_row(
        session,
        LearningCandidate,
        decision.candidate_id,
        {"candidate_id": decision.candidate_id, "tenant_id": decision.tenant_id},
    )
    evidence_rows: list[Any] = []
    for reference in decision.evidence:
        row = _require_exact_row(
            session,
            LearningEvidence,
            reference.evidence_id,
            {
                **reference.model_dump(),
                "tenant_id": decision.tenant_id,
                "candidate_id": decision.candidate_id,
            },
        )
        evidence_rows.append(row)
    authoritative_evidence = [
        {
            "evidence_id": row.evidence_id,
            "evidence_type": row.evidence_type,
            "epistemic_class": row.epistemic_class,
            "evidence_digest": row.evidence_digest,
            "source_ref": row.source_ref,
            "source_digest": row.source_digest,
            "issuer_id": row.issuer_id,
            "obligations": sorted(row.detail.get("obligations", [])),
        }
        for row in sorted(evidence_rows, key=lambda item: item.evidence_id)
    ]
    evaluation_bundle_digest = semantic_digest(
        {"decision": decision.model_dump(mode="json"), "evidence": authoritative_evidence}
    )
    _require_exact_row(
        session,
        LearningEvaluation,
        decision.evaluation_id,
        {
            "evaluation_id": decision.evaluation_id,
            "tenant_id": decision.tenant_id,
            "candidate_id": decision.candidate_id,
            "artifact_digest": candidate.artifact_digest,
            "evaluation_bundle_digest": evaluation_bundle_digest,
            "obligation_set_digest": LEARNING_ADOPTION_POLICY.obligation_set_digest,
            "verdict": decision.verdict.db_value,
            "evaluator_type": decision.evaluator_type,
            "evaluator_id": decision.evaluator_id,
            "producer_principal_id": decision.producer_principal_id,
            "independent": decision.evaluator_id != decision.producer_principal_id,
            "policy_epoch": LEARNING_ADOPTION_POLICY.policy_epoch,
            "engine_identity": decision.engine_identity,
            "receipt_refs": [reference.evidence_id for reference in decision.evidence],
            "evaluated_at": decision.evaluated_at,
        },
    )


def _verify_eligibility_postcondition(session: Session, body: EligibilityBody) -> None:
    request = body.eligibility
    candidate = _require_exact_row(
        session,
        LearningCandidate,
        request.candidate_id,
        {"candidate_id": request.candidate_id, "tenant_id": request.tenant_id},
    )
    _require_exact_row(
        session,
        LearningEvaluation,
        request.evaluation_id,
        {
            "evaluation_id": request.evaluation_id,
            "tenant_id": request.tenant_id,
            "candidate_id": request.candidate_id,
            "artifact_digest": candidate.artifact_digest,
            "verdict": "pass",
            "independent": True,
            "policy_epoch": LEARNING_ADOPTION_POLICY.policy_epoch,
            "obligation_set_digest": LEARNING_ADOPTION_POLICY.obligation_set_digest,
        },
    )
    _require_exact_row(
        session,
        LearningEligibilityReceipt,
        request.eligibility_id,
        {**request.model_dump(), "policy_epoch": LEARNING_ADOPTION_POLICY.policy_epoch},
    )


def _require_tenant_authority(*, tenant_id: str, actor: dict[str, Any]) -> None:
    """Refuse confused-deputy tenant selection before binding the RLS context."""

    if actor.get("tenant_id") != tenant_id:
        raise HTTPException(status_code=403, detail="learning_adoption_tenant_authority_mismatch")


def _bind_principal(session: Session, *, tenant_id: str, actor: dict[str, Any]) -> None:
    _require_tenant_authority(tenant_id=tenant_id, actor=actor)
    principal_type = actor.get("principal_type", "user")
    apply_database_principal(
        session,
        DatabasePrincipalContext(
            tenant_id=tenant_id,
            user_id=(str(actor["user_id"]) if principal_type == "user" else ""),
            agent_id=(str(actor["user_id"]) if principal_type in {"agent", "system"} else ""),
        ),
    )


def _require_adoption_database_identity(session: Session) -> None:
    if session.get_bind().dialect.name != "postgresql":
        raise HTTPException(status_code=503, detail="learning_adoption_requires_postgresql")
    # ``current_user`` is a PostgreSQL keyword, not a callable SQL function.
    # Reading the server identity is the final independent authority check;
    # application/JWT prose cannot substitute for this value.
    current = session.execute(text("SELECT current_user")).scalar_one()
    if current != LEARNING_ADOPTION_DB_ROLE:
        raise HTTPException(status_code=503, detail="learning_adoption_authority_unavailable")


def _require_verifier_database_identity(session: Session) -> None:
    if session.get_bind().dialect.name != "postgresql":
        raise HTTPException(status_code=503, detail="learning_verification_requires_postgresql")
    current = session.execute(text("SELECT current_user")).scalar_one()
    if current != LEARNING_VERIFIER_DB_ROLE:
        raise HTTPException(status_code=503, detail="learning_verifier_authority_unavailable")


def _require_producer_database_identity(session: Session) -> None:
    if session.get_bind().dialect.name != "postgresql":
        raise HTTPException(status_code=503, detail="learning_producer_requires_postgresql")
    current = session.execute(text("SELECT current_user")).scalar_one()
    if current != LEARNING_PRODUCER_DB_ROLE:
        raise HTTPException(status_code=503, detail="learning_producer_authority_unavailable")


def _rights_are_current(session: Session, tenant_id: str, candidate_id: str) -> bool:
    return candidate_rights_are_current(session, tenant_id, candidate_id)


def _service(session: Session) -> LearningAuthorityService:
    evidence_resolver = authenticated_learning_evidence_resolver(
        keyring=get_settings().learning_evidence_keyring(), policy=LEARNING_ADOPTION_POLICY
    )
    return LearningAuthorityService(
        session,
        _MODELS,
        rights_resolver=lambda t, c: _rights_are_current(session, t, c),
        evidence_resolver=evidence_resolver,
    )


def _authority_digest(actor: dict[str, Any], binding: BindingKey) -> str:
    return semantic_digest(
        {
            "actor_principal_id": _actor_principal(actor),
            "actor_principal_type": actor.get("principal_type", "user"),
            "actor_role": actor["role"],
            "binding": binding.model_dump(mode="json"),
            "policy_epoch": LEARNING_ADOPTION_POLICY.policy_epoch,
            "step_up_scope": SCOPE_LEARNING_ADOPTION,
        }
    )


def _event_actor(actor: dict[str, Any]) -> dict[str, str | None]:
    if actor.get("principal_type") in {"agent", "system"}:
        prefix = actor["principal_type"]
        return {"actor_user_id": None, "actor_agent_id": f"{prefix}:{actor['user_id']}"}
    return {"actor_user_id": str(actor["user_id"]), "actor_agent_id": None}


def _response(event: Any) -> AuthorityEventResponse:
    return AuthorityEventResponse(
        event_id=event.event_id,
        event_kind=event.event_kind,
        sequence=event.sequence,
        event_hash=event.event_hash,
    )


def _run_mutation(
    session: Session, binding: BindingKey, actor: dict[str, Any], operation: Any
) -> AuthorityEventResponse:
    _bind_principal(session, tenant_id=binding.tenant_id, actor=actor)
    _require_adoption_database_identity(session)
    try:
        event = operation(_service(session))
        # RLS principal settings are transaction-local.  Committing clears
        # them and expires ORM rows, so reading ``event`` after commit can
        # issue a refresh that correctly sees no row and raises
        # ObjectDeletedError.  Materialize the response while the authority
        # transaction is still active, then commit that exact result.
        response = _response(event)
        session.commit()
    except PermissionError as exc:
        session.rollback()
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except LearningAuthorityError as exc:
        session.rollback()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return response


def _actor_principal(actor: dict[str, Any]) -> str:
    if actor.get("principal_type") == "system":
        return f"system:{actor['user_id']}"
    if actor.get("principal_type") == "agent":
        return f"agent:{actor['user_id']}"
    return f"user:{actor['user_id']}"


def _run_verifier_mutation(
    session: Session,
    *,
    tenant_id: str,
    actor: dict[str, Any],
    operation: Any,
    response: Any,
) -> Any:
    _bind_principal(session, tenant_id=tenant_id, actor=actor)
    _require_verifier_database_identity(session)
    try:
        result = operation(_service(session))
        # As above, the verifier's RLS scope disappears at commit.  Convert
        # the ORM row into the route response before commit rather than
        # allowing response serialization to refresh an expired, now-hidden
        # row afterwards.
        rendered = response(result)
        session.commit()
        return rendered
    except (LearningAuthorityError, ValueError) as exc:
        session.rollback()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except PermissionError as exc:
        session.rollback()
        raise HTTPException(status_code=403, detail=str(exc)) from exc


def _run_rights_mutation(
    session: Session, request: RightsLifecycleRequest, actor: dict[str, Any]
) -> RightsLifecycleResponse:
    _bind_principal(session, tenant_id=request.tenant_id, actor=actor)
    # Rights withdrawal is an adoption-authority operation, not evidence
    # verification.  The verifier must only observe this state; otherwise the
    # evidence signer could manufacture the obligation that it certifies.
    _require_adoption_database_identity(session)
    try:
        result = RightsLifecycleService(session).record(request)
        response = RightsLifecycleResponse(
            event_id=result.rights_event_id,
            event_kind=result.event_kind,
            contribution_id=result.contribution_id,
            event_digest=result.event_digest,
            effective_at=result.effective_at,
        )
        session.commit()
        return response
    except PermissionError as exc:
        session.rollback()
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except (IntegrityError, LearningAuthorityError, ValueError) as exc:
        session.rollback()
        detail = "rights_event_conflict" if isinstance(exc, IntegrityError) else str(exc)
        raise HTTPException(status_code=409, detail=detail) from exc


def _run_producer_mutation(
    session: Session,
    *,
    tenant_id: str,
    actor: dict[str, Any],
    operation: Any,
    response: Any,
) -> Any:
    _bind_principal(session, tenant_id=tenant_id, actor=actor)
    _require_producer_database_identity(session)
    try:
        result = operation(_service(session))
        rendered = response(result)
        session.commit()
        return rendered
    except (LearningAuthorityError, ValueError) as exc:
        session.rollback()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except PermissionError as exc:
        session.rollback()
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@router.post("/candidates", response_model=IntakeResponse)
def register_candidate(
    body: CandidateIntakeBody,
    actor: dict = Depends(require_role("super_admin")),
    _step_up: dict = Depends(require_step_up(SCOPE_LEARNING_VERIFICATION)),
    session: Session | None = Depends(producer_db_or_remote),
) -> IntakeResponse:
    candidate = body.candidate
    principal = _actor_principal(actor)
    if candidate.tenant_id != actor["tenant_id"]:
        raise HTTPException(status_code=403, detail="candidate_tenant_authority_mismatch")
    if candidate.producer_principal_id != principal:
        raise HTTPException(
            status_code=403, detail="candidate_producer_must_be_authenticated_actor"
        )
    if session is None:
        return _remote_authority(
            "candidates",
            body,
            actor,
            expected_object_id=candidate.candidate_id,
            tenant_id=candidate.tenant_id,
            producer=True,
        )

    def operation(service: LearningAuthorityService) -> Any:
        # The authenticated super-admin authorizes registration on behalf of
        # the declared owner; these transaction-local values let FORCE RLS
        # check that exact owner tuple rather than trusting request SQL.
        apply_database_principal(
            session,
            DatabasePrincipalContext(
                tenant_id=candidate.tenant_id,
                owner_type=candidate.owner_type,
                user_id=(candidate.owner_user_id or str(actor["user_id"])),
                project_id=candidate.owner_project_id,
                agent_id=candidate.owner_agent_id,
            ),
        )
        # Serialize batches without UPDATE authority.  The producer role is
        # intentionally SELECT+INSERT-only, so a row-level ``FOR UPDATE`` lock
        # would violate the process boundary. PostgreSQL transaction advisory
        # locks preserve that least-privilege contract and release on commit or
        # rollback.
        if session.get_bind().dialect.name == "postgresql":
            session.execute(
                text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"),
                {"key": f"{candidate.tenant_id}|{candidate.candidate_id}|contributions"},
            )
        row = service.register_candidate(candidate)
        durable_count = int(
            session.query(
                func.coalesce(func.max(LearningContributionLineage.contribution_sequence), -1) + 1
            )
            .filter(
                LearningContributionLineage.candidate_id == candidate.candidate_id,
                LearningContributionLineage.tenant_id == candidate.tenant_id,
            )
            .scalar()
        )
        batch_ids = [str(item.contribution_id) for item in body.contributions]
        conflicting_rows = (
            session.query(LearningContributionLineage)
            .filter(
                LearningContributionLineage.candidate_id == candidate.candidate_id,
                LearningContributionLineage.tenant_id == candidate.tenant_id,
                LearningContributionLineage.contribution_id.in_(batch_ids),
            )
            .all()
        )
        durable_slice: list[Any] = []
        if body.contribution_batch_offset < durable_count:
            durable_slice = (
                session.query(LearningContributionLineage)
                .filter(
                    LearningContributionLineage.candidate_id == candidate.candidate_id,
                    LearningContributionLineage.tenant_id == candidate.tenant_id,
                    LearningContributionLineage.contribution_sequence
                    >= body.contribution_batch_offset,
                    LearningContributionLineage.contribution_sequence
                    < body.contribution_batch_offset + len(body.contributions),
                )
                .order_by(LearningContributionLineage.contribution_sequence.asc())
                .limit(len(body.contributions))
                .all()
            )
        pending, _next_offset = _plan_contribution_batch(
            body,
            durable_count=durable_count,
            existing_by_id={str(row.contribution_id): row for row in conflicting_rows},
            durable_slice=durable_slice,
        )
        batch_digest = _contribution_batch_digest(body)
        for contribution_sequence, contribution in enumerate(
            pending, start=body.contribution_batch_offset
        ):
            payload, contribution_digest = _contribution_values(
                candidate.candidate_id, contribution
            )
            session.add(
                LearningContributionLineage(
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
                    contribution_sequence=contribution_sequence,
                    contribution_batch_offset=body.contribution_batch_offset,
                    contribution_batch_length=len(body.contributions),
                    contribution_batch_digest=batch_digest,
                )
            )
            session.flush()
            rights_payload = {
                "tenant_id": candidate.tenant_id,
                "contribution_id": contribution.contribution_id,
                "event_kind": "grant",
                "authority_ref": contribution.authority_ref,
                **_event_actor(actor),
                "effective_at": contribution.effective_at.isoformat(),
            }
            session.add(
                LearningRightsEvent(
                    rights_event_id=f"rights-{semantic_digest(rights_payload)[:32]}",
                    **{k: v for k, v in rights_payload.items() if k != "effective_at"},
                    event_digest=semantic_digest(rights_payload),
                    reason="governed candidate intake rights grant",
                    effective_at=contribution.effective_at,
                )
            )
        session.flush()
        return row

    return _run_producer_mutation(
        session,
        tenant_id=candidate.tenant_id,
        actor=actor,
        operation=operation,
        response=lambda result: IntakeResponse(
            object_id=result.candidate_id, authority_state="quarantined"
        ),
    )


@router.post("/evidence", response_model=IntakeResponse)
def record_evidence(
    body: EvidenceBody,
    actor: dict = Depends(require_role("super_admin")),
    _step_up: dict = Depends(require_step_up(SCOPE_LEARNING_VERIFICATION)),
    session: Session | None = Depends(verifier_db_or_remote),
) -> IntakeResponse:
    evidence = body.evidence
    if evidence.tenant_id != actor["tenant_id"]:
        raise HTTPException(status_code=403, detail="evidence_tenant_authority_mismatch")
    if evidence.issuer_id != _actor_principal(actor):
        raise HTTPException(status_code=403, detail="evidence_issuer_must_be_authenticated_actor")
    if session is None:
        return _remote_authority(
            "evidence",
            body,
            actor,
            expected_object_id=evidence.evidence_id,
            tenant_id=evidence.tenant_id,
        )
    return _run_verifier_mutation(
        session,
        tenant_id=evidence.tenant_id,
        actor=actor,
        operation=lambda service: service.record_evidence(evidence),
        response=lambda result: IntakeResponse(
            object_id=result.evidence_id, authority_state="recorded"
        ),
    )


@router.post("/evaluations", response_model=IntakeResponse)
def record_evaluation(
    body: EvaluationBody,
    actor: dict = Depends(require_role("super_admin")),
    _step_up: dict = Depends(require_step_up(SCOPE_LEARNING_VERIFICATION)),
    session: Session | None = Depends(verifier_db_or_remote),
) -> IntakeResponse:
    decision = body.evaluation
    principal = _actor_principal(actor)
    if decision.tenant_id != actor["tenant_id"] or decision.evaluator_id != principal:
        raise HTTPException(status_code=403, detail="evaluation_authority_mismatch")
    if decision.producer_principal_id == principal:
        raise HTTPException(status_code=403, detail="producer_cannot_self_verify")
    if session is None:
        return _remote_authority(
            "evaluations",
            body,
            actor,
            expected_object_id=decision.evaluation_id,
            tenant_id=decision.tenant_id,
        )
    return _run_verifier_mutation(
        session,
        tenant_id=decision.tenant_id,
        actor=actor,
        operation=lambda service: service.record_evaluation(decision, LEARNING_ADOPTION_POLICY),
        response=lambda result: IntakeResponse(
            object_id=result.evaluation_id, authority_state=result.verdict
        ),
    )


@router.post("/eligibility", response_model=IntakeResponse)
def issue_eligibility(
    body: EligibilityBody,
    actor: dict = Depends(require_role("super_admin")),
    _step_up: dict = Depends(require_step_up(SCOPE_LEARNING_VERIFICATION)),
    session: Session | None = Depends(verifier_db_or_remote),
) -> IntakeResponse:
    request = body.eligibility
    principal = _actor_principal(actor)
    if request.tenant_id != actor["tenant_id"] or request.issued_by != principal:
        raise HTTPException(status_code=403, detail="eligibility_authority_mismatch")
    if session is None:
        return _remote_authority(
            "eligibility",
            body,
            actor,
            expected_object_id=request.eligibility_id,
            tenant_id=request.tenant_id,
        )
    return _run_verifier_mutation(
        session,
        tenant_id=request.tenant_id,
        actor=actor,
        operation=lambda service: service.issue_eligibility(request, LEARNING_ADOPTION_POLICY),
        response=lambda result: IntakeResponse(
            object_id=result.eligibility_id, authority_state="eligible"
        ),
    )


@router.post("/rights-events", response_model=RightsLifecycleResponse)
def record_rights_lifecycle(
    body: RightsLifecycleBody,
    actor: dict = Depends(require_role("super_admin")),
    _step_up: dict = Depends(require_step_up(SCOPE_LEARNING_VERIFICATION)),
    session: Session = Depends(adoption_db),
) -> RightsLifecycleResponse:
    if body.tenant_id != actor["tenant_id"]:
        raise HTTPException(status_code=403, detail="rights_tenant_authority_mismatch")
    request = RightsLifecycleRequest(**body.model_dump(), **_event_actor(actor))
    return _run_rights_mutation(session, request, actor)


@router.post("/adopt", response_model=AuthorityEventResponse)
def adopt(
    body: AdoptBody,
    actor: dict = Depends(require_role("super_admin")),
    _step_up: dict = Depends(require_step_up(SCOPE_LEARNING_ADOPTION)),
    session: Session = Depends(adoption_db),
) -> AuthorityEventResponse:
    request = AdoptionRequest(
        **body.model_dump(),
        **_event_actor(actor),
        authority_snapshot_digest=_authority_digest(actor, body.binding),
    )
    return _run_mutation(
        session,
        body.binding,
        actor,
        lambda service: service.adopt(request, LEARNING_ADOPTION_POLICY),
    )


@router.post("/rollback", response_model=AuthorityEventResponse)
def rollback(
    body: RollbackBody,
    actor: dict = Depends(require_role("super_admin")),
    _step_up: dict = Depends(require_step_up(SCOPE_LEARNING_ADOPTION)),
    session: Session = Depends(adoption_db),
) -> AuthorityEventResponse:
    request = RollbackRequest(
        **body.model_dump(),
        **_event_actor(actor),
        authority_snapshot_digest=_authority_digest(actor, body.binding),
    )
    return _run_mutation(
        session,
        body.binding,
        actor,
        lambda service: service.rollback(request, LEARNING_ADOPTION_POLICY),
    )


@router.post("/revoke", response_model=AuthorityEventResponse)
def revoke(
    body: RevokeBody,
    actor: dict = Depends(require_role("super_admin")),
    _step_up: dict = Depends(require_step_up(SCOPE_LEARNING_ADOPTION)),
    session: Session = Depends(adoption_db),
) -> AuthorityEventResponse:
    request = RevokeRequest(
        **body.model_dump(),
        **_event_actor(actor),
        authority_snapshot_digest=_authority_digest(actor, body.binding),
    )
    return _run_mutation(
        session,
        body.binding,
        actor,
        lambda service: service.revoke(request, LEARNING_ADOPTION_POLICY),
    )


@router.get("/binding", response_model=BindingResponse)
def resolve_binding(
    tenant_id: str,
    product_id: str,
    learning_plane: str,
    binding_key: str,
    actor: dict = Depends(require_role("super_admin")),
    session: Session = Depends(db),
) -> BindingResponse:
    binding = BindingKey(
        tenant_id=tenant_id,
        product_id=product_id,
        learning_plane=learning_plane,
        binding_key=binding_key,
    )
    _bind_principal(session, tenant_id=tenant_id, actor=actor)
    try:
        event = _service(session).resolve_binding(binding)
    except (LearningAuthorityError, PermissionError) as exc:
        raise HTTPException(status_code=404, detail="active_learning_binding_not_found") from exc
    return BindingResponse(
        event_id=event.event_id,
        event_kind=event.event_kind,
        sequence=event.sequence,
        candidate_id=event.candidate_id,
        event_hash=event.event_hash,
    )


__all__ = ["router"]
