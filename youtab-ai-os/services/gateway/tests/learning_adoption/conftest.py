"""Shared real-PostgreSQL harness for WP-13 Learning-adoption proofs."""

from __future__ import annotations

import importlib.util
import os
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from app.db.learning_adoption_models import (
    LearningAdoptionEvent,
    LearningAdoptionStream,
    LearningCandidate,
    LearningEligibilityReceipt,
    LearningEvaluation,
    LearningEvidence,
)
from app.learning_authority.contracts import (
    AdoptionRequest,
    BindingKey,
    CandidateRegistration,
    EligibilityRequest,
    EvaluationDecision,
    EvaluationVerdict,
    EvidenceReference,
    semantic_digest,
)
from app.learning_authority.policy import (
    LearningPolicy,
    ObligationEvidenceRule,
    authenticated_learning_evidence_resolver,
)
from app.learning_authority.service import LearningAuthorityModels, LearningAuthorityService
from app.learning_authority.verifier import (
    derive_learning_evidence_signing_key,
    learning_evidence_signature,
)
from sqlalchemy.orm import Session

GATEWAY = Path(__file__).resolve().parents[2]
MIGRATION_PATH = GATEWAY / "alembic" / "versions" / "0110_learning_adoption_authority.py"
SEQUENCE_MIGRATION_PATH = GATEWAY / "alembic" / "versions" / "0119_contribution_sequence.py"
DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
DIGEST_C = "c" * 64
DIGEST_D = "d" * 64
EVIDENCE_SIGNING_KEY = derive_learning_evidence_signing_key(
    "test-learning-verifier-secret-32-characters"
)
EVIDENCE_KEY = EVIDENCE_SIGNING_KEY.public_key()
EVIDENCE_KEY_ID = "test-v1"


def _load_migration() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_migration_0110_learning_adoption", MIGRATION_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MIGRATION = _load_migration()


def _load_sequence_migration() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_migration_0119_contribution_sequence", SEQUENCE_MIGRATION_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SEQUENCE_MIGRATION = _load_sequence_migration()
MODELS = LearningAuthorityModels(
    candidate=LearningCandidate,
    evidence=LearningEvidence,
    evaluation=LearningEvaluation,
    eligibility=LearningEligibilityReceipt,
    stream=LearningAdoptionStream,
    adoption_event=LearningAdoptionEvent,
)


@pytest.fixture(scope="session")
def postgres_url() -> str:
    url = os.getenv("TEST_DATABASE_URL", "")
    if not url.startswith(("postgresql://", "postgresql+psycopg://")):
        pytest.fail("TEST_DATABASE_URL must name disposable real PostgreSQL; skipping is forbidden")
    return url


@pytest.fixture()
def learning_db(postgres_url: str) -> Iterator[tuple[sa.Engine, sa.Connection, str]]:
    engine = sa.create_engine(postgres_url, pool_pre_ping=True)
    schema = f"learning_adoption_{uuid.uuid4().hex[:12]}"
    with engine.connect() as conn:
        conn.execute(sa.text(f'CREATE SCHEMA "{schema}"'))
        conn.commit()
        conn.execute(sa.text(f'SET search_path TO "{schema}", public'))
        context = MigrationContext.configure(conn)
        previous = MIGRATION.op
        previous_sequence = SEQUENCE_MIGRATION.op
        MIGRATION.op = Operations(context)
        SEQUENCE_MIGRATION.op = Operations(context)
        try:
            MIGRATION.upgrade()
            SEQUENCE_MIGRATION.upgrade()
            conn.commit()
            yield engine, conn, schema
        finally:
            conn.rollback()
            MIGRATION.op = previous
            SEQUENCE_MIGRATION.op = previous_sequence
            conn.execute(sa.text("RESET ROLE"))
            conn.execute(sa.text("RESET search_path"))
            conn.execute(sa.text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
            conn.commit()
    engine.dispose()


def policy() -> LearningPolicy:
    obligations = ("artifact-integrity", "independent-evaluation", "rollback")
    return LearningPolicy(
        policy_epoch="learning-policy-2026-08",
        required_obligation_ids=obligations,
        obligation_evidence_rules=tuple(
            ObligationEvidenceRule(
                obligation_id=obligation,
                evidence_types=("test_receipt",),
                epistemic_classes=("tool_result",),
                issuer_types=("deterministic",),
                source_prefixes=("receipt://deterministic/",),
            )
            for obligation in obligations
        ),
    )


def binding(*, tenant: str = "tenant-a", key: str = "primary") -> BindingKey:
    return BindingKey(
        tenant_id=tenant,
        product_id="simorgh",
        learning_plane="model_weight",
        binding_key=key,
    )


def registration(
    candidate_id: str = "candidate-a",
    *,
    tenant: str = "tenant-a",
    owner_user: str = "user-a",
    artifact_digest: str = DIGEST_A,
) -> CandidateRegistration:
    return CandidateRegistration(
        candidate_id=candidate_id,
        tenant_id=tenant,
        product_id="simorgh",
        owner_type="user",
        owner_user_id=owner_user,
        learning_plane="model_weight",
        candidate_kind="adapter",
        artifact_ref=f"artifact://sha256/{artifact_digest}",
        artifact_digest=artifact_digest,
        provenance_digest=DIGEST_B,
        producer_principal_id=f"producer-{candidate_id}",
        metadata={"engine": "engine-a", "provider": "provider-a"},
    )


def service(session: Session, *, rights: bool = True) -> LearningAuthorityService:
    return LearningAuthorityService(
        session,
        MODELS,
        rights_resolver=lambda _tenant, _candidate: rights,
        evidence_resolver=authenticated_learning_evidence_resolver(
            keyring={EVIDENCE_KEY_ID: EVIDENCE_KEY}, policy=policy()
        ),
    )


def add_evidence(
    session: Session,
    candidate_id: str,
    *,
    tenant: str = "tenant-a",
    epistemic_class: str = "tool_result",
    obligations: list[str] | None = None,
    source_ref: str = "receipt://deterministic/test-run-1",
    authenticate: bool = True,
    passed: bool = True,
    observed_at: datetime | None = None,
    valid_until: datetime | None = None,
) -> EvidenceReference:
    now = datetime.now(UTC)
    observed = now if observed_at is None else observed_at
    validity_end = now + timedelta(hours=1) if valid_until is None else valid_until
    ref = EvidenceReference(
        evidence_id=f"evidence-{candidate_id}",
        evidence_digest=DIGEST_C,
        source_ref=source_ref,
        source_digest=DIGEST_D,
        issuer_id="deterministic-verifier",
        observed_at=observed,
        valid_until=validity_end,
    )
    evidence_obligations = (
        list(policy().required_obligation_ids) if obligations is None else obligations
    )
    row = LearningEvidence(
        evidence_id=ref.evidence_id,
        tenant_id=tenant,
        candidate_id=candidate_id,
        evidence_type="test_receipt",
        epistemic_class=epistemic_class,
        source_ref=ref.source_ref,
        source_digest=ref.source_digest,
        issuer_type="deterministic",
        issuer_id=ref.issuer_id,
        rights_basis="owner_consent",
        consent_ref="consent://test/1",
        evidence_digest=ref.evidence_digest,
        observed_at=ref.observed_at,
        valid_until=ref.valid_until,
        detail={"passed": passed, "obligations": evidence_obligations},
    )
    if authenticate:
        rules = {rule.obligation_id: rule for rule in policy().obligation_evidence_rules}
        row.detail = {
            **row.detail,
            "obligation_authentication_tags": {
                obligation: {
                    "algorithm": "ed25519",
                    "key_id": EVIDENCE_KEY_ID,
                    "policy_epoch": policy().policy_epoch,
                    "policy_digest": policy().policy_digest,
                    "rule_digest": semantic_digest(rules[obligation].model_dump(mode="json")),
                    "signature": learning_evidence_signature(
                        row,
                        obligation,
                        signing_key=EVIDENCE_SIGNING_KEY,
                        key_id=EVIDENCE_KEY_ID,
                        policy_epoch=policy().policy_epoch,
                        policy_digest=policy().policy_digest,
                        rule_digest=semantic_digest(rules[obligation].model_dump(mode="json")),
                    ),
                }
                for obligation in evidence_obligations
            },
        }
    session.add(row)
    session.flush()
    return ref


def evaluate_and_authorize(
    session: Session,
    candidate_id: str,
    *,
    tenant: str = "tenant-a",
    verdict: EvaluationVerdict = EvaluationVerdict.PASS,
) -> tuple[LearningAuthorityService, str]:
    authority = service(session)
    ref = add_evidence(session, candidate_id, tenant=tenant)
    evaluation_id = f"evaluation-{candidate_id}"
    authority.record_evaluation(
        EvaluationDecision(
            evaluation_id=evaluation_id,
            tenant_id=tenant,
            candidate_id=candidate_id,
            verdict=verdict,
            evaluator_type="deterministic",
            evaluator_id="independent-verifier",
            producer_principal_id=f"producer-{candidate_id}",
            evidence=(ref,),
            evaluated_at=datetime.now(UTC),
        ),
        policy(),
    )
    eligibility_id = f"eligibility-{candidate_id}"
    if verdict is EvaluationVerdict.PASS:
        now = datetime.now(UTC)
        authority.issue_eligibility(
            EligibilityRequest(
                eligibility_id=eligibility_id,
                tenant_id=tenant,
                candidate_id=candidate_id,
                evaluation_id=evaluation_id,
                rights_bundle_digest=DIGEST_A,
                provenance_bundle_digest=DIGEST_B,
                rollback_plan_digest=DIGEST_C,
                deployment_safety_digest=DIGEST_D,
                authority_snapshot_digest=DIGEST_A,
                issued_by="independent-verifier",
                valid_from=now - timedelta(seconds=1),
                valid_until=now + timedelta(hours=1),
            ),
            policy(),
        )
    return authority, eligibility_id


def adopt_request(
    candidate_id: str,
    eligibility_id: str,
    *,
    event_id: str = "event-a",
    generation: int = 0,
    tenant: str = "tenant-a",
    key: str = "primary",
) -> AdoptionRequest:
    return AdoptionRequest(
        event_id=event_id,
        binding=binding(tenant=tenant, key=key),
        candidate_id=candidate_id,
        eligibility_id=eligibility_id,
        expected_generation=generation,
        authority_snapshot_digest=DIGEST_A,
        actor_user_id="admin-a",
        reason="verified WP-13 adoption proof",
        idempotency_key=f"idem-{event_id}",
    )


@pytest.fixture()
def authorized_candidate(learning_db: tuple[sa.Engine, sa.Connection, str]):
    _engine, conn, _schema = learning_db
    session = Session(bind=conn, join_transaction_mode="create_savepoint")
    authority = service(session)
    authority.register_candidate(registration())
    authority, eligibility_id = evaluate_and_authorize(session, "candidate-a")
    session.flush()
    try:
        yield session, authority, eligibility_id
    finally:
        session.close()
