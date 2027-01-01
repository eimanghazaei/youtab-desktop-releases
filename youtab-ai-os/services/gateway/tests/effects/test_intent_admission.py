from __future__ import annotations

import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest
from app.cognitive.protocols.tenant_scope import TenantScope
from app.db.database import Base
from app.db.model_registry import register_all_models
from app.db.user_models import User
from app.effects.admission import (
    EffectAdmissionRefused,
    EffectIntentAdmission,
    MachineAuthority,
    RegisteredCredentialScope,
    RegisteredDelegation,
    RegisteredOperation,
    RegisteredPolicy,
    RegisteredResource,
    ReviewerAuthority,
    StoredEffectProposal,
    authority_record_digest,
)
from app.effects.contracts import EffectPostcondition, EffectPrecondition, effect_intent_digest
from app.effects.db_models import (
    EffectApprovalConsumptionRow,
    EffectApprovalRequestRow,
    EffectAuthorityFenceRow,
    EffectIntentRow,
)
from sqlalchemy import create_engine, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

NOW = datetime(2026, 8, 19, 12, tzinfo=UTC)


class Catalogue:
    def __init__(self) -> None:
        self.proposal = StoredEffectProposal(
            proposal_id="proposal-001",
            proposal_version="proposal-v1",
            intent_id="intent-001",
            tenant_id="tenant-001",
            principal_user_id="user-001",
            actor_kind="agent",
            actor_id="agent-001",
            agent_id="agent-001",
            goal_run_id=None,
            delegation_lease_id="lease-001",
            delegation_epoch="delegation-v1",
            operation_key="invoice.cancel",
            operation_version="operation-v1",
            resource_key="invoice-001",
            resource_version="resource-v7",
            credential_key="billing-primary",
            credential_version="credential-v3",
            policy_key="billing-policy",
            policy_epoch="policy-v5",
            arguments_ref="arguments-001",
            arguments_digest="1" * 64,
            budget_microunits=100,
            idempotency_key="aaa-aaa-aaa",
            created_at=NOW,
        )
        self.operation = RegisteredOperation(
            operation_key="invoice.cancel",
            operation_version="operation-v1",
            effect_kind="billing.invoice.cancel",
            schema_id="billing.invoice.cancel",
            schema_version="schema-v1",
            capability="billing.invoice.cancel",
            adapter_id="billing-adapter",
            adapter_version="adapter-v2",
            risk="high",
            reversibility="reversible",
        )
        self.resource = RegisteredResource(
            resource_key="invoice-001",
            resource_version="resource-v7",
            tenant_id="tenant-001",
            resource_ref="invoice:001",
            preconditions=(
                EffectPrecondition(
                    condition_kind="invoice.version",
                    observation_ref="invoice:001:version",
                    expected_digest="2" * 64,
                ),
            ),
            postconditions=(
                EffectPostcondition(
                    condition_kind="invoice.cancelled",
                    observation_ref="invoice:001:status",
                    expected_digest="3" * 64,
                ),
            ),
        )
        self.credential = RegisteredCredentialScope(
            credential_key="billing-primary",
            credential_version="credential-v3",
            tenant_id="tenant-001",
            principal_user_id="user-001",
            actor_id="agent-001",
            adapter_id="billing-adapter",
            adapter_version="adapter-v2",
            capability="billing.invoice.cancel",
            credential_scope_ref="billing-scope:tenant-001",
        )
        self.delegation = RegisteredDelegation(
            lease_id="lease-001",
            delegation_epoch="delegation-v1",
            tenant_id="tenant-001",
            principal_user_id="user-001",
            actor_kind="agent",
            actor_id="agent-001",
            agent_id="agent-001",
            goal_run_id=None,
            capability="billing.invoice.cancel",
            delegation_authority_epoch="authority-v9",
            valid_until=NOW + timedelta(hours=2),
        )
        self.policy = RegisteredPolicy(
            policy_key="billing-policy",
            policy_epoch="policy-v5",
            tenant_id="tenant-001",
            capability="billing.invoice.cancel",
            max_budget_microunits=1000,
            max_attempts=1,
            approval_expires_at=NOW + timedelta(hours=1),
            authorization_kind="human_review",
            reviewer_authority_epoch="reviewer-authority-v4",
            reviewer_role_ids=("billing-reviewer",),
        )
        self.reviewer = reviewer()
        self.machine = MachineAuthority(
            tenant_id="tenant-001",
            authority_id="machine-billing-low-risk",
            authority_version="machine-v2",
            policy_epoch="policy-v5",
            capability="billing.invoice.cancel",
            valid_until=NOW + timedelta(hours=2),
        )

    def load_proposal(self, db, *, proposal_id):
        del db
        if proposal_id != self.proposal.proposal_id:
            raise EffectAdmissionRefused("proposal_missing")
        return self.proposal

    def resolve_operation(self, *, key, version):
        del key, version
        return self.operation

    def resolve_resource(self, db, *, tenant_id, key, version):
        del db, tenant_id, key, version
        return self.resource

    def resolve_credential(self, db, *, tenant_id, key, version):
        del db, tenant_id, key, version
        return self.credential

    def resolve_delegation(self, db, *, tenant_id, lease_id, epoch):
        del db, tenant_id, lease_id, epoch
        return self.delegation

    def resolve_policy(self, db, *, tenant_id, key, epoch):
        del db, tenant_id, key, epoch
        return self.policy

    def resolve_reviewer(self, db, *, tenant_id, user_id):
        del db, tenant_id, user_id
        return self.reviewer

    def resolve_machine_authority(self, db, *, tenant_id, authority_id, version):
        del db, tenant_id, authority_id, version
        return self.machine


@pytest.fixture
def setup():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    register_all_models()
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    catalogue = Catalogue()
    seed_fences(factory, catalogue)
    return (
        EffectIntentAdmission(catalogue=catalogue, session_factory=factory, clock=lambda: NOW),
        catalogue,
        factory,
    )


def reviewer(**changes) -> ReviewerAuthority:
    values = {
        "tenant_id": "tenant-001",
        "user_id": "reviewer-002",
        "role_ids": ("billing-reviewer",),
        "policy_epoch": "policy-v5",
        "reviewer_authority_epoch": "reviewer-authority-v4",
    }
    values.update(changes)
    return ReviewerAuthority(**values)


def request(admission: EffectIntentAdmission) -> str:
    return admission.create_approval_request(
        tenant_id="tenant-001",
        principal_user_id="user-001",
        proposal_id="proposal-001",
    )


def reviewer_scope(
    *, tenant_id: str = "tenant-001", user_id: str | None = "reviewer-002"
) -> TenantScope:
    return TenantScope(tenant_id=tenant_id, user_id=user_id)


def seed_fences(factory, catalogue: Catalogue) -> None:
    records = (
        (
            "proposal",
            catalogue.proposal.proposal_id,
            catalogue.proposal.proposal_version,
            catalogue.proposal,
        ),
        (
            "operation",
            catalogue.operation.operation_key,
            catalogue.operation.operation_version,
            catalogue.operation,
        ),
        (
            "resource",
            catalogue.resource.resource_key,
            catalogue.resource.resource_version,
            catalogue.resource,
        ),
        (
            "credential",
            catalogue.credential.credential_key,
            catalogue.credential.credential_version,
            catalogue.credential,
        ),
        (
            "delegation",
            catalogue.delegation.lease_id,
            catalogue.delegation.delegation_epoch,
            catalogue.delegation,
        ),
        ("policy", catalogue.policy.policy_key, catalogue.policy.policy_epoch, catalogue.policy),
        (
            "reviewer",
            catalogue.reviewer.user_id,
            catalogue.reviewer.reviewer_authority_epoch,
            catalogue.reviewer,
        ),
    )
    with factory() as db, db.begin():
        for kind, key, epoch, record in records:
            db.add(
                EffectAuthorityFenceRow(
                    tenant_id="tenant-001",
                    authority_kind=kind,
                    authority_key=key,
                    current_epoch=epoch,
                    record_digest=authority_record_digest(record),
                    fence_version=1,
                    revoked=False,
                    updated_at=NOW,
                )
            )


def test_production_default_has_no_writer_or_catalogue_and_creates_nothing(setup) -> None:
    admission = EffectIntentAdmission()
    with pytest.raises(EffectAdmissionRefused, match="writer_unavailable"):
        admission.create_approval_request(
            tenant_id="tenant-001",
            principal_user_id="user-001",
            proposal_id="proposal-001",
        )
    _, _, factory = setup
    admission = EffectIntentAdmission(session_factory=factory, clock=lambda: NOW)
    with pytest.raises(EffectAdmissionRefused, match="catalogue_unavailable"):
        admission.create_approval_request(
            tenant_id="tenant-001",
            principal_user_id="user-001",
            proposal_id="proposal-001",
        )


def test_approval_reconstructs_exact_intent_and_consumes_once(setup) -> None:
    admission, _, factory = setup
    request_id = request(admission)
    intent = admission.approve(
        approval_request_id=request_id,
        scope=reviewer_scope(),
    )
    assert intent.resource_version == "resource-v7"
    assert intent.credential_version == "credential-v3"
    assert intent.authorization is not None
    assert intent.authorization.effect_digest == effect_intent_digest(intent)
    with factory() as db:
        stored_request = db.get(EffectApprovalRequestRow, request_id)
        stored_intent = db.get(EffectIntentRow, "intent-001")
        consumptions = db.scalars(select(EffectApprovalConsumptionRow)).all()
        assert stored_request is not None
        assert stored_intent is not None
        assert stored_intent.intent_digest == effect_intent_digest(intent)
        assert len(consumptions) == 1
    with pytest.raises(EffectAdmissionRefused, match="already_consumed"):
        admission.approve(
            approval_request_id=request_id,
            scope=reviewer_scope(),
        )


@pytest.mark.parametrize(
    "scope",
    [
        reviewer_scope(user_id=None),
        reviewer_scope(user_id="attacker-999"),
        reviewer_scope(tenant_id="tenant-999"),
    ],
)
def test_approval_identity_comes_only_from_authenticated_scope(setup, scope) -> None:
    admission, _, factory = setup
    request_id = request(admission)

    with pytest.raises(EffectAdmissionRefused):
        admission.approve(approval_request_id=request_id, scope=scope)

    with factory() as db:
        assert db.scalar(select(EffectApprovalConsumptionRow)) is None
        assert db.scalar(select(EffectIntentRow)) is None


@pytest.mark.parametrize(
    "authority",
    [
        reviewer(user_id="user-001"),
        reviewer(tenant_id="tenant-999"),
        reviewer(role_ids=("viewer",)),
        reviewer(policy_epoch="policy-v6"),
        reviewer(reviewer_authority_epoch="reviewer-authority-v10"),
    ],
)
def test_self_cross_tenant_wrong_role_and_stale_epoch_refuse(setup, authority) -> None:
    admission, catalogue, _ = setup
    request_id = request(admission)
    catalogue.reviewer = authority
    with pytest.raises(EffectAdmissionRefused):
        admission.approve(
            approval_request_id=request_id,
            scope=reviewer_scope(),
        )


def test_expired_request_refuses_without_consumption(setup) -> None:
    admission, catalogue, factory = setup
    request_id = request(admission)
    admission = EffectIntentAdmission(
        catalogue=catalogue,
        session_factory=factory,
        clock=lambda: NOW + timedelta(hours=2),
    )
    with pytest.raises(EffectAdmissionRefused, match="expired"):
        admission.approve(
            approval_request_id=request_id,
            scope=reviewer_scope(),
        )
    with factory() as db:
        assert db.scalar(select(EffectApprovalConsumptionRow)) is None
        assert db.scalar(select(EffectIntentRow)) is None


def test_naive_authority_time_refuses(setup) -> None:
    admission, catalogue, factory = setup
    catalogue.delegation = catalogue.delegation.model_copy(
        update={"valid_until": catalogue.delegation.valid_until.replace(tzinfo=None)}
    )
    with factory() as db, db.begin():
        fence = db.get(
            EffectAuthorityFenceRow,
            ("tenant-001", "delegation", catalogue.delegation.lease_id),
        )
        assert fence is not None
        fence.record_digest = authority_record_digest(catalogue.delegation)
        fence.fence_version += 1
        fence.updated_at = NOW + timedelta(seconds=1)
    with pytest.raises(EffectAdmissionRefused, match="authority_time_not_timezone_aware"):
        request(admission)


def test_one_proposal_cannot_fork_multiple_approval_requests(setup) -> None:
    admission, _, _ = setup
    request(admission)
    with pytest.raises(EffectAdmissionRefused, match="request_persistence_refused"):
        request(admission)


def test_low_risk_policy_can_authorize_autonomously(setup) -> None:
    _, catalogue, factory = setup
    catalogue.operation = catalogue.operation.model_copy(update={"risk": "low"})
    catalogue.policy = catalogue.policy.model_copy(
        update={
            "authorization_kind": "machine_policy",
            "reviewer_authority_epoch": "not-applicable",
            "reviewer_role_ids": (),
            "machine_authority_id": catalogue.machine.authority_id,
            "machine_authority_version": catalogue.machine.authority_version,
        }
    )
    with factory() as db, db.begin():
        for kind, key, _epoch, record in (
            (
                "operation",
                catalogue.operation.operation_key,
                catalogue.operation.operation_version,
                catalogue.operation,
            ),
            (
                "policy",
                catalogue.policy.policy_key,
                catalogue.policy.policy_epoch,
                catalogue.policy,
            ),
        ):
            row = db.get(EffectAuthorityFenceRow, ("tenant-001", kind, key))
            assert row is not None
            row.record_digest = authority_record_digest(record)
            row.fence_version += 1
            row.updated_at = NOW + timedelta(seconds=1)
        db.add(
            EffectAuthorityFenceRow(
                tenant_id="tenant-001",
                authority_kind="machine",
                authority_key=catalogue.machine.authority_id,
                current_epoch=catalogue.machine.authority_version,
                record_digest=authority_record_digest(catalogue.machine),
                fence_version=1,
                revoked=False,
                updated_at=NOW,
            )
        )
    admission = EffectIntentAdmission(
        catalogue=catalogue, session_factory=factory, clock=lambda: NOW
    )
    request_id = request(admission)
    intent = admission.authorize_autonomous(approval_request_id=request_id, tenant_id="tenant-001")
    assert intent.authorization is not None
    assert intent.authorization.authorization_kind == "machine_policy"
    assert intent.authorization.authorized_by_user_id is None


def test_clock_is_constructor_owned_and_cannot_be_supplied_per_call(setup) -> None:
    import inspect

    admission, _, _ = setup
    assert "now" not in inspect.signature(admission.create_approval_request).parameters
    assert "now" not in inspect.signature(admission.approve).parameters
    with pytest.raises(TypeError, match="unexpected keyword argument 'now'"):
        admission.create_approval_request(
            tenant_id="tenant-001",
            principal_user_id="user-001",
            proposal_id="proposal-001",
            now=NOW - timedelta(days=1),  # type: ignore[call-arg]
        )


@pytest.mark.parametrize(
    "tamper",
    [
        "persisted",
        "resource",
        "credential",
        "operation",
        "resource_version",
        "credential_version",
        "operation_version",
        "reviewer_constraints",
    ],
)
def test_persisted_or_registry_field_substitution_refuses(setup, tamper) -> None:
    admission, catalogue, factory = setup
    request_id = request(admission)
    if tamper == "persisted":
        with factory() as db, db.begin():
            row = db.get(EffectApprovalRequestRow, request_id)
            assert row is not None
            payload = dict(row.draft_payload)
            payload["adapter_version"] = "adapter-v999"
            row.draft_payload = payload
    elif tamper == "resource":
        catalogue.resource = catalogue.resource.model_copy(update={"resource_ref": "invoice:999"})
    elif tamper == "credential":
        catalogue.credential = catalogue.credential.model_copy(
            update={"credential_scope_ref": "billing-scope:other"}
        )
    elif tamper == "operation":
        catalogue.operation = catalogue.operation.model_copy(update={"schema_version": "schema-v2"})
    elif tamper == "resource_version":
        catalogue.resource = catalogue.resource.model_copy(
            update={"resource_version": "resource-v8"}
        )
    elif tamper == "credential_version":
        catalogue.credential = catalogue.credential.model_copy(
            update={"credential_version": "credential-v4"}
        )
    elif tamper == "operation_version":
        catalogue.operation = catalogue.operation.model_copy(
            update={"operation_version": "operation-v2"}
        )
    else:
        catalogue.policy = catalogue.policy.model_copy(update={"reviewer_role_ids": ("owner",)})
    with pytest.raises(EffectAdmissionRefused):
        admission.approve(
            approval_request_id=request_id,
            scope=reviewer_scope(),
        )


def test_caller_identity_and_cross_tenant_catalogue_metadata_refuse(setup) -> None:
    admission, catalogue, factory = setup
    with pytest.raises(EffectAdmissionRefused, match="authenticated_principal"):
        admission.create_approval_request(
            tenant_id="tenant-001",
            principal_user_id="attacker-999",
            proposal_id="proposal-001",
        )
    catalogue.resource = catalogue.resource.model_copy(update={"tenant_id": "tenant-999"})
    with factory() as db, db.begin():
        fence = db.get(
            EffectAuthorityFenceRow,
            ("tenant-001", "resource", catalogue.resource.resource_key),
        )
        assert fence is not None
        fence.record_digest = authority_record_digest(catalogue.resource)
        fence.fence_version += 1
        fence.updated_at = NOW + timedelta(seconds=1)
    with pytest.raises(EffectAdmissionRefused, match="cross_tenant"):
        request(admission)
    with factory() as db:
        assert db.scalar(select(EffectApprovalRequestRow)) is None


@pytest.mark.skipif(
    not os.environ.get("WP11_ADMISSION_PG_URL"),
    reason="set WP11_ADMISSION_PG_URL for the real PostgreSQL authority proof",
)
def test_postgresql_recomputes_persisted_intent_and_guards_immutable_evidence() -> None:
    # This proof must remain independently selectable by the CI evidence
    # validator; do not rely on an earlier SQLite fixture to populate global
    # SQLAlchemy metadata as a side effect.
    register_all_models()
    engine = create_engine(os.environ["WP11_ADMISSION_PG_URL"])
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db, db.begin():
        db.add_all(
            [
                User(
                    id="user-001",
                    org_id="tenant-001",
                    username="wp11-proposer",
                    hashed_password="not-a-real-password-hash",
                ),
                User(
                    id="reviewer-002",
                    org_id="tenant-001",
                    username="wp11-reviewer",
                    hashed_password="not-a-real-password-hash",
                ),
            ]
        )
    catalogue = Catalogue()
    seed_fences(factory, catalogue)
    admission = EffectIntentAdmission(
        catalogue=catalogue, session_factory=factory, clock=lambda: NOW
    )
    request_id = request(admission)
    intent = admission.approve(
        approval_request_id=request_id,
        scope=reviewer_scope(),
    )
    with factory() as db:
        stored = db.get(EffectIntentRow, intent.intent_id)
        assert stored is not None
        assert stored.intent_digest == effect_intent_digest(intent)
        with pytest.raises(DBAPIError, match="retained immutable evidence"):
            db.execute(
                text(
                    "UPDATE effect_approval_requests "
                    "SET intent_digest = :digest WHERE id = :request_id"
                ),
                {"digest": "9" * 64, "request_id": request_id},
            )

    with factory() as db:
        stored = db.get(EffectIntentRow, intent.intent_id)
        assert stored is not None
        values = {
            column.name: getattr(stored, column.name)
            for column in EffectIntentRow.__table__.columns
        }
        values["id"] = "intent-replayed"
        values["idempotency_key"] = "replay-must-fail"
        with pytest.raises(DBAPIError):
            db.add(EffectIntentRow(**values))
            db.commit()
        db.rollback()

    # Isolate the exact request-to-consumption intent binding from the replay
    # unique constraint: every copied authority field is valid and only the
    # consumption intent_id is substituted.
    with factory() as db:
        source = db.get(EffectApprovalRequestRow, request_id)
        assert source is not None
        request_values = {
            column.name: getattr(source, column.name)
            for column in EffectApprovalRequestRow.__table__.columns
        }
        request_values.update(
            id="approval-request:exact-intent-negative",
            proposal_id="proposal-exact-intent-negative",
            intent_id="intent-exact-request",
        )
        db.add(EffectApprovalRequestRow(**request_values))
        db.commit()
        with pytest.raises(DBAPIError):
            db.add(
                EffectApprovalConsumptionRow(
                    id="approval-consumption:substituted-intent",
                    tenant_id="tenant-001",
                    approval_request_id="approval-request:exact-intent-negative",
                    intent_id="intent-substituted",
                    authorization_kind="human_review",
                    authorization_actor_id="reviewer-002",
                    reviewer_user_id="reviewer-002",
                    reviewer_role_id="billing-reviewer",
                    decision="approved",
                    intent_digest=source.intent_digest,
                    policy_epoch=source.policy_epoch,
                    delegation_authority_epoch=source.delegation_authority_epoch,
                    reviewer_authority_epoch=source.reviewer_authority_epoch,
                    machine_authority_id=source.machine_authority_id,
                    machine_authority_version=source.machine_authority_version,
                    approval_expires_at=source.expires_at,
                    consumed_at=NOW,
                )
            )
            db.commit()
        db.rollback()

    # The runtime-equivalent role receives read-only grants. PostgreSQL, not an
    # application string check, rejects a fabricated request before constraints
    # or trigger code can be reached.
    role = f"wp11_runtime_{uuid.uuid4().hex}"
    with engine.connect() as connection:
        transaction = connection.begin()
        try:
            connection.exec_driver_sql(f'CREATE ROLE "{role}" NOLOGIN')
            # Reach the table ACL rather than fail schema name resolution.
            connection.exec_driver_sql(f'GRANT USAGE ON SCHEMA public TO "{role}"')
            connection.exec_driver_sql(
                f"GRANT SELECT ON effect_approval_requests, "
                f'effect_approval_consumptions, effect_intents TO "{role}"'
            )
            connection.exec_driver_sql(f'SET LOCAL ROLE "{role}"')
            with pytest.raises(DBAPIError, match="permission denied"):
                connection.exec_driver_sql(
                    "INSERT INTO effect_approval_requests (id) VALUES ('fabricated')"
                )
        finally:
            transaction.rollback()

    lock_connection = engine.connect()
    lock_transaction = lock_connection.begin()
    lock_connection.exec_driver_sql(
        "SELECT 1 FROM effect_authority_fences "
        "WHERE tenant_id = 'tenant-001' AND authority_kind = 'reviewer' "
        "AND authority_key = 'reviewer-002' FOR SHARE"
    )

    def attempt_revocation() -> str:
        try:
            with engine.begin() as connection:
                connection.exec_driver_sql("SET LOCAL lock_timeout = '250ms'")
                connection.exec_driver_sql(
                    "UPDATE effect_authority_fences SET revoked = true, "
                    "fence_version = fence_version + 1, "
                    "updated_at = updated_at + interval '1 second' "
                    "WHERE tenant_id = 'tenant-001' AND authority_kind = 'reviewer' "
                    "AND authority_key = 'reviewer-002'"
                )
        except DBAPIError:
            return "blocked"
        return "unexpectedly_updated"

    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(attempt_revocation).result(timeout=5) == "blocked"
    lock_transaction.rollback()
    lock_connection.close()

    with engine.begin() as connection:
        connection.exec_driver_sql(
            "UPDATE effect_authority_fences SET revoked = true, "
            "fence_version = fence_version + 1, "
            "updated_at = updated_at + interval '1 second' "
            "WHERE tenant_id = 'tenant-001' AND authority_kind = 'reviewer' "
            "AND authority_key = 'reviewer-002'"
        )

    catalogue.proposal = catalogue.proposal.model_copy(
        update={
            "proposal_id": "proposal-002",
            "proposal_version": "proposal-v2",
            "intent_id": "intent-002",
            "idempotency_key": "second-proposal-idempotency",
        }
    )
    with factory() as db, db.begin():
        db.add(
            EffectAuthorityFenceRow(
                tenant_id="tenant-001",
                authority_kind="proposal",
                authority_key="proposal-002",
                current_epoch="proposal-v2",
                record_digest=authority_record_digest(catalogue.proposal),
                fence_version=1,
                revoked=False,
                updated_at=NOW,
            )
        )
    second_request = admission.create_approval_request(
        tenant_id="tenant-001",
        principal_user_id="user-001",
        proposal_id="proposal-002",
    )
    with pytest.raises(EffectAdmissionRefused, match="fence_revoked"):
        admission.approve(
            approval_request_id=second_request,
            scope=reviewer_scope(),
        )
