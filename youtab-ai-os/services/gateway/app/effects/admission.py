"""Dormant canonical admission for server-owned external-effect intents.

Nothing in this module dispatches an effect.  The only production defaults are
empty, refusing catalogues.  Dynamic proposal facts come from an immutable
server record; operation, resource, credential, delegation and policy metadata
come from versioned trusted catalogues rather than request input.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Literal, Protocol

from app.cognitive.protocols.tenant_scope import TenantScope
from app.effects.contracts import (
    ApprovalBinding,
    CompensationPlan,
    Digest,
    EffectIntent,
    EffectIntentDraft,
    EffectPostcondition,
    EffectPrecondition,
    Identifier,
    Version,
    effect_intent_digest,
)
from app.effects.db_models import (
    EffectApprovalConsumptionRow,
    EffectApprovalRequestRow,
    EffectAuthorityFenceRow,
    EffectIntentRow,
)
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

SessionFactory = Callable[[], Session]
Clock = Callable[[], datetime]


class EffectAdmissionRefusalError(RuntimeError):
    """The trusted boundary could not prove exact effect authority."""


EffectAdmissionRefused = EffectAdmissionRefusalError


class _TrustedRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class StoredEffectProposal(_TrustedRecord):
    """Immutable dynamic facts loaded by ID from server-owned storage."""

    proposal_id: str = Field(min_length=3, max_length=128)
    proposal_version: Version
    intent_id: str = Field(min_length=3, max_length=64)
    tenant_id: str = Field(min_length=3, max_length=64)
    principal_user_id: str = Field(min_length=3, max_length=64)
    actor_kind: Literal["user", "agent", "service"]
    actor_id: str = Field(min_length=3, max_length=128)
    agent_id: str | None = Field(default=None, min_length=3, max_length=128)
    goal_run_id: str | None = Field(default=None, min_length=3, max_length=64)
    delegation_lease_id: str = Field(min_length=3, max_length=128)
    delegation_epoch: str = Field(min_length=1, max_length=128)
    operation_key: str = Field(min_length=3, max_length=128)
    operation_version: str = Field(min_length=1, max_length=64)
    resource_key: str = Field(min_length=3, max_length=128)
    resource_version: str = Field(min_length=1, max_length=64)
    credential_key: str = Field(min_length=3, max_length=128)
    credential_version: str = Field(min_length=1, max_length=64)
    policy_key: str = Field(min_length=3, max_length=128)
    policy_epoch: str = Field(min_length=1, max_length=128)
    arguments_ref: str = Field(min_length=3, max_length=128)
    arguments_digest: Digest
    budget_microunits: int = Field(ge=0, le=10**18)
    idempotency_key: str = Field(min_length=3, max_length=128)
    created_at: datetime


class RegisteredOperation(_TrustedRecord):
    operation_key: Identifier
    operation_version: Version
    effect_kind: Identifier
    schema_id: Identifier
    schema_version: Version
    capability: Identifier
    adapter_id: Identifier
    adapter_version: Version
    risk: Literal["low", "medium", "high", "critical"]
    reversibility: Literal["reversible", "compensatable", "irreversible"]
    compensation: CompensationPlan | None = None
    irreversible_reason: str | None = None


class RegisteredResource(_TrustedRecord):
    resource_key: Identifier
    resource_version: Version
    tenant_id: Identifier
    resource_ref: Identifier
    preconditions: tuple[EffectPrecondition, ...] = Field(min_length=1, max_length=32)
    postconditions: tuple[EffectPostcondition, ...] = Field(min_length=1, max_length=32)


class RegisteredCredentialScope(_TrustedRecord):
    credential_key: Identifier
    credential_version: Version
    tenant_id: Identifier
    principal_user_id: Identifier
    actor_id: Identifier
    adapter_id: Identifier
    adapter_version: Version
    capability: Identifier
    credential_scope_ref: Identifier


class RegisteredDelegation(_TrustedRecord):
    lease_id: Identifier
    delegation_epoch: Identifier
    tenant_id: Identifier
    principal_user_id: Identifier
    actor_kind: Literal["user", "agent", "service"]
    actor_id: Identifier
    agent_id: Identifier | None = None
    goal_run_id: Identifier | None = None
    capability: Identifier
    delegation_authority_epoch: Identifier
    valid_until: datetime


class RegisteredPolicy(_TrustedRecord):
    policy_key: Identifier
    policy_epoch: Identifier
    tenant_id: Identifier
    capability: Identifier
    max_budget_microunits: int = Field(ge=0, le=10**18)
    max_attempts: int = Field(ge=1, le=101)
    approval_expires_at: datetime
    authorization_kind: Literal["human_review", "machine_policy"]
    reviewer_authority_epoch: Identifier = "not-applicable"
    reviewer_role_ids: tuple[Identifier, ...] = Field(default=(), max_length=32)
    reviewer_user_ids: tuple[Identifier, ...] = Field(default=(), max_length=128)
    machine_authority_id: Identifier = "not-applicable"
    machine_authority_version: Version = "not-applicable"

    @classmethod
    def _not_applicable(cls) -> str:
        return "not-applicable"

    def model_post_init(self, __context: object) -> None:
        del __context
        if self.authorization_kind == "human_review":
            if (
                not self.reviewer_role_ids
                or self.reviewer_authority_epoch == self._not_applicable()
            ):
                raise ValueError("human_policy_requires_reviewer_authority")
            if (self.machine_authority_id, self.machine_authority_version) != (
                self._not_applicable(),
                self._not_applicable(),
            ):
                raise ValueError("human_policy_cannot_claim_machine_authority")
        elif (
            self.reviewer_role_ids
            or self.reviewer_user_ids
            or self.reviewer_authority_epoch != self._not_applicable()
            or self.machine_authority_id == self._not_applicable()
            or self.machine_authority_version == self._not_applicable()
        ):
            raise ValueError("machine_policy_authority_shape_invalid")


class ReviewerAuthority(_TrustedRecord):
    tenant_id: Identifier
    user_id: Identifier
    role_ids: tuple[Identifier, ...] = Field(min_length=1, max_length=32)
    policy_epoch: Identifier
    reviewer_authority_epoch: Identifier


class MachineAuthority(_TrustedRecord):
    tenant_id: Identifier
    authority_id: Identifier
    authority_version: Version
    policy_epoch: Identifier
    capability: Identifier
    valid_until: datetime


class EffectAdmissionCatalogue(Protocol):
    def load_proposal(self, db: Session, *, proposal_id: str) -> StoredEffectProposal: ...

    def resolve_operation(self, *, key: str, version: str) -> RegisteredOperation: ...

    def resolve_resource(
        self, db: Session, *, tenant_id: str, key: str, version: str
    ) -> RegisteredResource: ...

    def resolve_credential(
        self, db: Session, *, tenant_id: str, key: str, version: str
    ) -> RegisteredCredentialScope: ...

    def resolve_delegation(
        self, db: Session, *, tenant_id: str, lease_id: str, epoch: str
    ) -> RegisteredDelegation: ...

    def resolve_policy(
        self, db: Session, *, tenant_id: str, key: str, epoch: str
    ) -> RegisteredPolicy: ...

    def resolve_reviewer(
        self, db: Session, *, tenant_id: str, user_id: str
    ) -> ReviewerAuthority: ...

    def resolve_machine_authority(
        self, db: Session, *, tenant_id: str, authority_id: str, version: str
    ) -> MachineAuthority: ...


class RefusingEffectAdmissionCatalogue:
    """Production-safe default; no operation, resource or credential is registered."""

    def _refuse(self) -> None:
        raise EffectAdmissionRefused("effect_admission_catalogue_unavailable")

    def load_proposal(self, db, *, proposal_id):
        del db, proposal_id
        self._refuse()

    def resolve_operation(self, *, key, version):
        del key, version
        self._refuse()

    def resolve_resource(self, db, *, tenant_id, key, version):
        del db, tenant_id, key, version
        self._refuse()

    def resolve_credential(self, db, *, tenant_id, key, version):
        del db, tenant_id, key, version
        self._refuse()

    def resolve_delegation(self, db, *, tenant_id, lease_id, epoch):
        del db, tenant_id, lease_id, epoch
        self._refuse()

    def resolve_policy(self, db, *, tenant_id, key, epoch):
        del db, tenant_id, key, epoch
        self._refuse()

    def resolve_reviewer(self, db, *, tenant_id, user_id):
        del db, tenant_id, user_id
        self._refuse()

    def resolve_machine_authority(self, db, *, tenant_id, authority_id, version):
        del db, tenant_id, authority_id, version
        self._refuse()


def _database_aware(value: datetime) -> datetime:
    """Normalize SQLite's timezone-free round trip; PostgreSQL returns aware values."""

    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC)
    return value


def _trusted_aware(value: datetime) -> datetime:
    """Refuse ambiguous time supplied by any trusted authority source."""

    if value.tzinfo is None or value.utcoffset() is None:
        raise EffectAdmissionRefused("effect_admission_authority_time_not_timezone_aware")
    return value


def _snapshot_digest(value: object) -> str:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    body = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()
    return hashlib.sha256(b"youtab.effect.snapshot.v1\x00" + body).hexdigest()


def authority_record_digest(value: BaseModel) -> str:
    """Canonical digest stored in a locked authority fence for one record version."""

    return _snapshot_digest(value)


def _utcnow() -> datetime:
    return datetime.now(UTC)


class EffectIntentAdmission:
    """Creates immutable approval requests and consumes each at most once."""

    def __init__(
        self,
        *,
        catalogue: EffectAdmissionCatalogue | None = None,
        session_factory: SessionFactory | None = None,
        clock: Clock = _utcnow,
    ) -> None:
        self._catalogue = catalogue or RefusingEffectAdmissionCatalogue()
        self._session_factory = session_factory
        self._clock = clock

    def _now(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None or now.utcoffset() is None:
            raise EffectAdmissionRefused("effect_admission_clock_not_timezone_aware")
        return now

    def _session(self) -> Session:
        if self._session_factory is None:
            raise EffectAdmissionRefused("effect_admission_writer_unavailable")
        return self._session_factory()

    @staticmethod
    def _lock_fence(
        db: Session,
        *,
        tenant_id: str,
        authority_kind: str,
        authority_key: str,
        expected_epoch: str,
        record: BaseModel,
    ) -> None:
        row = db.scalar(
            select(EffectAuthorityFenceRow)
            .where(
                EffectAuthorityFenceRow.tenant_id == tenant_id,
                EffectAuthorityFenceRow.authority_kind == authority_kind,
                EffectAuthorityFenceRow.authority_key == authority_key,
            )
            .with_for_update(read=True)
        )
        if row is None:
            raise EffectAdmissionRefused("effect_authority_fence_missing")
        if row.revoked:
            raise EffectAdmissionRefused("effect_authority_fence_revoked")
        if row.current_epoch != expected_epoch:
            raise EffectAdmissionRefused("effect_authority_fence_epoch_stale")
        if row.record_digest != _snapshot_digest(record):
            raise EffectAdmissionRefused("effect_authority_fence_record_mismatch")

    def _reconstruct(
        self, db: Session, *, proposal_id: str, now: datetime
    ) -> tuple[EffectIntentDraft, RegisteredPolicy]:
        proposal = self._catalogue.load_proposal(db, proposal_id=proposal_id)
        self._lock_fence(
            db,
            tenant_id=proposal.tenant_id,
            authority_kind="proposal",
            authority_key=proposal.proposal_id,
            expected_epoch=proposal.proposal_version,
            record=proposal,
        )
        operation = self._catalogue.resolve_operation(
            key=proposal.operation_key, version=proposal.operation_version
        )
        resource = self._catalogue.resolve_resource(
            db,
            tenant_id=proposal.tenant_id,
            key=proposal.resource_key,
            version=proposal.resource_version,
        )
        credential = self._catalogue.resolve_credential(
            db,
            tenant_id=proposal.tenant_id,
            key=proposal.credential_key,
            version=proposal.credential_version,
        )
        delegation = self._catalogue.resolve_delegation(
            db,
            tenant_id=proposal.tenant_id,
            lease_id=proposal.delegation_lease_id,
            epoch=proposal.delegation_epoch,
        )
        policy = self._catalogue.resolve_policy(
            db,
            tenant_id=proposal.tenant_id,
            key=proposal.policy_key,
            epoch=proposal.policy_epoch,
        )
        fence_records = (
            ("operation", operation.operation_key, operation.operation_version, operation),
            ("resource", resource.resource_key, resource.resource_version, resource),
            (
                "credential",
                credential.credential_key,
                credential.credential_version,
                credential,
            ),
            ("delegation", delegation.lease_id, delegation.delegation_epoch, delegation),
            ("policy", policy.policy_key, policy.policy_epoch, policy),
        )
        for authority_kind, authority_key, expected_epoch, record in sorted(
            fence_records, key=lambda item: (item[0], item[1])
        ):
            self._lock_fence(
                db,
                tenant_id=proposal.tenant_id,
                authority_kind=authority_kind,
                authority_key=authority_key,
                expected_epoch=expected_epoch,
                record=record,
            )
        if (operation.operation_key, operation.operation_version) != (
            proposal.operation_key,
            proposal.operation_version,
        ):
            raise EffectAdmissionRefused("effect_admission_operation_version_mismatch")
        if (resource.resource_key, resource.resource_version) != (
            proposal.resource_key,
            proposal.resource_version,
        ):
            raise EffectAdmissionRefused("effect_admission_resource_version_mismatch")
        if (credential.credential_key, credential.credential_version) != (
            proposal.credential_key,
            proposal.credential_version,
        ):
            raise EffectAdmissionRefused("effect_admission_credential_version_mismatch")
        if (delegation.lease_id, delegation.delegation_epoch) != (
            proposal.delegation_lease_id,
            proposal.delegation_epoch,
        ):
            raise EffectAdmissionRefused("effect_admission_delegation_version_mismatch")
        if (policy.policy_key, policy.policy_epoch) != (
            proposal.policy_key,
            proposal.policy_epoch,
        ):
            raise EffectAdmissionRefused("effect_admission_policy_version_mismatch")
        if (
            proposal.policy_epoch == "legacy-unversioned"
            or delegation.delegation_authority_epoch == "legacy-unversioned"
        ):
            raise EffectAdmissionRefused("legacy_authority_cannot_admit_effect")
        if not (
            proposal.tenant_id
            == resource.tenant_id
            == credential.tenant_id
            == delegation.tenant_id
            == policy.tenant_id
        ):
            raise EffectAdmissionRefused("effect_admission_cross_tenant_binding")
        if (
            proposal.principal_user_id != credential.principal_user_id
            or proposal.principal_user_id != delegation.principal_user_id
            or proposal.actor_kind != delegation.actor_kind
            or proposal.actor_id != credential.actor_id
            or proposal.actor_id != delegation.actor_id
            or proposal.agent_id != delegation.agent_id
            or proposal.goal_run_id != delegation.goal_run_id
        ):
            raise EffectAdmissionRefused("effect_admission_actor_binding_mismatch")
        if not (
            operation.capability
            == credential.capability
            == delegation.capability
            == policy.capability
        ):
            raise EffectAdmissionRefused("effect_admission_capability_mismatch")
        if (operation.adapter_id, operation.adapter_version) != (
            credential.adapter_id,
            credential.adapter_version,
        ):
            raise EffectAdmissionRefused("effect_admission_adapter_mismatch")
        if proposal.budget_microunits > policy.max_budget_microunits:
            raise EffectAdmissionRefused("effect_admission_budget_exceeded")
        if _trusted_aware(delegation.valid_until) <= now:
            raise EffectAdmissionRefused("effect_admission_delegation_expired")
        if _trusted_aware(policy.approval_expires_at) <= now:
            raise EffectAdmissionRefused("effect_admission_policy_expired")
        if _trusted_aware(proposal.created_at) > now:
            raise EffectAdmissionRefused("effect_admission_proposal_from_future")
        if policy.authorization_kind == "machine_policy" and (
            operation.risk in ("high", "critical") or operation.reversibility == "irreversible"
        ):
            raise EffectAdmissionRefused("high_consequence_effect_requires_human_review")
        draft = EffectIntentDraft(
            intent_id=proposal.intent_id,
            tenant_id=proposal.tenant_id,
            principal_user_id=proposal.principal_user_id,
            actor_kind=proposal.actor_kind,
            actor_id=proposal.actor_id,
            agent_id=proposal.agent_id,
            goal_run_id=proposal.goal_run_id,
            delegation_lease_id=delegation.lease_id,
            delegation_epoch=delegation.delegation_epoch,
            effect_kind=operation.effect_kind,
            operation_schema_id=operation.schema_id,
            operation_schema_version=operation.schema_version,
            resource_ref=resource.resource_ref,
            resource_version=resource.resource_version,
            arguments_ref=proposal.arguments_ref,
            arguments_digest=proposal.arguments_digest,
            capability=operation.capability,
            operation_key=operation.operation_key,
            operation_version=operation.operation_version,
            delegation_authority_epoch=delegation.delegation_authority_epoch,
            policy_epoch=policy.policy_epoch,
            adapter_id=operation.adapter_id,
            adapter_version=operation.adapter_version,
            credential_scope_ref=credential.credential_scope_ref,
            credential_version=credential.credential_version,
            risk=operation.risk,
            budget_microunits=proposal.budget_microunits,
            preconditions=resource.preconditions,
            postconditions=resource.postconditions,
            reversibility=operation.reversibility,
            compensation=operation.compensation,
            irreversible_reason=operation.irreversible_reason,
            idempotency_key=proposal.idempotency_key,
            max_attempts=policy.max_attempts,
            created_at=proposal.created_at,
        )
        return draft, policy

    def create_approval_request(
        self, *, tenant_id: str, principal_user_id: str, proposal_id: str
    ) -> str:
        now = self._now()
        try:
            with self._session() as db, db.begin():
                draft, policy = self._reconstruct(db, proposal_id=proposal_id, now=now)
                if (draft.tenant_id, draft.principal_user_id) != (tenant_id, principal_user_id):
                    raise EffectAdmissionRefused(
                        "effect_admission_authenticated_principal_mismatch"
                    )
                request_id = f"approval-request:{uuid.uuid4().hex}"
                db.add(
                    EffectApprovalRequestRow(
                        id=request_id,
                        tenant_id=draft.tenant_id,
                        principal_user_id=draft.principal_user_id,
                        proposal_id=proposal_id,
                        intent_id=draft.intent_id,
                        authorization_kind=policy.authorization_kind,
                        intent_digest=effect_intent_digest(draft),
                        policy_epoch=draft.policy_epoch,
                        delegation_authority_epoch=draft.delegation_authority_epoch,
                        reviewer_authority_epoch=policy.reviewer_authority_epoch,
                        machine_authority_id=policy.machine_authority_id,
                        machine_authority_version=policy.machine_authority_version,
                        expires_at=policy.approval_expires_at,
                        reviewer_role_ids=list(policy.reviewer_role_ids),
                        reviewer_user_ids=list(policy.reviewer_user_ids),
                        draft_payload=draft.model_dump(mode="json"),
                        created_at=now,
                    )
                )
        except IntegrityError as exc:
            raise EffectAdmissionRefused("effect_approval_request_persistence_refused") from exc
        return request_id

    def approve(
        self,
        *,
        approval_request_id: str,
        scope: TenantScope,
    ) -> EffectIntent:
        """Consume a human approval as the authenticated tenant principal.

        ``scope`` is server-owned authentication context.  Accepting tenant or
        reviewer identity as independent caller strings would let an eventual
        route bind authorization to request payload instead of authentication.
        """

        tenant_id = scope.tenant_id
        reviewer_user_id = scope.user_id
        if reviewer_user_id is None:
            raise EffectAdmissionRefused("effect_approval_authenticated_reviewer_required")
        now = self._now()
        try:
            with self._session() as db, db.begin():
                row = db.scalar(
                    select(EffectApprovalRequestRow)
                    .where(
                        EffectApprovalRequestRow.id == approval_request_id,
                        EffectApprovalRequestRow.tenant_id == tenant_id,
                    )
                    .with_for_update()
                )
                if row is None:
                    raise EffectAdmissionRefused("effect_approval_request_not_found")
                if row.authorization_kind != "human_review":
                    raise EffectAdmissionRefused("effect_authorization_kind_mismatch")
                if db.scalar(
                    select(EffectApprovalConsumptionRow.id).where(
                        EffectApprovalConsumptionRow.approval_request_id == approval_request_id
                    )
                ):
                    raise EffectAdmissionRefused("effect_approval_request_already_consumed")
                reviewer = self._catalogue.resolve_reviewer(
                    db, tenant_id=tenant_id, user_id=reviewer_user_id
                )
                self._lock_fence(
                    db,
                    tenant_id=tenant_id,
                    authority_kind="reviewer",
                    authority_key=reviewer_user_id,
                    expected_epoch=row.reviewer_authority_epoch,
                    record=reviewer,
                )
                if (reviewer.tenant_id, reviewer.user_id) != (tenant_id, reviewer_user_id):
                    raise EffectAdmissionRefused("effect_approval_reviewer_identity_mismatch")
                if reviewer.user_id == row.principal_user_id:
                    raise EffectAdmissionRefused("effect_approval_self_review_refused")
                allowed_roles = set(row.reviewer_role_ids or [])
                selected_roles = allowed_roles.intersection(reviewer.role_ids)
                allowed_users = set(row.reviewer_user_ids or [])
                if not selected_roles or (allowed_users and reviewer.user_id not in allowed_users):
                    raise EffectAdmissionRefused("effect_approval_reviewer_not_authorized")
                if now >= _database_aware(row.expires_at):
                    raise EffectAdmissionRefused("effect_approval_request_expired")
                if (reviewer.policy_epoch, reviewer.reviewer_authority_epoch) != (
                    row.policy_epoch,
                    row.reviewer_authority_epoch,
                ):
                    raise EffectAdmissionRefused("effect_approval_epoch_stale")

                # Re-resolve every versioned source.  Persisted JSON is audit
                # evidence, never authority by itself.
                draft, policy = self._reconstruct(db, proposal_id=row.proposal_id, now=now)
                digest = effect_intent_digest(draft)
                if (
                    digest != row.intent_digest
                    or draft.model_dump(mode="json") != row.draft_payload
                    or draft.intent_id != row.intent_id
                    or policy.policy_epoch != row.policy_epoch
                    or draft.delegation_authority_epoch != row.delegation_authority_epoch
                    or policy.authorization_kind != row.authorization_kind
                    or policy.reviewer_authority_epoch != row.reviewer_authority_epoch
                    or policy.machine_authority_id != row.machine_authority_id
                    or policy.machine_authority_version != row.machine_authority_version
                    or _trusted_aware(policy.approval_expires_at) != _database_aware(row.expires_at)
                    or list(policy.reviewer_role_ids) != row.reviewer_role_ids
                    or list(policy.reviewer_user_ids) != row.reviewer_user_ids
                ):
                    raise EffectAdmissionRefused("effect_approval_request_tampered_or_stale")

                consumption_id = f"approval-consumption:{uuid.uuid4().hex}"
                approval = ApprovalBinding(
                    approval_request_id=row.id,
                    decision_id=consumption_id,
                    authorization_kind="human_review",
                    effect_digest=digest,
                    policy_epoch=draft.policy_epoch,
                    delegation_authority_epoch=draft.delegation_authority_epoch,
                    reviewer_authority_epoch=reviewer.reviewer_authority_epoch,
                    authorized_by_user_id=reviewer.user_id,
                    machine_authority_id="not-applicable",
                    machine_authority_version="not-applicable",
                    expires_at=_database_aware(row.expires_at),
                )
                intent = EffectIntent(**draft.model_dump(), authorization=approval)
                db.add(
                    EffectApprovalConsumptionRow(
                        id=consumption_id,
                        tenant_id=draft.tenant_id,
                        approval_request_id=row.id,
                        intent_id=draft.intent_id,
                        authorization_kind="human_review",
                        authorization_actor_id=reviewer.user_id,
                        reviewer_user_id=reviewer.user_id,
                        reviewer_role_id=sorted(selected_roles)[0],
                        decision="approved",
                        intent_digest=digest,
                        policy_epoch=draft.policy_epoch,
                        delegation_authority_epoch=draft.delegation_authority_epoch,
                        reviewer_authority_epoch=reviewer.reviewer_authority_epoch,
                        machine_authority_id="not-applicable",
                        machine_authority_version="not-applicable",
                        approval_expires_at=_database_aware(row.expires_at),
                        consumed_at=now,
                    )
                )
                db.add(self._intent_row(intent, consumption_id=consumption_id))
            return intent
        except IntegrityError as exc:
            raise EffectAdmissionRefused("effect_approval_persistence_refused") from exc

    def authorize_autonomous(self, *, approval_request_id: str, tenant_id: str) -> EffectIntent:
        now = self._now()
        try:
            with self._session() as db, db.begin():
                row = db.scalar(
                    select(EffectApprovalRequestRow)
                    .where(
                        EffectApprovalRequestRow.id == approval_request_id,
                        EffectApprovalRequestRow.tenant_id == tenant_id,
                    )
                    .with_for_update()
                )
                if row is None:
                    raise EffectAdmissionRefused("effect_approval_request_not_found")
                if row.authorization_kind != "machine_policy":
                    raise EffectAdmissionRefused("effect_authorization_kind_mismatch")
                if db.scalar(
                    select(EffectApprovalConsumptionRow.id).where(
                        EffectApprovalConsumptionRow.approval_request_id == row.id
                    )
                ):
                    raise EffectAdmissionRefused("effect_approval_request_already_consumed")
                if now >= _database_aware(row.expires_at):
                    raise EffectAdmissionRefused("effect_approval_request_expired")

                machine = self._catalogue.resolve_machine_authority(
                    db,
                    tenant_id=tenant_id,
                    authority_id=row.machine_authority_id,
                    version=row.machine_authority_version,
                )
                self._lock_fence(
                    db,
                    tenant_id=tenant_id,
                    authority_kind="machine",
                    authority_key=machine.authority_id,
                    expected_epoch=machine.authority_version,
                    record=machine,
                )
                draft, policy = self._reconstruct(db, proposal_id=row.proposal_id, now=now)
                digest = effect_intent_digest(draft)
                if (
                    (machine.tenant_id, machine.policy_epoch, machine.capability)
                    != (tenant_id, draft.policy_epoch, draft.capability)
                    or _trusted_aware(machine.valid_until) <= now
                    or (machine.authority_id, machine.authority_version)
                    != (row.machine_authority_id, row.machine_authority_version)
                    or digest != row.intent_digest
                    or draft.model_dump(mode="json") != row.draft_payload
                    or draft.intent_id != row.intent_id
                    or policy.authorization_kind != "machine_policy"
                    or policy.policy_epoch != row.policy_epoch
                    or draft.delegation_authority_epoch != row.delegation_authority_epoch
                    or policy.reviewer_authority_epoch != row.reviewer_authority_epoch
                    or _trusted_aware(policy.approval_expires_at) != _database_aware(row.expires_at)
                ):
                    raise EffectAdmissionRefused("effect_machine_authority_tampered_or_stale")

                consumption_id = f"approval-consumption:{uuid.uuid4().hex}"
                authorization = ApprovalBinding(
                    approval_request_id=row.id,
                    decision_id=consumption_id,
                    authorization_kind="machine_policy",
                    effect_digest=digest,
                    policy_epoch=draft.policy_epoch,
                    delegation_authority_epoch=draft.delegation_authority_epoch,
                    reviewer_authority_epoch="not-applicable",
                    authorized_by_user_id=None,
                    machine_authority_id=machine.authority_id,
                    machine_authority_version=machine.authority_version,
                    expires_at=_database_aware(row.expires_at),
                )
                intent = EffectIntent(**draft.model_dump(), authorization=authorization)
                db.add(
                    EffectApprovalConsumptionRow(
                        id=consumption_id,
                        tenant_id=draft.tenant_id,
                        approval_request_id=row.id,
                        intent_id=draft.intent_id,
                        authorization_kind="machine_policy",
                        authorization_actor_id=machine.authority_id,
                        reviewer_user_id=None,
                        reviewer_role_id=None,
                        decision="machine_authorized",
                        intent_digest=digest,
                        policy_epoch=draft.policy_epoch,
                        delegation_authority_epoch=draft.delegation_authority_epoch,
                        reviewer_authority_epoch="not-applicable",
                        machine_authority_id=machine.authority_id,
                        machine_authority_version=machine.authority_version,
                        approval_expires_at=_database_aware(row.expires_at),
                        consumed_at=now,
                    )
                )
                db.add(self._intent_row(intent, consumption_id=consumption_id))
            return intent
        except IntegrityError as exc:
            raise EffectAdmissionRefused("effect_authorization_persistence_refused") from exc

    @staticmethod
    def _intent_row(intent: EffectIntent, *, consumption_id: str) -> EffectIntentRow:
        assert intent.authorization is not None
        pre = [item.model_dump(mode="json") for item in intent.preconditions]
        post = [item.model_dump(mode="json") for item in intent.postconditions]
        return EffectIntentRow(
            id=intent.intent_id,
            tenant_id=intent.tenant_id,
            principal_user_id=intent.principal_user_id,
            actor_kind=intent.actor_kind,
            actor_id=intent.actor_id,
            agent_id=intent.agent_id,
            agent_goal_run_id=intent.goal_run_id,
            delegation_lease_id=intent.delegation_lease_id,
            delegation_epoch=intent.delegation_epoch,
            operation_key=intent.operation_key,
            operation_version=intent.operation_version,
            effect_kind=intent.effect_kind,
            schema_id=intent.operation_schema_id,
            schema_version=intent.operation_schema_version,
            resource_ref=intent.resource_ref,
            resource_version=intent.resource_version,
            arguments_ref=intent.arguments_ref,
            arguments_digest=intent.arguments_digest,
            capability=intent.capability,
            delegation_authority_epoch=intent.delegation_authority_epoch,
            policy_epoch=intent.policy_epoch,
            adapter_id=intent.adapter_id,
            adapter_version=intent.adapter_version,
            credential_scope_ref=intent.credential_scope_ref,
            credential_version=intent.credential_version,
            risk=intent.risk,
            budget_microunits=intent.budget_microunits,
            preconditions_ref=(f"approval-request:{intent.authorization.approval_request_id}:pre"),
            preconditions_digest=_snapshot_digest(pre),
            postconditions_ref=(
                f"approval-request:{intent.authorization.approval_request_id}:post"
            ),
            postconditions_digest=_snapshot_digest(post),
            reversibility=intent.reversibility,
            approval_required=True,
            approval_checkpoint_id=None,
            approval_decision_id=None,
            approval_decision_kind=None,
            approval_reviewer_user_id=intent.authorization.authorized_by_user_id,
            approval_effect_digest=intent.authorization.effect_digest,
            approval_policy_epoch=intent.authorization.policy_epoch,
            approval_delegation_authority_epoch=(intent.authorization.delegation_authority_epoch),
            approval_reviewer_authority_epoch=(intent.authorization.reviewer_authority_epoch),
            authorization_kind=intent.authorization.authorization_kind,
            authorization_actor_id=(
                intent.authorization.authorized_by_user_id
                or intent.authorization.machine_authority_id
            ),
            machine_authority_id=intent.authorization.machine_authority_id,
            machine_authority_version=intent.authorization.machine_authority_version,
            approval_expires_at=intent.authorization.expires_at,
            approval_request_id=intent.authorization.approval_request_id,
            approval_consumption_id=consumption_id,
            idempotency_key=intent.idempotency_key,
            intent_digest=effect_intent_digest(intent),
            max_attempts=intent.max_attempts,
            created_at=intent.created_at,
        )


__all__ = [
    "EffectAdmissionRefused",
    "EffectIntentAdmission",
    "MachineAuthority",
    "RefusingEffectAdmissionCatalogue",
    "RegisteredCredentialScope",
    "RegisteredDelegation",
    "RegisteredOperation",
    "RegisteredPolicy",
    "RegisteredResource",
    "ReviewerAuthority",
    "StoredEffectProposal",
    "authority_record_digest",
]
