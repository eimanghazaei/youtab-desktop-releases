"""Strict, immutable, I/O-free Workspace Authority contracts."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StringConstraints,
    model_validator,
)

from .enums import (
    AuthorityEventKind,
    InvitationState,
    MembershipRole,
    MembershipState,
    OrganizationAuthorityState,
    ReconciliationState,
    WorkspaceKind,
    WorkspaceState,
)
from .errors import InvalidWorkspaceContractError

SCHEMA_VERSION: Literal["1.0"] = "1.0"
SafeReference = Annotated[
    str,
    StringConstraints(
        min_length=5,
        max_length=128,
        strip_whitespace=True,
        pattern=(
            r"^(?:authority|case|correlation|identity|invite|policy|request|verification):"
            r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}$"
        ),
    ),
]
Sha256Digest = Annotated[
    str,
    StringConstraints(min_length=64, max_length=64, pattern=r"^[a-f0-9]{64}$"),
]
AuthorityIdentifier = Annotated[
    str,
    StringConstraints(
        min_length=1,
        max_length=128,
        strip_whitespace=True,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$",
    ),
]


class AuthorityContract(BaseModel):
    model_config = ConfigDict(
        frozen=True, extra="forbid", strict=True, str_strip_whitespace=True, use_enum_values=False
    )

    schema_version: Literal["1.0"] = SCHEMA_VERSION


class Workspace(AuthorityContract):
    tenant_id: AuthorityIdentifier
    workspace_id: AuthorityIdentifier
    kind: WorkspaceKind
    state: WorkspaceState
    private_owner_user_id: AuthorityIdentifier | None = None
    organization_id: AuthorityIdentifier | None = None
    version: StrictInt = Field(ge=1)
    authority_epoch: StrictInt = Field(ge=1)

    @model_validator(mode="after")
    def _ownership_matches_kind(self) -> "Workspace":
        if self.kind is WorkspaceKind.PRIVATE:
            if self.private_owner_user_id is None or self.organization_id is not None:
                raise InvalidWorkspaceContractError(
                    "private workspace requires only a private owner"
                )
        elif self.organization_id is None or self.private_owner_user_id is not None:
            raise InvalidWorkspaceContractError(
                "organization workspace requires only an organization"
            )
        return self


class WorkspaceMembership(AuthorityContract):
    tenant_id: AuthorityIdentifier
    workspace_id: AuthorityIdentifier
    membership_id: AuthorityIdentifier
    user_id: AuthorityIdentifier
    generation: StrictInt = Field(ge=1)
    role: MembershipRole
    state: MembershipState
    authorization_version: StrictInt = Field(ge=1)


class WorkspaceInvitation(AuthorityContract):
    tenant_id: AuthorityIdentifier
    workspace_id: AuthorityIdentifier
    invitation_id: AuthorityIdentifier
    target_user_id: AuthorityIdentifier
    target_identity_ref: SafeReference
    offered_role: MembershipRole
    inviter_user_id: AuthorityIdentifier
    inviter_authorization_version: StrictInt = Field(ge=1)
    policy_version: StrictInt = Field(ge=1)
    nonce_id: AuthorityIdentifier
    provenance_ref: SafeReference
    state: InvitationState
    expires_at: datetime
    created_at: datetime
    consumed_at: datetime | None = None

    @model_validator(mode="after")
    def _lifecycle_is_bounded_and_consistent(self) -> "WorkspaceInvitation":
        if not _is_aware(self.created_at) or not _is_aware(self.expires_at):
            raise InvalidWorkspaceContractError("invitation timestamps must be timezone-aware")
        duration = self.expires_at - self.created_at
        if duration.total_seconds() <= 0 or duration.total_seconds() > 72 * 60 * 60:
            raise InvalidWorkspaceContractError("invitation expiry must be within 72 hours")
        if self.state is InvitationState.ACCEPTED:
            if self.consumed_at is None or not _is_aware(self.consumed_at):
                raise InvalidWorkspaceContractError(
                    "accepted invitation requires consumption evidence"
                )
            if not self.created_at <= self.consumed_at < self.expires_at:
                raise InvalidWorkspaceContractError(
                    "invitation consumption is outside its validity window"
                )
        elif self.consumed_at is not None:
            raise InvalidWorkspaceContractError(
                "unaccepted invitation cannot carry consumption evidence"
            )
        return self


class InvitationVerifierDigest(AuthorityContract):
    """Persistence-only verifier digest, separated from public invitation metadata.

    The digest remains accessible to the persistence adapter as an attribute but is excluded from
    normal serialization and representation. Raw invitation secrets have no field on this model.
    """

    invitation_id: AuthorityIdentifier
    algorithm: Literal["sha256"] = "sha256"
    algorithm_version: Literal[1] = 1
    digest: Sha256Digest = Field(repr=False, exclude=True)


class OrganizationWorkspaceAuthority(AuthorityContract):
    tenant_id: AuthorityIdentifier
    organization_id: AuthorityIdentifier
    state: OrganizationAuthorityState
    verification_provenance_ref: SafeReference | None = None
    policy_version: StrictInt = Field(ge=1)
    entitlement_version: StrictInt = Field(ge=1)
    security_posture_satisfied: StrictBool
    verification_valid_until: datetime | None = None
    authority_epoch: StrictInt = Field(ge=1)
    reconciliation_state: ReconciliationState

    @model_validator(mode="after")
    def _verified_state_requires_complete_evidence(self) -> "OrganizationWorkspaceAuthority":
        if self.state is OrganizationAuthorityState.VERIFIED_ACTIVE:
            if self.verification_provenance_ref is None or self.verification_valid_until is None:
                raise InvalidWorkspaceContractError(
                    "verified authority requires provenance and validity"
                )
            if not _is_aware(self.verification_valid_until):
                raise InvalidWorkspaceContractError("verification validity must be timezone-aware")
            if not self.security_posture_satisfied:
                raise InvalidWorkspaceContractError(
                    "verified authority requires satisfied security posture"
                )
            if self.reconciliation_state is not ReconciliationState.SATISFIED:
                raise InvalidWorkspaceContractError(
                    "verified authority requires satisfied reconciliation"
                )
        return self


class WorkspaceAuthorityEvent(AuthorityContract):
    """Secret-free event envelope; identifiers and bounded references only."""

    event_id: AuthorityIdentifier
    event_kind: AuthorityEventKind
    occurred_at: datetime
    tenant_id: AuthorityIdentifier
    workspace_id: AuthorityIdentifier
    actor_user_id: AuthorityIdentifier | None = None
    subject_user_id: AuthorityIdentifier | None = None
    membership_id: AuthorityIdentifier | None = None
    invitation_id: AuthorityIdentifier | None = None
    authorization_version: StrictInt = Field(ge=1)
    workspace_epoch: StrictInt = Field(ge=1)
    correlation_ref: SafeReference

    @model_validator(mode="after")
    def _event_time_is_aware(self) -> "WorkspaceAuthorityEvent":
        if not _is_aware(self.occurred_at):
            raise InvalidWorkspaceContractError("event time must be timezone-aware")
        return self


class WorkspaceOutboxRecord(AuthorityContract):
    """Durable publication record carrying the typed event, never an arbitrary payload."""

    outbox_id: AuthorityIdentifier
    topic: Literal["workspace.authority.v1"] = "workspace.authority.v1"
    event: WorkspaceAuthorityEvent
    created_at: datetime
    attempt_count: StrictInt = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _outbox_time_is_aware(self) -> "WorkspaceOutboxRecord":
        if not _is_aware(self.created_at):
            raise InvalidWorkspaceContractError("outbox time must be timezone-aware")
        return self


def _is_aware(value: datetime) -> bool:
    return value.tzinfo is not None and value.utcoffset() is not None
