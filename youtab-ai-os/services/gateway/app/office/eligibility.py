"""Pure, fail-closed organization Workspace eligibility evaluation."""

from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt, model_validator

from .contracts import AuthorityIdentifier
from .enums import OrganizationAuthorityState, ReconciliationState
from .errors import OrganizationWorkspaceIneligibleError


class OrganizationEligibilityFacts(BaseModel):
    """Current facts resolved by the server; no client claims belong here."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    tenant_id: AuthorityIdentifier
    organization_id: AuthorityIdentifier
    organization_tenant_id: AuthorityIdentifier
    creator_user_id: AuthorityIdentifier
    creator_tenant_id: AuthorityIdentifier
    organization_active: StrictBool
    creator_active: StrictBool
    creator_unlocked: StrictBool
    creator_has_create_permission: StrictBool
    creator_step_up_phishing_resistant: StrictBool
    creator_step_up_current: StrictBool
    authority_state: OrganizationAuthorityState
    verification_has_provenance: StrictBool
    policy_version: StrictInt
    required_policy_version: StrictInt
    entitlement_version: StrictInt
    required_entitlement_version: StrictInt
    security_policy_version: StrictInt
    required_security_policy_version: StrictInt
    security_posture_satisfied: StrictBool
    reconciliation_state: ReconciliationState
    authority_epoch: StrictInt
    required_authority_epoch: StrictInt
    verification_valid_until: datetime
    evaluated_at: datetime

    @model_validator(mode="after")
    def _versions_and_times_are_well_formed(self) -> "OrganizationEligibilityFacts":
        versions = (
            self.policy_version,
            self.required_policy_version,
            self.entitlement_version,
            self.required_entitlement_version,
            self.security_policy_version,
            self.required_security_policy_version,
            self.authority_epoch,
            self.required_authority_epoch,
        )
        if any(value < 1 for value in versions):
            raise OrganizationWorkspaceIneligibleError("organization workspace is unavailable")
        if (
            self.verification_valid_until.tzinfo is None
            or self.verification_valid_until.utcoffset() is None
            or self.evaluated_at.tzinfo is None
            or self.evaluated_at.utcoffset() is None
        ):
            raise OrganizationWorkspaceIneligibleError("organization workspace is unavailable")
        return self


def organization_workspace_is_eligible(facts: OrganizationEligibilityFacts) -> bool:
    """Return true only when every independently required predicate is current."""

    evaluated_at = facts.evaluated_at.astimezone(UTC)
    valid_until = facts.verification_valid_until.astimezone(UTC)
    return all(
        (
            facts.tenant_id == facts.organization_tenant_id == facts.creator_tenant_id,
            facts.organization_active,
            facts.creator_active,
            facts.creator_unlocked,
            facts.creator_has_create_permission,
            facts.creator_step_up_phishing_resistant,
            facts.creator_step_up_current,
            facts.authority_state is OrganizationAuthorityState.VERIFIED_ACTIVE,
            facts.verification_has_provenance,
            facts.policy_version == facts.required_policy_version,
            facts.entitlement_version == facts.required_entitlement_version,
            facts.security_policy_version == facts.required_security_policy_version,
            facts.security_posture_satisfied,
            facts.reconciliation_state is ReconciliationState.SATISFIED,
            facts.authority_epoch == facts.required_authority_epoch,
            valid_until > evaluated_at,
        )
    )


def require_organization_workspace_eligibility(facts: OrganizationEligibilityFacts) -> None:
    """Raise one non-enumerating denial for every ineligible condition."""

    if not organization_workspace_is_eligible(facts):
        raise OrganizationWorkspaceIneligibleError("organization workspace is unavailable")
