from datetime import UTC, datetime, timedelta

import pytest
from app.office.eligibility import (
    OrganizationEligibilityFacts,
    organization_workspace_is_eligible,
    require_organization_workspace_eligibility,
)
from app.office.enums import OrganizationAuthorityState, ReconciliationState
from app.office.errors import OrganizationWorkspaceIneligibleError
from pydantic import ValidationError


def _facts(**updates: object) -> OrganizationEligibilityFacts:
    now = datetime.now(UTC)
    values = {
        "tenant_id": "tenant-1",
        "organization_id": "org-1",
        "organization_tenant_id": "tenant-1",
        "creator_user_id": "user-1",
        "creator_tenant_id": "tenant-1",
        "organization_active": True,
        "creator_active": True,
        "creator_unlocked": True,
        "creator_has_create_permission": True,
        "creator_step_up_phishing_resistant": True,
        "creator_step_up_current": True,
        "authority_state": OrganizationAuthorityState.VERIFIED_ACTIVE,
        "verification_has_provenance": True,
        "policy_version": 4,
        "required_policy_version": 4,
        "entitlement_version": 7,
        "required_entitlement_version": 7,
        "security_policy_version": 9,
        "required_security_policy_version": 9,
        "security_posture_satisfied": True,
        "reconciliation_state": ReconciliationState.SATISFIED,
        "authority_epoch": 2,
        "required_authority_epoch": 2,
        "verification_valid_until": now + timedelta(hours=1),
        "evaluated_at": now,
    }
    values.update(updates)
    return OrganizationEligibilityFacts(**values)


def test_all_current_server_facts_are_required() -> None:
    assert organization_workspace_is_eligible(_facts())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("organization_tenant_id", "tenant-2"),
        ("creator_tenant_id", "tenant-2"),
        ("organization_active", False),
        ("creator_active", False),
        ("creator_unlocked", False),
        ("creator_has_create_permission", False),
        ("creator_step_up_phishing_resistant", False),
        ("creator_step_up_current", False),
        ("authority_state", OrganizationAuthorityState.SUSPENDED),
        ("verification_has_provenance", False),
        ("policy_version", 3),
        ("entitlement_version", 6),
        ("security_policy_version", 8),
        ("security_posture_satisfied", False),
        ("reconciliation_state", ReconciliationState.PENDING),
        ("authority_epoch", 3),
    ],
)
def test_each_missing_condition_fails_closed(field: str, value: object) -> None:
    facts = _facts(**{field: value})
    assert not organization_workspace_is_eligible(facts)
    with pytest.raises(
        OrganizationWorkspaceIneligibleError, match="organization workspace is unavailable"
    ):
        require_organization_workspace_eligibility(facts)


def test_expired_verification_fails_closed() -> None:
    now = datetime.now(UTC)
    assert not organization_workspace_is_eligible(
        _facts(verification_valid_until=now, evaluated_at=now)
    )


def test_coerced_boolean_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _facts(organization_active=1)


def test_cross_tenant_creator_and_organization_fail_as_confused_deputies() -> None:
    assert not organization_workspace_is_eligible(_facts(creator_tenant_id="tenant-attacker"))
    assert not organization_workspace_is_eligible(_facts(organization_tenant_id="tenant-attacker"))
