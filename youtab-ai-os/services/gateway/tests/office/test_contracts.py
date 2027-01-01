import ast
import secrets
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from app.office.contracts import (
    InvitationVerifierDigest,
    OrganizationWorkspaceAuthority,
    Workspace,
    WorkspaceAuthorityEvent,
    WorkspaceInvitation,
    WorkspaceOutboxRecord,
)
from app.office.enums import (
    AuthorityEventKind,
    InvitationState,
    MembershipRole,
    OrganizationAuthorityState,
    ReconciliationState,
    WorkspaceKind,
    WorkspaceState,
)
from pydantic import ValidationError


def test_workspace_kind_requires_exclusive_binding() -> None:
    base = {
        "tenant_id": "tenant-1",
        "workspace_id": "workspace-1",
        "state": WorkspaceState.ACTIVE,
        "version": 1,
        "authority_epoch": 1,
    }
    private = Workspace(**base, kind=WorkspaceKind.PRIVATE, private_owner_user_id="user-1")
    assert private.organization_id is None
    with pytest.raises(ValidationError):
        Workspace(
            **base,
            kind=WorkspaceKind.PRIVATE,
            private_owner_user_id="user-1",
            organization_id="org-1",
        )
    with pytest.raises(ValidationError):
        Workspace(**base, kind=WorkspaceKind.ORGANIZATION)


def test_invitation_is_secret_free_and_bounded_to_72_hours() -> None:
    now = datetime.now(UTC)
    values = {
        "tenant_id": "tenant-1",
        "workspace_id": "workspace-1",
        "invitation_id": "invitation-1",
        "target_user_id": "user-2",
        "target_identity_ref": "identity:user-2",
        "offered_role": MembershipRole.MEMBER,
        "inviter_user_id": "user-1",
        "inviter_authorization_version": 1,
        "policy_version": 1,
        "nonce_id": "nonce-1",
        "provenance_ref": "invite:test-1",
        "state": InvitationState.PENDING,
        "created_at": now,
        "expires_at": now + timedelta(hours=72),
    }
    invitation = WorkspaceInvitation(**values)
    assert "token" not in invitation.model_dump()
    assert "hash" not in invitation.model_dump()
    with pytest.raises(ValidationError, match="within 72 hours"):
        WorkspaceInvitation(**(values | {"expires_at": now + timedelta(hours=72, seconds=1)}))
    with pytest.raises(ValidationError):
        WorkspaceInvitation(**(values | {"raw_token": "secret"}))
    with pytest.raises(ValidationError):
        WorkspaceInvitation(
            **(
                values
                | {
                    "state": InvitationState.ACCEPTED,
                    "consumed_at": now + timedelta(hours=73),
                }
            )
        )
    with pytest.raises(ValidationError, match="outside its validity window"):
        WorkspaceInvitation(
            **(
                values
                | {
                    "state": InvitationState.ACCEPTED,
                    "consumed_at": values["expires_at"],
                }
            )
        )


def test_persistence_verifier_digest_is_fixed_typed_and_not_serialized() -> None:
    verifier = InvitationVerifierDigest(invitation_id="invitation-1", digest="a" * 64)
    assert verifier.digest == "a" * 64
    assert "digest" not in repr(verifier)
    assert "digest" not in verifier.model_dump()
    assert "digest" not in verifier.model_dump_json()
    assert set(verifier.model_dump()) == {
        "schema_version",
        "invitation_id",
        "algorithm",
        "algorithm_version",
    }


@pytest.mark.parametrize(
    "unsafe_digest",
    ["raw-invitation-secret", "A" * 64, "a" * 63, "a" * 65, secrets.token_urlsafe(32)],
)
def test_persistence_verifier_rejects_raw_or_malformed_values(unsafe_digest: str) -> None:
    with pytest.raises(ValidationError):
        InvitationVerifierDigest(invitation_id="invitation-1", digest=unsafe_digest)


def test_verifier_digest_cannot_enter_event_or_outbox() -> None:
    now = datetime.now(UTC)
    event = WorkspaceAuthorityEvent(
        event_id="event-1",
        event_kind=AuthorityEventKind.INVITATION_CREATED,
        occurred_at=now,
        tenant_id="tenant-1",
        workspace_id="workspace-1",
        invitation_id="invitation-1",
        authorization_version=1,
        workspace_epoch=1,
        correlation_ref="request:req-1",
    )
    with pytest.raises(ValidationError):
        WorkspaceAuthorityEvent(**event.model_dump(), digest="a" * 64)
    with pytest.raises(ValidationError):
        WorkspaceOutboxRecord(outbox_id="outbox-1", event=event, created_at=now, digest="a" * 64)


def test_verified_organization_authority_requires_complete_evidence() -> None:
    values = {
        "tenant_id": "tenant-1",
        "organization_id": "org-1",
        "state": OrganizationAuthorityState.VERIFIED_ACTIVE,
        "verification_provenance_ref": "verification:case-1",
        "policy_version": 1,
        "entitlement_version": 1,
        "security_posture_satisfied": True,
        "verification_valid_until": datetime.now(UTC) + timedelta(days=1),
        "authority_epoch": 1,
        "reconciliation_state": ReconciliationState.SATISFIED,
    }
    assert (
        OrganizationWorkspaceAuthority(**values).state is OrganizationAuthorityState.VERIFIED_ACTIVE
    )
    with pytest.raises(ValidationError):
        OrganizationWorkspaceAuthority(**(values | {"verification_provenance_ref": None}))


def test_outbox_carries_only_typed_secret_free_event() -> None:
    now = datetime.now(UTC)
    event = WorkspaceAuthorityEvent(
        event_id="event-1",
        event_kind=AuthorityEventKind.ACCESS_DENIED,
        occurred_at=now,
        tenant_id="tenant-1",
        workspace_id="workspace-1",
        authorization_version=2,
        workspace_epoch=3,
        correlation_ref="request:req-1",
    )
    record = WorkspaceOutboxRecord(outbox_id="outbox-1", event=event, created_at=now)
    assert "payload" not in record.model_dump()
    assert "secret" not in record.model_dump_json().lower()
    with pytest.raises(ValidationError):
        WorkspaceOutboxRecord(
            outbox_id="outbox-1", event=event, created_at=now, payload={"token": "x"}
        )
    with pytest.raises(ValidationError):
        record.event.workspace_epoch = 4  # type: ignore[misc]


def test_identity_references_reject_blank_wildcard_and_oversize_values() -> None:
    base = {
        "tenant_id": "tenant-1",
        "workspace_id": "workspace-1",
        "kind": WorkspaceKind.PRIVATE,
        "state": WorkspaceState.ACTIVE,
        "private_owner_user_id": "user-1",
        "version": 1,
        "authority_epoch": 1,
    }
    for invalid in ("", "*", "x" * 129):
        with pytest.raises(ValidationError):
            Workspace(**(base | {"tenant_id": invalid}))


def test_invitation_schema_and_source_exclude_token_and_verifier_hash_fields() -> None:
    fields = set(WorkspaceInvitation.model_fields)
    forbidden = {"token", "raw_token", "verifier", "verifier_hash", "nonce_hash"}
    assert fields.isdisjoint(forbidden)
    source = (Path(__file__).parents[2] / "app" / "office" / "contracts.py").read_text(
        encoding="utf-8"
    )
    assert "verifier_hash" not in source
    assert "raw_token" not in source


def test_opaque_references_reject_emails_urls_and_token_shaped_values() -> None:
    now = datetime.now(UTC)
    base = {
        "event_id": "event-1",
        "event_kind": AuthorityEventKind.ACCESS_DENIED,
        "occurred_at": now,
        "tenant_id": "tenant-1",
        "workspace_id": "workspace-1",
        "authorization_version": 1,
        "workspace_epoch": 1,
    }
    for unsafe in (
        "person@example.com",
        "https://example.test/case",
        "abc/def+ghi=",
        secrets.token_urlsafe(32),
        "unknown:req-1",
    ):
        with pytest.raises(ValidationError):
            WorkspaceAuthorityEvent(**base, correlation_ref=unsafe)


def test_contracts_reject_coercion_and_naive_evidence_times() -> None:
    now = datetime.now(UTC)
    with pytest.raises(ValidationError):
        WorkspaceAuthorityEvent(
            event_id="event-1",
            event_kind=AuthorityEventKind.ACCESS_DENIED,
            occurred_at=now.replace(tzinfo=None),
            tenant_id="tenant-1",
            workspace_id="workspace-1",
            authorization_version=1,
            workspace_epoch=1,
            correlation_ref="request:req-1",
        )
    with pytest.raises(ValidationError):
        Workspace(
            tenant_id="tenant-1",
            workspace_id="workspace-1",
            kind=WorkspaceKind.PRIVATE,
            state=WorkspaceState.ACTIVE,
            private_owner_user_id="user-1",
            version="1",
            authority_epoch=1,
        )


def test_office_contract_modules_have_no_runtime_or_persistence_imports() -> None:
    office_dir = Path(__file__).parents[2] / "app" / "office"
    allowed_roots = {"collections", "datetime", "enum", "types", "typing", "pydantic"}
    contract_modules = {
        "__init__.py",
        "capabilities.py",
        "contracts.py",
        "eligibility.py",
        "enums.py",
        "errors.py",
        "scope.py",
    }
    for module_name in contract_modules:
        path = office_dir / module_name
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] in allowed_roots for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.level == 0:
                    assert module.split(".")[0] in allowed_roots
                else:
                    assert node.level == 1
