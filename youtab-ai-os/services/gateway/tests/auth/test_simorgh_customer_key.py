"""Database-fresh Simorgh Bearer identity, isolated from legacy keys and sessions."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256

import pytest
from app.auth import dependencies
from app.auth.register_service import personal_tenant_id
from app.db.apikey_models import APIKey
from app.db.database import Base
from app.db.org_models import Organization
from app.db.user_models import ROLE_TENANT_ADMIN, ROLE_VIEWER, User
from app.inference import routes, simorgh
from app.memory.workspace_authority import resolve_private_memory_workspace
from app.office.enums import WorkspaceKind
from app.office.models import OrganizationWorkspaceAuthorityRecord, WorkspaceMembershipRecord, WorkspaceRecord
from fastapi import FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


@pytest.fixture
def customer(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine, tables=[
        Organization.__table__, User.__table__, APIKey.__table__,
        WorkspaceRecord.__table__, WorkspaceMembershipRecord.__table__,
    ])
    factory = sessionmaker(bind=engine)
    monkeypatch.setattr(dependencies, "SessionLocal", factory)
    account = personal_tenant_id("customer-1")
    raw = "YTB_" + "a" * 64
    with factory.begin() as db:
        db.add(User(id="customer-1", org_id=account, username="customer",
                    hashed_password=sha256(b"local-test-only").hexdigest()))
        db.flush()
        db.add(WorkspaceRecord(
            id="private-1", tenant_id=account, kind="private", state="active",
            display_name="Private", private_owner_user_id="customer-1", version=1,
            authority_epoch=1, created_by_user_id="customer-1",
        ))
        db.flush()
        db.add(WorkspaceMembershipRecord(
            id="member-1", tenant_id=account, workspace_id="private-1", user_id="customer-1",
            generation=1, role="owner", state="active", authorization_version=1,
            granted_by_user_id="customer-1", activated_at=datetime.now(UTC),
        ))
        db.add(APIKey(
            id="key-1", org_id=account, user_id="customer-1", name="pilot",
            hashed_key=sha256(raw.encode()).hexdigest(), scopes="simorgh:invoke",
            rate_limit="pending", active=True, key_kind="simorgh_customer",
            workspace_id="private-1", expires_at=datetime.now(UTC) + timedelta(days=1),
        ))
    yield factory, raw, account
    engine.dispose()


def _principal(raw):
    return dependencies.get_simorgh_principal(
        HTTPAuthorizationCredentials(scheme="Bearer", credentials=raw),
    )


def test_customer_key_derives_exact_account_workspace_without_session(customer):
    _, raw, account = customer
    assert _principal(raw) == {
        "user_id": "customer-1", "tenant_id": account, "organization_id": None,
        "workspace_id": "private-1", "session_id": None, "customer_key_id": "key-1",
        "retail_billing_account_id": account,
    }


def test_organization_key_requires_current_verified_workspace(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine, tables=[
        Organization.__table__, User.__table__, APIKey.__table__,
        OrganizationWorkspaceAuthorityRecord.__table__, WorkspaceRecord.__table__,
        WorkspaceMembershipRecord.__table__,
    ])
    factory = sessionmaker(bind=engine)
    raw = "YTB_" + "b" * 64
    with factory.begin() as db:
        db.add(Organization(id="org-a", name="Org A"))
        db.add(User(id="owner-a", org_id="org-a", username="owner-a",
                    hashed_password=sha256(b"local-test-only").hexdigest(), role=ROLE_TENANT_ADMIN))
        db.flush()
        db.add(OrganizationWorkspaceAuthorityRecord(
            id="authority-a", tenant_id="org-a", organization_id="org-a",
            state="verified_active", verification_provenance_ref="verification:test",
            policy_version=1, entitlement_version=1, security_posture_satisfied=True,
            verification_valid_until=datetime.now(UTC) + timedelta(hours=1),
            authority_epoch=1, reconciliation_state="satisfied", verified_by_user_id="owner-a",
        ))
        db.add(WorkspaceRecord(
            id="business-a", tenant_id="org-a", kind="organization", state="active",
            display_name="Business", organization_id="org-a", version=1,
            authority_epoch=1, created_by_user_id="owner-a",
        ))
        db.flush()
        db.add(WorkspaceMembershipRecord(
            id="member-a", tenant_id="org-a", workspace_id="business-a",
            user_id="owner-a", generation=1, role="owner", state="active",
            authorization_version=1, granted_by_user_id="owner-a",
            activated_at=datetime.now(UTC),
        ))
        db.add(APIKey(
            id="key-a", org_id="org-a", user_id="owner-a", name="org-pilot",
            hashed_key=sha256(raw.encode()).hexdigest(), scopes="simorgh:invoke",
            rate_limit="pending", active=True, key_kind="simorgh_customer",
            workspace_id="business-a", expires_at=datetime.now(UTC) + timedelta(days=1),
        ))
    monkeypatch.setattr(dependencies, "SessionLocal", factory)
    monkeypatch.setattr(simorgh, "SessionLocal", factory)
    principal = _principal(raw)
    assert principal["organization_id"] == "org-a"
    assert principal["retail_billing_account_id"] == "org-a"
    assert simorgh.workspace_for(principal).workspace_kind is WorkspaceKind.ORGANIZATION
    with factory.begin() as db:
        db.get(User, "owner-a").role = ROLE_VIEWER
    with pytest.raises(HTTPException) as demoted:
        _principal(raw)
    assert demoted.value.status_code == 403
    with factory.begin() as db:
        db.get(User, "owner-a").role = ROLE_TENANT_ADMIN
    with factory.begin() as db:
        membership = db.get(WorkspaceMembershipRecord, "member-a")
        membership.state = "revoked"
        membership.revoked_at = datetime.now(UTC)
        membership.revoked_by_user_id = "owner-a"
    with pytest.raises(HTTPException) as error:
        _principal(raw)
    assert error.value.status_code == 403
    engine.dispose()


@pytest.mark.parametrize("change", [
    {"active": False}, {"key_kind": "legacy"}, {"scopes": "chat:write"},
    {"expires_at": datetime(2020, 1, 1, tzinfo=UTC)}, {"workspace_id": "foreign"},
])
def test_customer_key_rechecks_live_key_and_workspace(customer, change):
    factory, raw, _ = customer
    with factory.begin() as db:
        key = db.get(APIKey, "key-1")
        for field, value in change.items():
            setattr(key, field, value)
    with pytest.raises(HTTPException) as error:
        _principal(raw)
    assert error.value.status_code in {401, 403}


@pytest.mark.parametrize("state", ["inactive_user", "locked_user", "inactive_account", "revoked_membership"])
def test_customer_key_rechecks_owner_and_membership(customer, state):
    factory, raw, account = customer
    with factory.begin() as db:
        if state == "inactive_user":
            db.get(User, "customer-1").active = False
        elif state == "locked_user":
            db.get(User, "customer-1").locked = True
        elif state == "inactive_account":
            db.add(Organization(id=account, name="Disabled customer", active=False))
        else:
            membership = db.get(WorkspaceMembershipRecord, "member-1")
            membership.state = "revoked"
            membership.revoked_at = datetime.now(UTC)
            membership.revoked_by_user_id = "customer-1"
    with pytest.raises(HTTPException) as error:
        _principal(raw)
    assert error.value.status_code in {401, 403}


def test_legacy_or_malformed_key_cannot_enter_named_customer_branch(customer, monkeypatch):
    _, raw, _ = customer
    monkeypatch.setattr(dependencies, "decode_inference_access_token", lambda _: (_ for _ in ()).throw(
        dependencies.JWTError("invalid token")))
    for candidate in (raw[:-1], "ytb_" + raw[4:]):
        with pytest.raises(HTTPException) as error:
            _principal(candidate)
        assert error.value.status_code == 401


def test_customer_catalog_is_only_simorgh_and_revocation_is_immediate(customer, monkeypatch):
    factory, raw, _ = customer
    monkeypatch.setattr(routes, "is_flag_enabled", lambda *a, **kw: True)
    monkeypatch.setattr(simorgh, "require_private_memory_workspace_http", lambda **kw:
                        resolve_private_memory_workspace(session_factory=factory, **kw))
    app = FastAPI()
    app.include_router(routes.router)
    client = TestClient(app)
    headers = {"Authorization": f"Bearer {raw}"}
    models = client.get("/v1/models", headers=headers)
    assert models.status_code == 200
    assert [item["id"] for item in models.json()["data"]] == ["simorgh"]
    denied = client.post("/v1/chat/completions", headers=headers, json={
        "model": "physical-engine", "messages": [{"role": "user", "content": "19*23"}],
    })
    assert denied.status_code == 404
    with factory.begin() as db:
        db.get(APIKey, "key-1").active = False
    assert client.get("/v1/models", headers=headers).status_code == 401
