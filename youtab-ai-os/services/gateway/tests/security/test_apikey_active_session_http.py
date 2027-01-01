"""Website key management requires the owner's current account session."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256

import pytest
from app.apikeys.permissions import require_scope
from app.apikeys.routes import db, hash_key, router
from app.auth import dependencies
from app.auth.dependencies import get_current_user, get_inference_principal, get_simorgh_principal
from app.auth.register_service import personal_tenant_id
from app.db.apikey_models import APIKey
from app.db.org_models import Organization
from app.db.user_models import ROLE_TENANT_ADMIN, ROLE_VIEWER, User, UserSession
from app.inference.routes import router as inference_router
from app.office.models import OrganizationWorkspaceAuthorityRecord, WorkspaceMembershipRecord, WorkspaceRecord
from fastapi import FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool


def test_key_management_requires_live_matching_session(monkeypatch) -> None:
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://api.youtab.io")
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    monkeypatch.setattr(dependencies, "SessionLocal", lambda: Session(engine))
    for table in (
        Organization.__table__, User.__table__, UserSession.__table__,
        OrganizationWorkspaceAuthorityRecord.__table__, WorkspaceRecord.__table__,
        WorkspaceMembershipRecord.__table__, APIKey.__table__,
    ):
        table.create(engine)
    with Session(engine) as database:
        personal_org = personal_tenant_id("user-p")
        database.add_all([Organization(id="org-a", name="Org A"), Organization(id="org-b", name="Org B"),
                          Organization(id=personal_org, name="Personal")])
        database.add(User(id="user-a", org_id="org-a", username="owner", hashed_password=sha256(b"test-a").hexdigest(), role=ROLE_TENANT_ADMIN))
        database.add(User(id="user-b", org_id="org-b", username="foreign", hashed_password=sha256(b"test-b").hexdigest()))
        database.add(User(id="user-p", org_id=personal_org, username="personal", hashed_password=sha256(b"test-p").hexdigest(), role=ROLE_VIEWER))
        database.flush()
        for tenant, user, workspace in (("org-a", "user-a", "workspace-a"), ("org-b", "user-b", "workspace-b"),
                                        (personal_org, "user-p", "workspace-p")):
            database.add(WorkspaceRecord(
                id=workspace, tenant_id=tenant, kind="private", state="active",
                display_name="Private", private_owner_user_id=user,
                version=1, authority_epoch=1, created_by_user_id=user,
            ))
            database.add(WorkspaceMembershipRecord(
                id=f"membership-{user}", tenant_id=tenant, workspace_id=workspace,
                user_id=user, generation=1, role="owner", state="active",
                authorization_version=1, granted_by_user_id=user,
                activated_at=datetime.now(UTC),
            ))
        database.add(OrganizationWorkspaceAuthorityRecord(
            id="authority-a", tenant_id="org-a", organization_id="org-a",
            state="verified_active", verification_provenance_ref="verification:test",
            policy_version=1, entitlement_version=1, security_posture_satisfied=True,
            verification_valid_until=datetime.now(UTC) + timedelta(hours=1),
            authority_epoch=1, reconciliation_state="satisfied", verified_by_user_id="user-a",
        ))
        database.add(WorkspaceRecord(
            id="business-a", tenant_id="org-a", kind="organization", state="active",
            display_name="Business", organization_id="org-a", version=1,
            authority_epoch=1, created_by_user_id="user-a",
        ))
        database.add(WorkspaceMembershipRecord(
            id="business-member-a", tenant_id="org-a", workspace_id="business-a",
            user_id="user-a", generation=1, role="owner", state="active",
            authorization_version=1, granted_by_user_id="user-a",
            activated_at=datetime.now(UTC),
        ))
        database.add_all([
            UserSession(
                id="session-a",
                user_id="user-a",
                org_id="org-a",
                refresh_token_hash=sha256(b"session-a").hexdigest(),
                expires_at=datetime.now(UTC) + timedelta(hours=1),
            ),
            UserSession(id="session-p", user_id="user-p", org_id=personal_org,
                        refresh_token_hash=sha256(b"session-p").hexdigest(), expires_at=datetime.now(UTC) + timedelta(hours=1)),
        ])
        database.commit()

    principal = {"user_id": "user-a", "tenant_id": "org-a", "session_id": "session-a", "role": ROLE_TENANT_ADMIN}
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_current_user] = lambda: principal

    def test_db():
        with Session(engine) as database:
            yield database

    app.dependency_overrides[db] = test_db
    with TestClient(app) as client:
        assert client.get("/v1/apikeys").status_code == 200
        created = client.post("/v1/apikeys/create", json={"name": "pilot"})
        assert created.status_code == 200
        key_id, raw_key = created.json()["key_id"], created.json()["api_key"]
        with Session(engine) as database:
            key = database.get(APIKey, key_id)
            assert key.hashed_key == hash_key(raw_key)
            assert key.user_id == "user-a" and key.org_id == "org-a"
        assert raw_key not in client.get("/v1/apikeys").text

        customer_request = {
            "name": "Customer pilot",
            "workspace_id": "workspace-a",
            "expires_at": (datetime.now(UTC) + timedelta(days=7)).isoformat(),
        }
        principal["role"] = ROLE_VIEWER
        assert client.post("/v1/apikeys/simorgh/create", json=customer_request).status_code == 403
        with Session(engine) as database:
            assert database.query(APIKey).count() == 1

        principal["role"] = ROLE_TENANT_ADMIN
        refused = client.post("/v1/apikeys/simorgh/create", json=customer_request)
        assert refused.status_code == 403
        assert refused.json()["detail"] == "simorgh_organization_key_unavailable"
        with Session(engine) as database:
            assert database.query(APIKey).count() == 1

        organization_key = client.post("/v1/apikeys/simorgh/create", json={
            **customer_request, "workspace_id": "business-a",
        })
        assert organization_key.status_code == 200, organization_key.text
        organization_principal = get_simorgh_principal(HTTPAuthorizationCredentials(
            scheme="Bearer", credentials=organization_key.json()["api_key"],
        ))
        assert organization_principal["organization_id"] == "org-a"
        assert organization_principal["retail_billing_account_id"] == "org-a"

        principal.update(user_id="user-p", tenant_id=personal_tenant_id("user-p"),
                         session_id="session-p", role=ROLE_VIEWER)
        customer_request["workspace_id"] = "workspace-p"
        customer = client.post("/v1/apikeys/simorgh/create", json=customer_request)
        assert customer.status_code == 200, customer.text
        assert customer.json()["api_key"].startswith("YTB_")
        with pytest.raises(HTTPException) as denied:
            get_inference_principal(
                HTTPAuthorizationCredentials(scheme="Bearer", credentials=customer.json()["api_key"])
            )
        assert denied.value.status_code == 401
        inference_app = FastAPI()
        inference_app.include_router(inference_router)
        with TestClient(inference_app) as inference_client:
            bearer = {"Authorization": f"Bearer {customer.json()['api_key']}"}
            assert inference_client.get("/v1/models", headers=bearer).status_code == 503
            assert inference_client.post(
                "/v1/chat/completions",
                headers=bearer,
                json={"model": "simorgh", "messages": [{"role": "user", "content": "test"}]},
            ).status_code == 503
        with Session(engine) as database:
            customer_row = database.get(APIKey, customer.json()["key_id"])
            assert customer_row.key_kind == "simorgh_customer"
            assert customer_row.workspace_id == "workspace-p"
            assert customer_row.scopes == "simorgh:invoke"
            assert customer_row.rate_limit == "pending"
            assert customer_row.hashed_key == hash_key(customer.json()["api_key"])
            with pytest.raises(HTTPException) as legacy_denied:
                require_scope(customer_row, "chat:write")
            assert legacy_denied.value.status_code == 403
        listed = client.get("/v1/apikeys").json()["keys"]
        assert customer.json()["api_key"] not in str(listed)
        assert any(row["workspace_id"] == "workspace-p" for row in listed)
        assert client.post("/v1/apikeys/simorgh/create", json={**customer_request, "workspace_id": "workspace-b"}).status_code == 403
        assert client.post("/v1/apikeys/simorgh/create", json={**customer_request, "expires_at": "2020-01-01T00:00:00Z"}).status_code == 422
        rotated = client.post("/v1/apikeys/simorgh/create", json=customer_request)
        assert rotated.status_code == 200
        assert rotated.json()["api_key"] != customer.json()["api_key"]
        assert client.post(f"/v1/apikeys/{customer.json()['key_id']}/revoke").status_code == 200
        with Session(engine) as database:
            assert database.get(APIKey, customer.json()["key_id"]).active is False
            assert database.get(APIKey, rotated.json()["key_id"]).active is True
        with Session(engine) as database:
            database.get(WorkspaceRecord, "workspace-p").state = "suspended"
            database.commit()
        assert client.post("/v1/apikeys/simorgh/create", json=customer_request).status_code == 403
        with Session(engine) as database:
            database.get(WorkspaceRecord, "workspace-p").state = "active"
            database.commit()

        principal.update(user_id="user-p", tenant_id=personal_tenant_id("user-p"),
                         session_id="session-p", role=ROLE_VIEWER)
        personal = client.post("/v1/apikeys/simorgh/create", json={**customer_request,
                                                                       "workspace_id": "workspace-p"})
        assert personal.status_code == 200, personal.text
        personal_default = client.post("/v1/apikeys/simorgh/create", json={
            "name": "Private default", "expires_at": customer_request["expires_at"],
        })
        assert personal_default.status_code == 200, personal_default.text
        with Session(engine) as database:
            personal_key = database.get(APIKey, personal.json()["key_id"])
            assert personal_key.user_id == "user-p" and personal_key.org_id == personal_tenant_id("user-p")
            default_key = database.get(APIKey, personal_default.json()["key_id"])
            assert default_key.workspace_id == "workspace-p"
            assert default_key.user_id == "user-p"
        assert client.post("/v1/apikeys/simorgh/create", json={**customer_request,
                           "workspace_id": "workspace-a"}).status_code == 403
        principal.update(user_id="user-a", tenant_id="org-a", session_id="session-a",
                         role=ROLE_TENANT_ADMIN)

        principal["session_id"] = None
        assert client.get("/v1/apikeys").status_code == 401
        assert client.post("/v1/apikeys/simorgh/create", json=customer_request).status_code == 401
        principal["session_id"] = "session-a"
        principal["user_id"] = "user-b"
        assert client.get("/v1/apikeys").status_code == 401
        assert client.post("/v1/apikeys/create", json={"name": "denied"}).status_code == 401
        assert client.post("/v1/apikeys/simorgh/create", json=customer_request).status_code == 401
        assert client.post(f"/v1/apikeys/{key_id}/revoke").status_code == 401
        principal["user_id"] = "user-a"

        with Session(engine) as database:
            database.get(UserSession, "session-a").revoked = True
            database.commit()
        assert client.get("/v1/apikeys").status_code == 401
        assert client.post("/v1/apikeys/create", json={"name": "denied"}).status_code == 401
        assert client.post(f"/v1/apikeys/{key_id}/revoke").status_code == 401
        with Session(engine) as database:
            assert database.get(APIKey, key_id).active is True
            assert database.query(APIKey).count() == 6

        with Session(engine) as database:
            session = database.get(UserSession, "session-a")
            session.revoked = False
            session.expires_at = datetime.now(UTC) - timedelta(seconds=1)
            database.commit()
        assert client.get("/v1/apikeys").status_code == 401
