"""The existing Youtab identity and session authority issues inference tokens."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import jwt
import pytest
from app.auth import dependencies, routes, sessions, tokens
from app.auth.schemas import RefreshRequest
from app.db.database import Base
from app.db.org_models import Organization
from app.db.user_models import AuthAuditLog, User, UserSession
from app.office.models import (
    OrganizationWorkspaceAuthorityRecord,
    WorkspaceMembershipRecord,
    WorkspaceRecord,
)
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.testclient import TestClient
from jwt import PyJWTError as JWTError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from starlette.requests import Request


@pytest.fixture()
def authority(monkeypatch):
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://api.youtab.io")
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(
        engine,
        tables=[
            Organization.__table__,
            User.__table__,
            UserSession.__table__,
            AuthAuditLog.__table__,
            OrganizationWorkspaceAuthorityRecord.__table__,
            WorkspaceRecord.__table__,
            WorkspaceMembershipRecord.__table__,
        ],
    )
    factory = sessionmaker(bind=engine)
    monkeypatch.setattr(dependencies, "SessionLocal", factory)
    monkeypatch.setattr(routes, "SessionLocal", factory)
    with factory() as db:
        db.add(Organization(id="tenant-a", name="Tenant A"))
        db.add(User(id="user-a", org_id="tenant-a", username="alice", hashed_password="test"))
        db.flush()
        db.add(
            WorkspaceRecord(
                id="workspace-a",
                tenant_id="tenant-a",
                kind="private",
                state="active",
                display_name="Private",
                private_owner_user_id="user-a",
                version=1,
                authority_epoch=1,
                created_by_user_id="user-a",
            )
        )
        db.flush()
        db.add(
            WorkspaceMembershipRecord(
                id="membership-a",
                tenant_id="tenant-a",
                workspace_id="workspace-a",
                user_id="user-a",
                generation=1,
                role="owner",
                state="active",
                authorization_version=1,
                granted_by_user_id="user-a",
                activated_at=datetime.now(UTC),
            )
        )
        db.commit()
        raw_refresh, row = sessions.issue(db, user_id="user-a", org_id="tenant-a")
        session_id = row.id
    yield factory, raw_refresh, session_id
    engine.dispose()


def _signed_token(session_id: str, **changed_claims) -> str:
    raw, _ = tokens.create_inference_access_token(
        user_id="user-a",
        tenant_id="tenant-a",
        organization_id=None,
        workspace_id="workspace-a",
        session_id=session_id,
    )
    if not changed_claims:
        return raw
    claims = tokens.decode_inference_access_token(raw)
    claims.update(changed_claims)
    return jwt.encode(
        claims,
        tokens.SECRET_KEY,
        algorithm=tokens.ALGORITHM,
        headers={"kid": tokens.INFERENCE_KEY_ID},
    )


def _verify(raw: str):
    return dependencies.get_inference_principal(
        HTTPAuthorizationCredentials(scheme="Bearer", credentials=raw)
    )


def test_valid_inference_token_has_exact_profile_and_current_authority(authority) -> None:
    _, _, session_id = authority
    raw = _signed_token(session_id)
    claims = tokens.decode_inference_access_token(raw)
    assert set(claims) >= {
        "iss",
        "aud",
        "sub",
        "principal_type",
        "tenant_id",
        "organization_id",
        "workspace_id",
        "client_id",
        "sid",
        "jti",
        "scope",
        "iat",
        "nbf",
        "exp",
    }
    assert claims["iss"] == "https://api.youtab.io"
    assert claims["aud"] == "https://api.youtab.io/v1/inference"
    assert claims["scope"] == "inference:invoke"
    assert claims["principal_type"] == "user"
    assert claims["organization_id"] is None
    assert _verify(raw) == {
        "user_id": "user-a",
        "tenant_id": "tenant-a",
        "organization_id": None,
        "workspace_id": "workspace-a",
        "session_id": session_id,
    }
    with pytest.raises((JWTError, ValueError)):
        tokens.decode_access_token(raw)


@pytest.mark.parametrize(
    "changes",
    [
        {"iss": "https://wrong-issuer.example"},
        {"aud": "https://api.youtab.io/v1/other"},
        {"aud": ["https://api.youtab.io/v1/inference", "https://api.youtab.io/v1/other"]},
        {"scope": "chat:write"},
        {"exp": 1},
        {"nbf": 4_000_000_000},
        {"tenant_id": "tenant-b"},
        {"workspace_id": "workspace-b"},
        {"principal_type": "service"},
        {"client_id": "unknown-client"},
        {"organization_id": "another-org"},
    ],
)
def test_wrong_claims_are_refused(authority, changes) -> None:
    _, _, session_id = authority
    with pytest.raises(HTTPException) as error:
        _verify(_signed_token(session_id, **changes))
    assert error.value.status_code in (401, 403)


def test_wrong_kid_and_signature_are_refused(authority) -> None:
    _, _, session_id = authority
    raw = _signed_token(session_id)
    claims = tokens.decode_inference_access_token(raw)
    for secret, kid in (
        (tokens.SECRET_KEY, "wrong-key"),
        ("wrong-secret", tokens.INFERENCE_KEY_ID),
    ):
        forged = jwt.encode(claims, secret, algorithm=tokens.ALGORITHM, headers={"kid": kid})
        with pytest.raises(HTTPException) as error:
            _verify(forged)
        assert error.value.status_code == 401


def test_wrong_algorithm_and_missing_required_claim_are_refused(authority) -> None:
    _, _, session_id = authority
    claims = tokens.decode_inference_access_token(_signed_token(session_id))
    wrong_algorithm = jwt.encode(
        claims, tokens.SECRET_KEY, algorithm="HS384", headers={"kid": tokens.INFERENCE_KEY_ID}
    )
    claims.pop("workspace_id")
    missing_claim = jwt.encode(
        claims,
        tokens.SECRET_KEY,
        algorithm=tokens.ALGORITHM,
        headers={"kid": tokens.INFERENCE_KEY_ID},
    )
    for raw in (wrong_algorithm, missing_claim):
        with pytest.raises(HTTPException) as error:
            _verify(raw)
        assert error.value.status_code == 401


def test_revoked_session_and_membership_are_refused(authority) -> None:
    factory, _, session_id = authority
    raw = _signed_token(session_id)
    with factory() as db:
        sessions.revoke(db, db.get(UserSession, session_id), reason="logout")
    with pytest.raises(HTTPException) as error:
        _verify(raw)
    assert error.value.status_code == 401

    with factory() as db:
        db.get(UserSession, session_id).revoked = False
        db.get(WorkspaceMembershipRecord, "membership-a").state = "revoked"
        db.get(WorkspaceMembershipRecord, "membership-a").revoked_at = datetime.now(UTC)
        db.get(WorkspaceMembershipRecord, "membership-a").revoked_by_user_id = "user-a"
        db.commit()
    with pytest.raises(HTTPException) as error:
        _verify(raw)
    assert error.value.status_code == 403


def test_account_jwt_and_api_key_cannot_authorize_inference(authority) -> None:
    account, _ = tokens.create_access_token(
        user_id="user-a", username="alice", role="viewer", tenant_id="tenant-a"
    )
    with pytest.raises(HTTPException) as error:
        _verify(account)
    assert error.value.status_code == 401

    app = FastAPI()

    @app.get("/probe")
    def probe(principal=Depends(dependencies.get_inference_principal)):
        return principal

    response = TestClient(app).get("/probe", headers={"x-api-key": "server-key"})
    assert response.status_code == 401


def test_refresh_rotates_existing_session_and_issues_workspace_token(authority) -> None:
    factory, raw_refresh, old_session_id = authority
    request = Request({"type": "http", "headers": [], "client": ("127.0.0.1", 12345)})
    result = asyncio.run(
        routes.refresh(
            RefreshRequest(refresh_token=raw_refresh, workspace_id="workspace-a"), request
        )
    )
    assert result.inference_access_token is not None
    assert result.inference_expires_in == tokens.ACCESS_TOKEN_TTL_MINUTES * 60
    new_session_id = _verify(result.inference_access_token)["session_id"]
    assert new_session_id != old_session_id
    assert tokens.decode_access_token(result.access_token)["sid"] == new_session_id
    with factory() as db:
        assert sessions.verify(db, raw_refresh) is None
        assert sessions.verify(db, result.refresh_token) is not None


def test_account_session_claim_is_checked_against_current_database_state(authority) -> None:
    factory, _, session_id = authority
    account, _ = tokens.create_access_token(
        user_id="user-a", username="alice", role="viewer",
        tenant_id="tenant-a", session_id=session_id,
    )
    user = dependencies.get_current_user(HTTPAuthorizationCredentials(
        scheme="Bearer", credentials=account
    ))
    assert user["session_id"] == session_id
    with factory() as db:
        assert dependencies.require_active_account_session(db, user=user) == session_id
        with factory() as other:
            sessions.revoke(other, other.get(UserSession, session_id), reason="test_logout")
        with pytest.raises(HTTPException) as error:
            dependencies.require_active_account_session(db, user=user)
        assert error.value.status_code == 401
        with pytest.raises(HTTPException):
            dependencies.require_active_account_session(db, user={**user, "session_id": None})


def test_invalid_workspace_does_not_rotate_refresh_token(authority) -> None:
    factory, raw_refresh, _ = authority
    request = Request({"type": "http", "headers": [], "client": ("127.0.0.1", 12345)})
    with pytest.raises(HTTPException) as error:
        asyncio.run(
            routes.refresh(
                RefreshRequest(refresh_token=raw_refresh, workspace_id="another-workspace"),
                request,
            )
        )
    assert error.value.status_code == 403
    with factory() as db:
        assert sessions.verify(db, raw_refresh) is not None


def test_platform_identifier_is_denied_without_rotating_refresh(authority) -> None:
    factory, raw_refresh, session_id = authority
    with factory() as db:
        db.get(User, "user-a").org_id = "_platform"
        db.get(UserSession, session_id).org_id = "_platform"
        db.get(WorkspaceRecord, "workspace-a").tenant_id = "_platform"
        db.get(WorkspaceMembershipRecord, "membership-a").tenant_id = "_platform"
        db.commit()

    request = Request({"type": "http", "headers": [], "client": ("127.0.0.1", 12345)})
    with pytest.raises(HTTPException) as error:
        asyncio.run(routes.refresh(RefreshRequest(
            refresh_token=raw_refresh, workspace_id="workspace-a"
        ), request))
    assert error.value.status_code == 403
    with factory() as db:
        assert sessions.verify(db, raw_refresh) is not None
