"""Default-deny, revocable business read at the existing Office boundary."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256
import io
import json
from types import SimpleNamespace

import pytest
from app.auth.dependencies import get_current_user
from app.auth.mfa_models import MfaStepUpGrant
from app.auth.mfa_service import grant_step_up
from app.auth.step_up_models import SCOPE_BUSINESS_READ_POLICY
from app.db.cognitive_models import CognitiveLayerFlag
from app.db.database import Base
from app.db.entitlement_models import PackageEntitlementVersion
from app.db.org_models import Organization
from app.db.subscription_models import Subscription
from app.db.user_models import User
from app.db.file_models import FileRecord
from app.files.routes import (
    assign_analysis_workspace, FileWorkspaceAssignment, read_delimited_upload_version,
    read_upload_analysis, upload_file,
)
from starlette.datastructures import UploadFile
from app.entitlements.free_v2 import FREE_V2_DOCUMENT
from app.entitlements.publication import publish_entitlement_version
from app.entitlements.resolver import resolve_effective_package as real_package_resolver
from app.office.authorization import (
    WorkspacePolicySnapshot,
    resolve_business_policy_scope,
    resolve_business_read_scope,
    resolve_workspace_scope,
)
from app.office.enums import WorkspaceCapability
from app.office.errors import WorkspaceAccessDeniedError
from app.office.membership_service import WorkspaceStepUpProof, set_business_read_policy
from app.office.models import (
    OrganizationWorkspaceAuthorityRecord,
    WorkspaceAuthorityEventRecord,
    WorkspaceMembershipRecord,
    WorkspaceOutboxRecord,
    WorkspaceRecord,
)
from app.office.routes import (
    BusinessReadPolicyChange,
    change_business_read_policy,
)
from app.office.routes import (
    router as office_router,
)
from app.usage.contracts import Workload
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool


@pytest.fixture()
def scenario(monkeypatch):
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine, tables=[
        Organization.__table__, User.__table__, PackageEntitlementVersion.__table__,
        Subscription.__table__,
        OrganizationWorkspaceAuthorityRecord.__table__, WorkspaceRecord.__table__,
        WorkspaceMembershipRecord.__table__, WorkspaceAuthorityEventRecord.__table__,
        WorkspaceOutboxRecord.__table__, CognitiveLayerFlag.__table__,
        MfaStepUpGrant.__table__,
    ])
    with Session(engine) as db:
        db.add(Organization(id="tenant-a", name="Tenant A", active=True))
        db.add(User(id="owner", org_id="tenant-a", username="owner", hashed_password="x", active=True))
        db.add(User(id="auditor", org_id="tenant-a", username="auditor", hashed_password="x", active=True))
        db.flush()
        authority = OrganizationWorkspaceAuthorityRecord(
            id="org-authority", tenant_id="tenant-a", organization_id="tenant-a",
            state="verified_active", verification_provenance_ref="verification:test",
            policy_version=1, entitlement_version=1, security_posture_satisfied=True,
            verification_valid_until=datetime.now(UTC) + timedelta(hours=1),
            authority_epoch=1, reconciliation_state="satisfied", verified_by_user_id="owner",
        )
        db.add(authority)
        db.flush()
        workspace = WorkspaceRecord(
            id="business", tenant_id="tenant-a", kind="organization", state="active",
            display_name="Business", organization_id="tenant-a", version=1,
            authority_epoch=1, created_by_user_id="owner",
            business_read_enabled=True, business_read_policy_version=1,
        )
        db.add(workspace)
        db.flush()
        for user_id, role in (("owner", "owner"), ("auditor", "auditor")):
            db.add(WorkspaceMembershipRecord(
                id=f"member-{user_id}", tenant_id="tenant-a", workspace_id="business",
                user_id=user_id, generation=1, role=role, state="active",
                authorization_version=1, granted_by_user_id="owner",
                activated_at=datetime.now(UTC),
            ))
        flag = CognitiveLayerFlag(
            tenant_id="tenant-a", flag_name="simorgh_business_read_enabled", enabled=True,
        )
        db.add(flag)
        db.flush()
        grant = SimpleNamespace(
            version=1,
            entitlements=SimpleNamespace(allowance_for=lambda workload: SimpleNamespace(
                permits_feature=lambda feature: feature == "office_access"
            )),
        )
        monkeypatch.setattr("app.office.authorization.resolve_effective_package", lambda *a, **k: grant)
        yield db, workspace, authority, flag, grant


def test_published_entitlement_is_resolved_without_a_stub(scenario, monkeypatch):
    db, _, authority, _, _ = scenario
    monkeypatch.setattr("app.office.authorization.resolve_effective_package", real_package_resolver)
    chat = FREE_V2_DOCUMENT.allowance_for(Workload.CHAT)
    assert chat is not None
    at = datetime.now(UTC)
    allowed = FREE_V2_DOCUMENT.model_copy(update={
        "schema_version": "1.2", "workloads": {
            "chat": chat.model_copy(update={"features": ("office_access",)}),
        },
    })
    publish_entitlement_version(
        db, document=allowed, product_id="youtab", version=1,
        effective_from=at, provenance_ref="owned-test-grant", now=at,
    )
    db.commit()
    assert WorkspaceCapability.READ_CONTENT in resolve_business_read_scope(
        db, principal_user_id="owner", workspace_locator="business",
    ).capabilities

    revoked = allowed.model_copy(update={"workloads": {"chat": chat}})
    later = datetime.now(UTC)
    publish_entitlement_version(
        db, document=revoked, product_id="youtab", version=2,
        effective_from=later, provenance_ref="owned-test-revocation", now=later,
    )
    authority.entitlement_version = 2
    db.commit()
    with pytest.raises(WorkspaceAccessDeniedError):
        resolve_business_read_scope(db, principal_user_id="owner", workspace_locator="business")


def test_employee_invitation_binds_verified_member_to_enabled_workspace(scenario, monkeypatch):
    from app.auth.dependencies import get_current_user
    from app.office.models import WorkspaceInvitationRecord

    db, workspace, *_ = scenario
    WorkspaceInvitationRecord.__table__.create(db.bind, checkfirst=True)
    db.add(User(id="new", org_id="tenant-a", username="new", email="new@example.org", hashed_password="x", active=True))
    db.commit()
    app = FastAPI()
    app.include_router(office_router)
    principal = {"user_id": "owner", "tenant_id": "tenant-a", "session_id": "session-1"}
    app.dependency_overrides[get_current_user] = lambda: principal
    monkeypatch.setattr("app.office.routes.SessionLocal", lambda: Session(db.bind))
    monkeypatch.setattr("app.office.routes.require_active_account_session", lambda *a, **k: "session-1")
    client = TestClient(app)
    path = "/v1/office/workspaces/business/business-read/"
    target = dict(target_user_id="new", target_email="new@example.org", expected_policy_version=1)
    assert client.post(path+"invite", json=target).status_code == 403
    grant_step_up(db, user_id="owner", org_id="tenant-a", scope=SCOPE_BUSINESS_READ_POLICY, method="webauthn")
    db.commit()
    issued = client.post(path+"invite", json=target)
    assert issued.status_code == 200 and issued.headers["cache-control"] == "no-store"
    body = {"secret": issued.json()["secret"]}
    assert client.post(path+"accept", json=body).status_code == 403
    principal["user_id"] = "new"
    workspace.business_read_enabled = False
    db.commit()
    assert client.post(path+"accept", json=body).status_code == 403
    workspace.business_read_enabled = True
    db.commit()
    assert client.post(path+"accept", json=body).json() == {"workspace_id":"business", "role":"member"}
    assert client.post(path+"accept", json=body).status_code == 403
    assert client.post(path+"invite", json=target).status_code == 403
    assert resolve_business_read_scope(db, principal_user_id="new", workspace_locator="business").user_id == "new"


def test_owner_policy_api_requires_real_webauthn_grant(scenario, monkeypatch):
    db, workspace, _, _, _ = scenario
    monkeypatch.setattr("app.office.routes.SessionLocal", lambda: db)
    monkeypatch.setattr("app.office.routes.require_active_account_session", lambda *a, **k: "session-1")
    workspace.business_read_enabled = False
    workspace.business_read_policy_version = None
    db.commit()
    user = {"user_id": "owner", "tenant_id": "tenant-a", "session_id": "session-1"}
    body = BusinessReadPolicyChange(enabled=True, expected_policy_version=1)
    grant_step_up(db, user_id="owner", org_id="tenant-a", scope=SCOPE_BUSINESS_READ_POLICY,
                  method="totp")
    with pytest.raises(HTTPException) as rejected:
        change_business_read_policy(body, workspace_id="business", user=user)
    assert rejected.value.status_code == 403
    assert not db.get(WorkspaceRecord, "business").business_read_enabled

    grant_step_up(db, user_id="owner", org_id="tenant-a", scope=SCOPE_BUSINESS_READ_POLICY,
                  method="webauthn")
    assert change_business_read_policy(body, workspace_id="business", user=user) == {
        "enabled": True, "policy_version": 1,
    }
    assert WorkspaceCapability.READ_CONTENT in resolve_business_read_scope(
        db, principal_user_id="owner", workspace_locator="business",
    ).capabilities
    assert WorkspaceCapability.MANAGE_POLICY in resolve_business_policy_scope(
        db, principal_user_id="owner", workspace_locator="business",
    ).capabilities
    with pytest.raises(WorkspaceAccessDeniedError):
        resolve_business_policy_scope(db, principal_user_id="auditor", workspace_locator="business")


def test_policy_http_route_requires_method_proof_and_denies_auditor(scenario, monkeypatch):
    db, workspace, _, _, _ = scenario
    workspace.business_read_enabled = False
    workspace.business_read_policy_version = None
    db.commit()
    monkeypatch.setattr("app.office.routes.SessionLocal", lambda: db)
    monkeypatch.setattr("app.office.routes.require_active_account_session", lambda *a, **k: "session-1")
    app = FastAPI()
    app.include_router(office_router)
    actor = {"user_id": "owner", "tenant_id": "tenant-a", "session_id": "session-1"}
    app.dependency_overrides[get_current_user] = lambda: actor
    with TestClient(app) as client:
        path = "/v1/office/workspaces/business/business-read"
        grant_step_up(db, user_id="owner", org_id="tenant-a", scope=SCOPE_BUSINESS_READ_POLICY)
        assert client.patch(path, json={"enabled": True, "expected_policy_version": 1}).status_code == 403
        grant_step_up(db, user_id="owner", org_id="tenant-a", scope=SCOPE_BUSINESS_READ_POLICY,
                      method="webauthn")
        response = client.patch(path, json={"enabled": True, "expected_policy_version": 1})
        assert response.status_code == 200
        assert response.json() == {"enabled": True, "policy_version": 1}
        actor["user_id"] = "auditor"
        assert client.patch(path, json={"enabled": False, "expected_policy_version": 1}).status_code == 403


def test_only_current_explicit_grants_produce_read_scope(scenario):
    db, workspace, authority, flag, _ = scenario
    scope = resolve_business_read_scope(db, principal_user_id="owner", workspace_locator="business")
    assert scope.capabilities == frozenset({WorkspaceCapability.READ_CONTENT})
    for change, restore in (
        (lambda: setattr(flag, "enabled", False), lambda: setattr(flag, "enabled", True)),
        (lambda: setattr(workspace, "business_read_enabled", False), lambda: setattr(workspace, "business_read_enabled", True)),
        (lambda: setattr(workspace, "business_read_policy_version", 2), lambda: setattr(workspace, "business_read_policy_version", 1)),
        (lambda: setattr(authority, "entitlement_version", 2), lambda: setattr(authority, "entitlement_version", 1)),
        (lambda: setattr(authority, "state", "revoked"), lambda: setattr(authority, "state", "verified_active")),
    ):
        change()
        db.flush()
        with pytest.raises(WorkspaceAccessDeniedError, match="workspace_not_found"):
            resolve_business_read_scope(db, principal_user_id="owner", workspace_locator="business")
        restore()
        db.flush()


@pytest.mark.asyncio
async def test_explicit_upload_assignment_and_revocation(scenario, tmp_path):
    db, workspace, _, _, _ = scenario
    FileRecord.__table__.create(db.bind, checkfirst=True)
    raw = b"unit,hours\nNorth,12\n"
    path = tmp_path / "hours.csv"
    path.write_bytes(raw)
    record = FileRecord(
        id="upload-one", org_id="tenant-a", user_id="owner", workspace_mode="ask",
        filename="hours.csv", storage_path=str(path), size_bytes=len(raw),
    )
    db.add(record)
    db.commit()
    user = {"tenant_id": "tenant-a", "user_id": "owner"}
    digest = sha256(raw).hexdigest()
    options = dict(file_id=record.id, user=user, expected_sha256=digest, workspace_id="business")
    with pytest.raises(HTTPException) as refused:
        read_delimited_upload_version(db, **options)
    assert refused.value.status_code == 409
    body = FileWorkspaceAssignment(workspace_id="business", sha256=digest)
    for foreign in ({"tenant_id": "tenant-a", "user_id": "auditor"},
                    {"tenant_id": "foreign", "user_id": "owner"}):
        with pytest.raises(HTTPException) as refused:
            await assign_analysis_workspace(record.id, body, user=foreign, database=db)
        assert refused.value.status_code == 404
    await assign_analysis_workspace(record.id, body, user=user, database=db)
    db.expire_all()
    assert read_delimited_upload_version(db, **options) == raw
    workspace = db.get(WorkspaceRecord, "business")
    workspace.business_read_enabled = False
    db.flush()
    with pytest.raises(HTTPException) as refused:
        read_delimited_upload_version(db, **options)
    assert refused.value.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize("aggregate,expected", [
    ("sum", [{"group": "North", "total": "111"}, {"group": "East", "total": "90"}]),
    ("avg", [{"group": "East", "average": "90"}, {"group": "South", "average": "90"}]),
    ("min", [{"group": "East", "minimum": "90"}, {"group": "South", "minimum": "90"}]),
    ("max", [{"group": "North", "maximum": "401/4"}, {"group": "East", "maximum": "90"}]),
    ("count", [{"group": "North", "count": "2"}, {"group": "East", "count": "1"}]),
])
async def test_uploaded_analysis_dual_receipts(scenario, tmp_path, monkeypatch, aggregate, expected):
    from app.files import routes
    from app.cognitive.agents.tool_registry import ReadSourceBinding
    from app.cognitive.protocols.tenant_scope import TenantScope
    from app.youtab_chat.schemas import StructuredBusinessRead
    from app.youtab_chat.business_read_postcondition import compare_business_read_postcondition

    db, _, _, _, _ = scenario
    FileRecord.__table__.create(db.bind, checkfirst=True)
    monkeypatch.setattr(routes, "UPLOAD_ROOT", str(tmp_path))
    raw = b"unit;hours;status\nNorth;100,25;open\nNorth;10,75;open\nEast;90;open\nSouth;90;open\nSouth;999;closed\n"
    user = {"tenant_id": "tenant-a", "user_id": "owner"}
    upload = await upload_file(
        workspace_mode="ask", uploaded_file=UploadFile(filename="hours.csv", file=io.BytesIO(raw)),
        user=user, database=db,
    )
    fid = upload["file_id"]
    body = FileWorkspaceAssignment(
        workspace_id="business", sha256=sha256(raw).hexdigest(),
        query={"column": "hours", "group_by": "unit", "top_n": 2, "delimiter": ";",
               "decimal_comma": True, "where": ("status", "open"), "aggregate": aggregate},
    )
    bound = await assign_analysis_workspace(fid, body, user=user, database=db)
    version = bound["analysis_version"]
    primary = await read_upload_analysis(fid, "business", version, "primary", user=user, database=db)
    oracle = await read_upload_analysis(fid, "business", version, "readback", user=user, database=db)
    assert primary["observation"]["rows"] == expected
    request = StructuredBusinessRead(
        workspace_id="business", tool_name="uploads.read", source_id="upload-" + fid,
        source_version=version, operation_id="dataset.top-groups", entity_id=fid, language="nl",
    )
    scope = TenantScope(
        tenant_id="tenant-a", user_id="owner", session_id="test-session",
        workspace=resolve_business_read_scope(db, principal_user_id="owner", workspace_locator="business"),
    )
    source = ReadSourceBinding(
        source_id=request.source_id, version=version, tenant_id="tenant-a", workspace_id="business",
        origin="https://primary.example", credential_env="PRIMARY_TOKEN", enabled=True,
        operations={"dataset.top-groups": {"path_template": f"/v1/files/{{entity_id}}/analysis/business/{version}/primary"}},
    )
    readback = source.model_copy(update={
        "source_id": "oracle-" + fid, "origin": "https://oracle.example", "credential_env": "ORACLE_TOKEN",
        "operations": {"dataset.top-groups": source.operations["dataset.top-groups"].model_copy(update={
            "path_template": f"/v1/files/{{entity_id}}/analysis/business/{version}/readback",
        })},
    })
    assert compare_business_read_postcondition(
        scope, request, source, primary, readback, oracle["observation"],
    ) == (True, "independent_readback_matches")
    for mode in ("primary", "readback"):
        with pytest.raises(HTTPException) as exc:
            await read_upload_analysis(fid, "business", version, mode,
                                       user={"tenant_id": "other", "user_id": "owner"}, database=db)
        assert exc.value.status_code == 404
    # Query changes invalidate both the old primary and readback URLs.
    changed = body.model_copy(update={"query": body.query.model_copy(update={
        "aggregate": "max" if aggregate != "max" else "min",
    })})
    await assign_analysis_workspace(fid, changed, user=user, database=db)
    with pytest.raises(HTTPException) as exc:
        await read_upload_analysis(fid, "business", version, "primary", user=user, database=db)
    assert exc.value.status_code == 409


@pytest.mark.asyncio
async def test_two_owned_financial_sources_require_peer_scope_version(scenario, tmp_path, monkeypatch):
    from app.files import routes
    from tests.files.test_content_extraction import reconciliation_query
    from fastapi import UploadFile, HTTPException
    db, _, _, _, _ = scenario
    FileRecord.__table__.create(db.bind, checkfirst=True)
    monkeypatch.setattr(routes, "UPLOAD_ROOT", str(tmp_path))
    raw = b"id,day,amount,currency,ref,account\na,2025-01-01,100,USD,R,cash\n"
    peer_raw = raw.replace(b"\na,", b"\nb,")
    user = {"tenant_id": "tenant-a", "user_id": "owner"}
    ids = []
    for name, content in (("bank.csv", raw), ("other.csv", peer_raw)):
        uploaded = await routes.upload_file(workspace_mode="ask",
            uploaded_file=UploadFile(filename=name, file=io.BytesIO(content)), user=user, database=db)
        ids.append(uploaded["file_id"])
    query = reconciliation_query(peer_file_id=ids[1], peer_sha256=sha256(peer_raw).hexdigest())
    assignment = FileWorkspaceAssignment(workspace_id="business", sha256=sha256(raw).hexdigest(), query=query)
    with pytest.raises(HTTPException) as exc:
        await assign_analysis_workspace(ids[0], assignment, user=user, database=db)
    assert exc.value.status_code == 409
    await assign_analysis_workspace(ids[1], FileWorkspaceAssignment(
        workspace_id="business", sha256=sha256(peer_raw).hexdigest()), user=user, database=db)
    bound = await assign_analysis_workspace(ids[0], assignment, user=user, database=db)
    version = bound["analysis_version"]
    primary = await read_upload_analysis(ids[0], "business", version, "primary", user=user, database=db)
    oracle = await read_upload_analysis(ids[0], "business", version, "readback", user=user, database=db)
    assert primary["observation"] == oracle["observation"]["observation"]
    assert primary["observation"]["rows"][0]["status"] == "reconciled"
    assert oracle["observation"]["subject"]["operation_id"] == "finance.reconcile"
    db.add(User(id="financial-other", org_id="tenant-a", username="financial-other", hashed_password="x", active=True))
    peer_record = db.get(FileRecord, ids[1])
    peer_record.user_id = "financial-other"
    db.commit()
    with pytest.raises(HTTPException) as exc:
        await read_upload_analysis(ids[0], "business", version, "primary", user=user, database=db)
    assert exc.value.status_code == 404
    peer_record.user_id = "owner"
    db.commit()
    with pytest.raises(HTTPException) as exc:
        await read_upload_analysis(ids[0], "business", version, "write", user=user, database=db)
    assert exc.value.status_code == 409
    for mode in ("primary", "readback"):
        with pytest.raises(HTTPException) as exc:
            await read_upload_analysis(ids[0], "business", version, mode,
                user={"tenant_id": "other", "user_id": "owner"}, database=db)
        assert exc.value.status_code == 404
    peer = db.get(FileRecord, ids[1])
    peer.analysis_workspace_id = "other"
    db.commit()
    with pytest.raises(HTTPException) as exc:
        await read_upload_analysis(ids[0], "business", version, "primary", user=user, database=db)
    assert exc.value.status_code == 409
    peer.analysis_workspace_id = "business"
    db.commit()
    with open(peer.storage_path, "wb") as handle:
        handle.write(peer_raw.replace(b",100,", b",900,"))
    for mode in ("primary", "readback"):
        with pytest.raises(HTTPException) as exc:
            await read_upload_analysis(ids[0], "business", version, mode, user=user, database=db)
        assert exc.value.status_code == 409


def test_nonmember_auditor_and_foreign_workspace_are_refused(scenario):
    db, *_ = scenario
    db.add(Organization(id="tenant-b", name="Tenant B", active=True))
    db.add(User(id="foreign", org_id="tenant-b", username="foreign", hashed_password="x", active=True))
    db.flush()
    for user_id, workspace_id in (
        ("auditor", "business"), ("missing", "business"),
        ("owner", "other-workspace"), ("foreign", "business"),
    ):
        with pytest.raises(WorkspaceAccessDeniedError, match="workspace_not_found"):
            resolve_business_read_scope(
                db, principal_user_id=user_id, workspace_locator=workspace_id
            )


def test_revoked_membership_and_missing_tenant_flag_fail_closed(scenario):
    db, _, _, flag, _ = scenario
    member = db.get(WorkspaceMembershipRecord, "member-owner")
    member.state = "revoked"
    member.revoked_at = datetime.now(UTC)
    member.revoked_by_user_id = "owner"
    member.revoked_reason = "test revocation"
    db.flush()
    with pytest.raises(WorkspaceAccessDeniedError):
        resolve_business_read_scope(db, principal_user_id="owner", workspace_locator="business")
    member.state = "active"
    member.revoked_at = None
    member.revoked_by_user_id = None
    member.revoked_reason = None
    db.delete(flag)
    db.flush()
    with pytest.raises(WorkspaceAccessDeniedError):
        resolve_business_read_scope(db, principal_user_id="owner", workspace_locator="business")


def test_other_transaction_revocation_is_not_hidden_by_session_identity_map(scenario):
    db, *_ = scenario
    assert resolve_business_read_scope(
        db, principal_user_id="owner", workspace_locator="business"
    ).workspace_id == "business"
    db.commit()
    with Session(db.bind) as other:
        member = other.get(WorkspaceMembershipRecord, "member-owner")
        member.state = "revoked"
        member.revoked_at = datetime.now(UTC)
        member.revoked_by_user_id = "owner"
        other.commit()
    with pytest.raises(WorkspaceAccessDeniedError):
        resolve_business_read_scope(db, principal_user_id="owner", workspace_locator="business")


def test_inactive_organization_and_missing_entitlement_are_refused(scenario, monkeypatch):
    db, *_ = scenario
    organization = db.get(Organization, "tenant-a")
    organization.active = False
    db.flush()
    with pytest.raises(WorkspaceAccessDeniedError):
        resolve_business_read_scope(db, principal_user_id="owner", workspace_locator="business")
    organization.active = True
    db.flush()
    monkeypatch.setattr(
        "app.office.authorization.resolve_effective_package",
        lambda *a, **k: SimpleNamespace(version=1, entitlements=SimpleNamespace(
            allowance_for=lambda workload: None
        )),
    )
    with pytest.raises(WorkspaceAccessDeniedError):
        resolve_business_read_scope(db, principal_user_id="owner", workspace_locator="business")


def test_owner_policy_revocation_increments_epoch_and_records_evidence(scenario):
    db, workspace, *_ = scenario
    manage = frozenset({WorkspaceCapability.MANAGE_POLICY})
    scope = resolve_workspace_scope(
        db, principal_user_id="owner", workspace_locator="business",
        policy=WorkspacePolicySnapshot(manage, manage, manage),
        required_capability=WorkspaceCapability.MANAGE_POLICY,
    )
    proof = WorkspaceStepUpProof(
        user_id="owner", tenant_id="tenant-a", workspace_id="business",
        membership_id=scope.membership_id,
        authorization_version=scope.authorization_version,
        valid_until=datetime.now(UTC) + timedelta(minutes=5), phishing_resistant=True,
    )
    set_business_read_policy(
        db, actor_scope=scope, enabled=False, expected_policy_version=1,
        step_up=proof, correlation_ref="correlation:revoke-business-read",
    )
    assert not workspace.business_read_enabled
    assert workspace.business_read_policy_version is None
    assert workspace.authority_epoch == 2
    assert db.query(WorkspaceAuthorityEventRecord).filter_by(
        event_kind="policy.changed", workspace_id="business"
    ).count() == 1
    with pytest.raises(WorkspaceAccessDeniedError):
        resolve_business_read_scope(db, principal_user_id="owner", workspace_locator="business")
    with pytest.raises(WorkspaceAccessDeniedError):
        set_business_read_policy(
            db, actor_scope=scope, enabled=True, expected_policy_version=1,
            step_up=proof, correlation_ref="correlation:stale-reenable",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,expected",[("trial_balance","500"),("account_balance","7500"),("net_income","7000"),("account_movement","7500"),("income_total","10000"),("expense_total","3000"),("price_index","5"),("price_income","147/2"),("dated_fx","165/2"),("budget","500"),("budget_revenue","4000"),("asset_policy","30"),("budget_ytd","1500"),("budget_ytd_revenue","4000"),("receivables","7500"),("cost_allocation","100/3"),("payables","10000"),("receivables_days",21),("payables_days",21),("settlement_ar","-2000"),("settlement_ap","-2000"),("receivables_issue","12500"),("payables_issue","15000"),("party_ar","19500"),("party_ap","19500"),("party_one_ar","0"),("party_one_ap","0"),("party_top_ar","19500"),("party_top_ap","19500"),("control_ar","500"),("control_ap","500"),("unallocated_ar","9000"),("unallocated_ap","9000"),("project_budget","3000"),("project_overrun","-1000"),("invoice_tax","1500"),("invoice_tax_one","2000"),("asset_snapshot","15000")])
async def test_financial_owned_upload_dual_receipts_and_version_authority(scenario,tmp_path,monkeypatch,mode,expected):
 from app.files import routes
 from app.cognitive.agents.tool_registry import ReadSourceBinding
 from app.cognitive.protocols.tenant_scope import TenantScope
 from app.youtab_chat.schemas import StructuredBusinessRead
 from app.youtab_chat.business_read_postcondition import compare_business_read_postcondition
 db,_,_,_,_=scenario
 FileRecord.__table__.create(db.bind,checkfirst=True)
 monkeypatch.setattr(routes,"UPLOAD_ROOT",str(tmp_path))
 raw=b"id,day,account,category,debit,credit,currency\nl1,2025-01-01,Cash,asset,100,0,EUR\nl2,2025-01-01,Sales,income,0,100,EUR\nl3,2025-01-02,Costs,expense,30,0,EUR\nl4,2025-01-02,Cash,asset,0,25,EUR\n"
 ledger_raw=raw
 if mode in {"dated_fx","budget","budget_revenue","budget_ytd","budget_ytd_revenue"}:
  from tests.files.test_content_extraction import dated_reference_case
  raw,_=dated_reference_case(mode)
 if mode in {"budget_revenue","budget_ytd_revenue"}:
  from tests.files.test_content_extraction import invoice_subtotal_case
  ledger_raw,invoice_spec=invoice_subtotal_case()
 if mode=="asset_policy":
  from tests.files.test_content_extraction import asset_policy_case
  raw,ledger_raw,asset_spec=asset_policy_case()
 if mode=="budget_ytd":
  from tests.files.test_content_extraction import fiscal_budget_case
  raw,fiscal_spec=fiscal_budget_case()
  ledger_raw+=b"F2,2025-02-15,Costs,expense,20,0,EUR\nF3,2025-03-20,Costs,expense,40,0,EUR\nPARTIAL,2025-04-01,Costs,expense,999,0,EUR\n"
 if mode=="budget_ytd_revenue":
  from tests.files.test_content_extraction import fiscal_revenue_case
  raw,fiscal_spec,ledger_raw,invoice_spec=fiscal_revenue_case()
 if mode in {"receivables","receivables_days","receivables_issue"}:
  from tests.files.test_content_extraction import receivables_case
  raw,ledger_raw,receivables_spec=receivables_case()
  if mode=="receivables_days":receivables_spec.update(view="document_days",document_id="INV-1",maximum_days=None)
  if mode=="receivables_issue":receivables_spec["age_basis"]="issue_date"
 if mode=="cost_allocation":
  from tests.files.test_content_extraction import cost_allocation_case
  raw,allocation_spec,ledger_raw,pool_spec=cost_allocation_case()
 if mode in {"payables","payables_days","payables_issue"}:
  from tests.files.test_content_extraction import payables_case
  raw,payables_spec=payables_case()
  if mode=="payables_days":payables_spec.update(view="document_days",document_id="BILL-1",maximum_days=None)
  if mode=="payables_issue":payables_spec["age_basis"]="issue_date"
 if mode in {"settlement_ar","settlement_ap","party_ar","party_ap","party_one_ar","party_one_ap","party_top_ar","party_top_ap","control_ar","control_ap"}:
  from tests.files.test_content_extraction import settlement_case
  if mode.startswith("control_"):
   from tests.files.test_content_extraction import control_settlement_case
   raw,ledger_raw,settlement_spec,control_raw,control_spec=control_settlement_case("receivables" if mode=="control_ar" else "payables")
  elif mode.startswith("party_"):
   from tests.files.test_content_extraction import party_settlement_case
   raw,ledger_raw,settlement_spec=party_settlement_case("receivables" if mode.endswith("_ar") else "payables","party" if mode.startswith("party_one") else "parties",mode.startswith("party_top"))
  else:raw,ledger_raw,settlement_spec=settlement_case("receivables" if mode=="settlement_ar" else "payables")
 if mode in {"unallocated_ar","unallocated_ap"}:
  from tests.files.test_content_extraction import unallocated_payment_case
  raw,ledger_raw,allocation_spec=unallocated_payment_case("receivables" if mode=="unallocated_ar" else "payables")
 if mode=="asset_snapshot":
  from tests.files.test_content_extraction import asset_snapshot_case,asset_snapshot_gold
  raw,asset_snapshot_spec=asset_snapshot_case()
 if mode in {"invoice_tax","invoice_tax_one"}:
  from tests.files.test_content_extraction import invoice_tax_case,invoice_tax_gold
  raw,tax_spec=invoice_tax_case(mode=="invoice_tax_one")
 if mode in {"project_budget","project_overrun"}:
  from tests.files.test_content_extraction import project_budget_case,project_budget_gold
  raw,project_spec=project_budget_case(mode=="project_overrun")
 if mode in {"price_index","price_income"}:raw=b"series,month,value,basis\nNL-CPI,2025-01-01,120,2020=100\nNL-CPI,2025-04-01,126,2020=100\n"
 user={"tenant_id":"tenant-a","user_id":"owner"}
 upload=await upload_file(workspace_mode="ask",uploaded_file=UploadFile(filename="ledger.csv",file=io.BytesIO(raw)),user=user,database=db)
 fid=upload["file_id"]
 query={"operation":"finance.ledger","mode":mode,"mapping":{"record_id":"id","date":"day","account":"account","category":"category","debit":"debit","credit":"credit","currency":"currency"},"currency":"EUR","as_of":"2025-01-31","coverage_complete":True}
 if mode=="account_balance":query["account_value"]="Cash"
 if mode=="net_income":query.update(period_start="2025-01-01",income_category="income",expense_category="expense")
 if mode=="account_movement":query.update(period_start="2025-01-01",account_value="Cash")
 if mode=="income_total":query.update(period_start="2025-01-01",income_category="income")
 if mode=="expense_total":query.update(period_start="2025-01-01",expense_category="expense")
 if mode in {"price_index","price_income"}:query={"operation":"finance.price-index","series_column":"series","month_column":"month","value_column":"value","basis_column":"basis","series":"NL-CPI","index_basis":"2020=100","from_month":"2025-01-01","to_month":"2025-04-01"}
 if mode in {"dated_fx","budget","budget_revenue","budget_ytd","budget_ytd_revenue"}:_,query=dated_reference_case(mode)
 if mode in {"budget_ytd","budget_ytd_revenue"}:query=fiscal_spec
 if mode=="cost_allocation":query=allocation_spec
 if mode in {"project_budget","project_overrun"}:query=project_spec
 if mode in {"invoice_tax","invoice_tax_one"}:query=tax_spec
 if mode=="asset_snapshot":query=asset_snapshot_spec
 if mode in {"payables","payables_days","payables_issue"}:query=payables_spec
 if mode in {"asset_policy","receivables","receivables_days","receivables_issue","settlement_ar","settlement_ap","party_ar","party_ap","party_one_ar","party_one_ap","party_top_ar","party_top_ap","control_ar","control_ap","unallocated_ar","unallocated_ap"}:
  peer=await upload_file(workspace_mode="ask",uploaded_file=UploadFile(filename="policies.csv",file=io.BytesIO(ledger_raw)),user=user,database=db)
  peer_id=peer["file_id"]
  peer_body=FileWorkspaceAssignment(workspace_id="business",sha256=sha256(ledger_raw).hexdigest())
  peer_bound=await assign_analysis_workspace(peer_id,peer_body,user=user,database=db)
  prefix="settlement" if mode in {"settlement_ar","settlement_ap","party_ar","party_ap","party_one_ar","party_one_ap","party_top_ar","party_top_ap","control_ar","control_ap"} else "allocation" if mode in {"receivables","receivables_days","receivables_issue","unallocated_ar","unallocated_ap"} else "policy"
  query={**(allocation_spec if mode in {"unallocated_ar","unallocated_ap"} else settlement_spec if mode in {"settlement_ar","settlement_ap","party_ar","party_ap","party_one_ar","party_one_ap","party_top_ar","party_top_ap","control_ar","control_ap"} else receivables_spec if mode in {"receivables","receivables_days","receivables_issue"} else asset_spec),prefix+"_file_id":peer_id,prefix+"_sha256":sha256(ledger_raw).hexdigest(),prefix+"_version":peer_bound["analysis_version"]}
 if mode in {"price_income","dated_fx","budget","budget_revenue","budget_ytd","budget_ytd_revenue","cost_allocation"}:
  peer=await upload_file(workspace_mode="ask",uploaded_file=UploadFile(filename="journal.csv",file=io.BytesIO(ledger_raw)),user=user,database=db)
  peer_id=peer["file_id"]
  peer_query={"operation":"finance.ledger","mode":"net_income","mapping":{"record_id":"id","date":"day","account":"account","category":"category","debit":"debit","credit":"credit","currency":"currency"},"currency":"EUR","as_of":"2025-01-31","period_start":"2025-01-01","income_category":"income","expense_category":"expense","coverage_complete":True}
  if mode=="dated_fx":
   peer_query.update(mode="account_balance",account_value="Cash")
   for field in ("period_start","income_category","expense_category"):peer_query.pop(field)
  elif mode in {"budget","budget_ytd"}:
   peer_query.update(mode="expense_total");peer_query.pop("income_category")
  if mode=="budget_ytd":peer_query["as_of"]="2025-03-31"
  if mode in {"budget_revenue","budget_ytd_revenue"}:peer_query=invoice_spec
  if mode=="cost_allocation":peer_query=pool_spec
  peer_body=FileWorkspaceAssignment(workspace_id="business",sha256=sha256(ledger_raw).hexdigest(),query=peer_query)
  peer_bound=await assign_analysis_workspace(peer_id,peer_body,user=user,database=db)
  if mode in {"budget_revenue","budget_ytd_revenue"}:query.update(mode="revenue_variance",side="revenue",invoice_file_id=peer_id,invoice_sha256=sha256(ledger_raw).hexdigest(),invoice_version=peer_bound["analysis_version"])
  elif mode=="cost_allocation":query.update(ledger_file_id=peer_id,ledger_sha256=sha256(ledger_raw).hexdigest(),ledger_version=peer_bound["analysis_version"])
  else:
   query.update(mode="real_net_income" if mode=="price_income" else "revalue_account" if mode=="dated_fx" else "cost_variance",ledger_file_id=peer_id,ledger_sha256=sha256(ledger_raw).hexdigest(),ledger_version=peer_bound["analysis_version"])
 if mode=="dated_fx":query.pop("amount")
 if mode.startswith("control_"):
  control_upload=await upload_file(workspace_mode="ask",uploaded_file=UploadFile(filename="control.csv",file=io.BytesIO(control_raw)),user=user,database=db)
  control_id=control_upload["file_id"]
  control_body=FileWorkspaceAssignment(workspace_id="business",sha256=sha256(control_raw).hexdigest(),query=control_spec)
  control_bound=await assign_analysis_workspace(control_id,control_body,user=user,database=db)
  query.update(ledger_file_id=control_id,ledger_sha256=sha256(control_raw).hexdigest(),ledger_version=control_bound["analysis_version"])
 body=FileWorkspaceAssignment(workspace_id="business",sha256=sha256(raw).hexdigest(),query=query)
 bound=await assign_analysis_workspace(fid,body,user=user,database=db);version=bound["analysis_version"]
 primary=await read_upload_analysis(fid,"business",version,"primary",user=user,database=db)
 oracle=await read_upload_analysis(fid,"business",version,"readback",user=user,database=db)
 assert primary["observation"]["rows"][0]["calendar_days_past_due" if mode in {"receivables_days","payables_days"} else "amount_exact_minor" if mode=="cost_allocation" else "depreciation_exact_major" if mode=="asset_policy" else "target_amount_exact_major" if mode=="dated_fx" else "variance_minor" if mode in {"budget","budget_revenue","budget_ytd","budget_ytd_revenue"} else "restated_amount_exact_major" if mode=="price_income" else "percent_exact" if mode=="price_index" else "amount_minor"]==expected
 if mode=="asset_snapshot":assert primary["observation"]==asset_snapshot_gold()
 if mode in {"invoice_tax","invoice_tax_one"}:
  assert primary["observation"]==invoice_tax_gold(mode=="invoice_tax_one")
 if mode in {"project_budget","project_overrun"}:
  assert primary["observation"]==project_budget_gold(mode=="project_overrun")
 if mode.startswith("control_"):
  from tests.files.test_content_extraction import control_settlement_gold
  assert primary["observation"]==control_settlement_gold(query)
 if mode.startswith("party_"):
  from tests.files.test_content_extraction import party_settlement_gold
  assert primary["observation"]==party_settlement_gold(query)
 request=StructuredBusinessRead(workspace_id="business",tool_name="uploads.read",source_id="upload-"+fid,source_version=version,operation_id=query["operation"],entity_id=fid,language="en")
 scope=TenantScope(tenant_id="tenant-a",user_id="owner",session_id="test-session",workspace=resolve_business_read_scope(db,principal_user_id="owner",workspace_locator="business"))
 source=ReadSourceBinding(source_id=request.source_id,version=version,tenant_id="tenant-a",workspace_id="business",origin="https://primary.example",credential_env="PRIMARY_TOKEN",enabled=True,operations={query["operation"]:{"path_template":f"/v1/files/{{entity_id}}/analysis/business/{version}/primary"}})
 readback=source.model_copy(update={"source_id":"oracle-"+fid,"origin":"https://oracle.example","credential_env":"ORACLE_TOKEN","operations":{query["operation"]:source.operations[query["operation"]].model_copy(update={"path_template":f"/v1/files/{{entity_id}}/analysis/business/{version}/readback"})}})
 assert compare_business_read_postcondition(scope,request,source,primary,readback,oracle["observation"])==(True,"independent_readback_matches")
 for foreign in ({"tenant_id":"other","user_id":"owner"},{"tenant_id":"tenant-a","user_id":"auditor"}):
  for read_mode in ("primary","readback"):
   with pytest.raises(HTTPException) as exc:await read_upload_analysis(fid,"business",version,read_mode,user=foreign,database=db)
   assert exc.value.status_code==404
 for write_mode in ("write", "delete"):
  with pytest.raises(HTTPException) as exc:await read_upload_analysis(fid,"business",version,write_mode,user=user,database=db)
  assert exc.value.status_code==409
 if mode in {"price_income","dated_fx","budget","budget_revenue","budget_ytd","budget_ytd_revenue","asset_policy","receivables","receivables_days","receivables_issue","cost_allocation","settlement_ar","settlement_ap","party_ar","party_ap","party_one_ar","party_one_ap","party_top_ar","party_top_ap","control_ar","control_ap","unallocated_ar","unallocated_ap"}:
  record=db.get(FileRecord,peer_id)
  for field,value,status in (("org_id","other",404),("user_id","other",404),("analysis_workspace_id","other",409),("analysis_query",(record.analysis_query or "")+" ",409)):
   old=getattr(record,field);setattr(record,field,value);db.commit()
   for read_mode in ("primary","readback"):
    with pytest.raises(HTTPException) as exc:await read_upload_analysis(fid,"business",version,read_mode,user=user,database=db)
    assert exc.value.status_code==status
   setattr(record,field,old);db.commit()
  from pathlib import Path
  path=Path(record.storage_path);path.write_bytes(ledger_raw+b"changed")
  with pytest.raises(HTTPException) as exc:await read_upload_analysis(fid,"business",version,"primary",user=user,database=db)
  assert exc.value.status_code==409
  path.write_bytes(ledger_raw)
  if mode in {"asset_policy","receivables","receivables_days","receivables_issue","settlement_ar","settlement_ap","party_ar","party_ap","party_one_ar","party_one_ap","party_top_ar","party_top_ap","control_ar","control_ap","unallocated_ar","unallocated_ap"}:
   bad=body.model_copy(update={"query":body.query.model_copy(update={"settlement_file_id" if mode in {"settlement_ar","settlement_ap","party_ar","party_ap","party_one_ar","party_one_ap","party_top_ar","party_top_ap","control_ar","control_ap"} else "allocation_file_id" if mode in {"receivables","receivables_days","receivables_issue","unallocated_ar","unallocated_ap"} else "policy_file_id":fid})})
   with pytest.raises(HTTPException) as exc:await assign_analysis_workspace(fid,bad,user=user,database=db)
   assert exc.value.status_code==422
  else:
   # A fully pinned but incomplete source month must not pass the income-period contract.
   incomplete=peer_body.model_copy(update={"query":peer_body.query.model_copy(update={"month":"2025-02-01"} if mode in {"budget_revenue","budget_ytd_revenue"} else {"as_of":"2025-01-30"})})
   incomplete_bound=await assign_analysis_workspace(peer_id,incomplete,user=user,database=db)
   bad=body.model_copy(update={"query":body.query.model_copy(update={"invoice_version" if mode in {"budget_revenue","budget_ytd_revenue"} else "ledger_version":incomplete_bound["analysis_version"]})})
   with pytest.raises(HTTPException) as exc:await assign_analysis_workspace(fid,bad,user=user,database=db)
   assert exc.value.status_code==422
   await assign_analysis_workspace(peer_id,peer_body,user=user,database=db)
 if mode in {"budget_revenue","budget_ytd_revenue"}:
  tax_data=peer_body.query.model_dump()
  tax_data.update(operation="finance.invoice-tax",subtotal_basis=None,tax_basis="signed_recorded_invoice_tax",credit_note_basis="signed_tax_included")
  tax_data["mapping"]={"record_id":tax_data["mapping"]["record_id"],"date":tax_data["mapping"]["date"],"tax":tax_data["mapping"]["subtotal"],"currency":tax_data["mapping"]["currency"]}
  tax_body=FileWorkspaceAssignment(workspace_id="business",sha256=sha256(ledger_raw).hexdigest(),query=tax_data)
  tax_bound=await assign_analysis_workspace(peer_id,tax_body,user=user,database=db)
  tax_pinned=body.model_copy(update={"query":body.query.model_copy(update={"invoice_version":tax_bound["analysis_version"]})})
  with pytest.raises(HTTPException) as exc:await assign_analysis_workspace(fid,tax_pinned,user=user,database=db)
  assert exc.value.status_code==422
  await assign_analysis_workspace(peer_id,peer_body,user=user,database=db)
 if mode.startswith("control_"):
  control_record=db.get(FileRecord,control_id)
  for field,value,status in (("org_id","other",404),("user_id","other",404),("analysis_workspace_id","other",409),("analysis_query",control_record.analysis_query+" ",409)):
   old=getattr(control_record,field);setattr(control_record,field,value);db.commit()
   for read_mode in ("primary","readback"):
    with pytest.raises(HTTPException) as exc:await read_upload_analysis(fid,"business",version,read_mode,user=user,database=db)
    assert exc.value.status_code==status
   setattr(control_record,field,old);db.commit()
  from pathlib import Path
  path=Path(control_record.storage_path);path.write_bytes(control_raw+b"changed")
  with pytest.raises(HTTPException) as exc:await read_upload_analysis(fid,"business",version,"primary",user=user,database=db)
  assert exc.value.status_code==409
  path.write_bytes(control_raw)
  for change in ({"ledger_file_id":fid},{"ledger_file_id":peer_id},{"control_account":"Wrong"},{"as_of":"2025-01-30"},{"currency":"USD"},{"minor_units":0}):
   bad=body.model_copy(update={"query":body.query.model_copy(update=change)})
   with pytest.raises(HTTPException) as exc:await assign_analysis_workspace(fid,bad,user=user,database=db)
   assert exc.value.status_code==422
  altered=control_body.model_copy(update={"query":control_body.query.model_copy(update={"mode":"account_movement","period_start":"2025-01-01"})})
  altered_bound=await assign_analysis_workspace(control_id,altered,user=user,database=db)
  bad=body.model_copy(update={"query":body.query.model_copy(update={"ledger_version":altered_bound["analysis_version"]})})
  with pytest.raises(HTTPException) as exc:await assign_analysis_workspace(fid,bad,user=user,database=db)
  assert exc.value.status_code==422
  await assign_analysis_workspace(control_id,control_body,user=user,database=db)
 change={"from_month":"2025-04-01","to_month":"2025-01-01"} if mode=="price_index" else {"as_of":"2025-01-30"}
 if mode in {"project_budget","project_overrun"}:change={"as_of":"2025-01-01"}
 if mode=="asset_snapshot":change={"category_value":"Car"}
 if mode in {"invoice_tax","invoice_tax_one"}:change={"record_id":"CREDIT-A" if mode=="invoice_tax_one" else "INV-A"}
 if mode=="price_income":change={"mode":"inflation","ledger_file_id":None,"ledger_sha256":None,"ledger_version":None}
 if mode=="dated_fx":change={"mode":"convert_amount","amount":"75","ledger_file_id":None,"ledger_sha256":None,"ledger_version":None}
 if mode in {"budget","budget_ytd"}:change={"mode":"line_amount","ledger_file_id":None,"ledger_sha256":None,"ledger_version":None}
 if mode in {"budget_revenue","budget_ytd_revenue"}:change={"mode":"line_amount","invoice_file_id":None,"invoice_sha256":None,"invoice_version":None}
 if mode=="asset_policy":change={"period":"annual"}
 if mode in {"receivables","receivables_days","receivables_issue"}:change={"document_id":"INV-2"} if mode=="receivables_days" else {"minimum_days":21}
 if mode=="cost_allocation":change={"max_departments":25}
 if mode in {"payables","payables_days","payables_issue"}:change={"document_id":"BILL-2"} if mode=="payables_days" else {"minimum_days":21}
 if mode.startswith("control_"):change={"ledger_version":None,"ledger_sha256":None,"ledger_file_id":None,"control_account":None,"view":"parties"}
 if mode in {"unallocated_ar","unallocated_ap"}:change={"party_id":"PARTY-A"}
 changed=body.model_copy(update={"query":body.query.model_copy(update=change)})
 await assign_analysis_workspace(fid,changed,user=user,database=db)
 with pytest.raises(HTTPException) as exc:await read_upload_analysis(fid,"business",version,"primary",user=user,database=db)
 assert exc.value.status_code==409



@pytest.mark.parametrize("change",[{"coverage_complete":False},{"as_of":"20250131"},{"account_value":"Cash"},{"mode":"write"},{"mode":"net_income"},{"period_start":"2025-01-01"}])
def test_ledger_query_missing_scope_or_write_mode_is_refused(change):
 from app.files.reconciliation import LedgerQuery
 from pydantic import ValidationError
 base={"operation":"finance.ledger","mode":"trial_balance","mapping":{"record_id":"id","date":"day","account":"account","debit":"debit","credit":"credit","currency":"currency"},"currency":"EUR","as_of":"2025-01-31","coverage_complete":True}
 with pytest.raises(ValidationError):LedgerQuery(**{**base,**change})
 with pytest.raises(ValidationError):LedgerQuery(**{**base,"mapping":{**base["mapping"],"credit":"debit"}})


@pytest.mark.asyncio
async def test_loan_id_owned_source_contract_alias_postcondition_and_authority(scenario,tmp_path,monkeypatch):
    from app.files import routes
    from tests.files.test_content_extraction import loan_source_query,loan_source_bytes
    from app.cognitive.agents.tool_registry import ReadSourceBinding
    from app.cognitive.protocols.tenant_scope import TenantScope
    from app.youtab_chat.schemas import StructuredBusinessRead
    from app.youtab_chat.business_read_postcondition import compare_business_read_postcondition
    db,_,_,_,_=scenario
    FileRecord.__table__.create(db.bind,checkfirst=True)
    monkeypatch.setattr(routes,"UPLOAD_ROOT",str(tmp_path))
    raw=loan_source_bytes();query=loan_source_query();user={"tenant_id":"tenant-a","user_id":"owner"}
    uploaded=await upload_file(workspace_mode="ask",uploaded_file=UploadFile(filename="organization-loans.csv",file=io.BytesIO(raw)),user=user,database=db)
    fid=uploaded["file_id"]
    body=FileWorkspaceAssignment(workspace_id="business",sha256=sha256(raw).hexdigest(),query=query)
    assigned=await assign_analysis_workspace(fid,body,user=user,database=db);version=assigned["analysis_version"]
    primary=await read_upload_analysis(fid,"business",version,"primary",loan_id="LN-42",user=user,database=db)
    oracle=await read_upload_analysis(fid,"business",version,"readback",loan_id="LN-42",user=user,database=db)
    assert primary["observation"]["rows"][0]["amount_minor"]=="10252"
    request=StructuredBusinessRead(workspace_id="business",tool_name="uploads.read",source_id="upload-"+fid,source_version=version,operation_id="finance.loan",entity_id="LN-42",language="en")
    scope=TenantScope(tenant_id="tenant-a",user_id="owner",session_id="test-session",workspace=resolve_business_read_scope(db,principal_user_id="owner",workspace_locator="business"))
    source=ReadSourceBinding(source_id=request.source_id,version=version,tenant_id="tenant-a",workspace_id="business",origin="https://primary.example",credential_env="PRIMARY_TOKEN",enabled=True,operations={"finance.loan":{"path_template":f"/v1/files/{fid}/loans/{{entity_id}}/analysis/business/{version}/primary"}})
    readback=source.model_copy(update={"source_id":"oracle-"+fid,"origin":"https://oracle.example","credential_env":"ORACLE_TOKEN","operations":{"finance.loan":source.operations["finance.loan"].model_copy(update={"path_template":f"/v1/files/{fid}/loans/{{entity_id}}/analysis/business/{version}/readback"})}})
    assert compare_business_read_postcondition(scope,request,source,primary,readback,oracle["observation"])==(True,"independent_readback_matches")
    for loan in (None,"LN-MISSING"):
        with pytest.raises(HTTPException) as exc:
            await read_upload_analysis(fid,"business",version,"primary",loan_id=loan,user=user,database=db)
        assert exc.value.status_code==404
    for foreign in ({"tenant_id":"other","user_id":"owner"},{"tenant_id":"tenant-a","user_id":"auditor"}):
        with pytest.raises(HTTPException) as exc:
            await read_upload_analysis(fid,"business",version,"primary",loan_id="LN-42",user=foreign,database=db)
        assert exc.value.status_code==404
    with pytest.raises(HTTPException) as exc:
        await read_upload_analysis(fid,"business",version,"write",loan_id="LN-42",user=user,database=db)
    assert exc.value.status_code==409
    changed=body.model_copy(update={"query":query.model_copy(update={"kind":"balance","index":1})})
    await assign_analysis_workspace(fid,changed,user=user,database=db)
    with pytest.raises(HTTPException) as exc:
        await read_upload_analysis(fid,"business",version,"primary",loan_id="LN-42",user=user,database=db)
    assert exc.value.status_code==409


@pytest.mark.parametrize("change", [{"index":True},{"kind":"interest","index":0},{"rate_basis":"APR"},{"timing":"month_start"},{"loan_id":"../LN-42"}])
def test_loan_contract_query_cannot_infer_or_escalate_policy(change):
    from tests.files.test_content_extraction import loan_source_query
    from pydantic import ValidationError
    with pytest.raises(ValidationError):loan_source_query(**change)


@pytest.mark.asyncio
@pytest.mark.parametrize("unbalanced",[False,True,"comparison"])
async def test_five_statement_sources_authority_and_control_gate(scenario,tmp_path,monkeypatch,unbalanced):
    import io
    from copy import deepcopy
    from hashlib import sha256
    from pathlib import Path
    from fastapi import UploadFile,HTTPException
    from app.files import routes
    from app.db.file_models import FileRecord
    from app.files.routes import FileWorkspaceAssignment,assign_analysis_workspace,read_upload_analysis,upload_file
    from app.cognitive.agents.tool_registry import ReadSourceBinding
    from app.cognitive.protocols.tenant_scope import TenantScope
    from app.youtab_chat.schemas import StructuredBusinessRead
    from app.youtab_chat.business_read_postcondition import compare_business_read_postcondition
    from tests.files.test_content_extraction import financial_statement_case,financial_statement_gold
    db,_,_,_,_=scenario
    FileRecord.__table__.create(db.bind,checkfirst=True)
    monkeypatch.setattr(routes,"UPLOAD_ROOT",str(tmp_path))
    user={"tenant_id":"tenant-a","user_id":"owner"}
    if unbalanced=="comparison":
        from tests.files.test_content_extraction import financial_comparison_case,financial_comparison_gold
        journal,spec,profiles=financial_comparison_case()
    else:journal,spec,profiles=financial_statement_case(unbalanced)
    records=[];control_bindings={}
    async def put_source(name,raw,query=None):
        uploaded=await upload_file(workspace_mode="ask",uploaded_file=UploadFile(filename=name,file=io.BytesIO(raw)),user=user,database=db)
        fid=uploaded["file_id"]
        body=FileWorkspaceAssignment(workspace_id="business",sha256=sha256(raw).hexdigest(),query=query)
        bound=await assign_analysis_workspace(fid,body,user=user,database=db)
        records.append((fid,raw,body))
        return fid,bound["analysis_version"],body
    for side,profile in profiles.items():
        ledger_id,ledger_version,_=await put_source(side+"-journal.csv",journal,profile["ledger_query"])
        event_id,event_version,_=await put_source(side+"-events.csv",profile["events"])
        profile["query"].update(ledger_file_id=ledger_id,ledger_version=ledger_version,
            settlement_file_id=event_id,settlement_version=event_version)
        control_id,control_version,control_body=await put_source(side+"-documents.csv",profile["documents"],profile["query"])
        spec["statement_controls"][side]={"file_id":control_id,"sha256":sha256(profile["documents"]).hexdigest(),"version":control_version}
        control_bindings[side]=(control_id,control_body)
    fid,version,body=await put_source("statement-journal.csv",journal,spec)
    primary=await read_upload_analysis(fid,"business",version,"primary",user=user,database=db)
    oracle=await read_upload_analysis(fid,"business",version,"readback",user=user,database=db)
    assert primary["observation"]==(financial_comparison_gold(spec) if unbalanced=="comparison" else financial_statement_gold(spec,unbalanced))
    request=StructuredBusinessRead(workspace_id="business",tool_name="uploads.read",source_id="upload-"+fid,source_version=version,operation_id="finance.ledger",entity_id=fid,language="en")
    scope=TenantScope(tenant_id="tenant-a",user_id="owner",session_id="test-session",workspace=resolve_business_read_scope(db,principal_user_id="owner",workspace_locator="business"))
    source=ReadSourceBinding(source_id=request.source_id,version=version,tenant_id="tenant-a",workspace_id="business",origin="https://primary.example",credential_env="PRIMARY_TOKEN",enabled=True,operations={"finance.ledger":{"path_template":f"/v1/files/{{entity_id}}/analysis/business/{version}/primary"}})
    readback=source.model_copy(update={"source_id":"oracle-"+fid,"origin":"https://oracle.example","credential_env":"ORACLE_TOKEN","operations":{"finance.ledger":source.operations["finance.ledger"].model_copy(update={"path_template":f"/v1/files/{{entity_id}}/analysis/business/{version}/readback"})}})
    assert compare_business_read_postcondition(scope,request,source,primary,readback,oracle["observation"])==(True,"independent_readback_matches")
    for foreign in ({"tenant_id":"other","user_id":"owner"},{"tenant_id":"tenant-a","user_id":"auditor"}):
        for mode in ("primary","readback"):
            with pytest.raises(HTTPException) as exc:await read_upload_analysis(fid,"business",version,mode,user=foreign,database=db)
            assert exc.value.status_code==404
    for write in ("write","delete"):
        with pytest.raises(HTTPException) as exc:await read_upload_analysis(fid,"business",version,write,user=user,database=db)
        assert exc.value.status_code==409
    # Every one of the seven real source records remains authority/version bound.
    for source_id,raw,_ in records:
        record=db.get(FileRecord,source_id)
        for field,value,status in (("org_id","other",404),("user_id","other",404),("analysis_workspace_id","other",409),("analysis_query",(record.analysis_query or "")+" ",409)):
            old=getattr(record,field);setattr(record,field,value);db.commit()
            for mode in ("primary","readback"):
                with pytest.raises(HTTPException) as exc:await read_upload_analysis(fid,"business",version,mode,user=user,database=db)
                assert exc.value.status_code==status
            setattr(record,field,old);db.commit()
        path=Path(record.storage_path);path.write_bytes(raw+b"changed")
        with pytest.raises(HTTPException) as exc:await read_upload_analysis(fid,"business",version,"primary",user=user,database=db)
        assert exc.value.status_code==409
        path.write_bytes(raw)
    # Real recomputed non-zero control is not a publishable statement gate.
    profile=profiles["receivables"]
    bad_docs=profile["documents"].replace(b",100,EUR",b",101,EUR")
    bad_id,bad_version,_=await put_source("unreconciled-documents.csv",bad_docs,profile["query"])
    bad_spec=deepcopy(spec);bad_spec["statement_controls"]["receivables"]={"file_id":bad_id,"sha256":sha256(bad_docs).hexdigest(),"version":bad_version}
    with pytest.raises(HTTPException) as exc:await assign_analysis_workspace(fid,FileWorkspaceAssignment(workspace_id="business",sha256=sha256(journal).hexdigest(),query=bad_spec),user=user,database=db)
    assert exc.value.status_code==422
    for side in profiles:
        control_id,control_body=control_bindings[side]
        dated_ledger=deepcopy(profiles[side]["ledger_query"]);dated_ledger["as_of"]="2025-01-30"
        dated_id,dated_version,_=await put_source(side+"-dated-journal.csv",journal,dated_ledger)
        wrong_body=control_body.model_copy(update={"query":control_body.query.model_copy(update={"as_of":"2025-01-30","ledger_file_id":dated_id,"ledger_version":dated_version})})
        wrong=await assign_analysis_workspace(control_id,wrong_body,user=user,database=db)
        wrong_spec=deepcopy(spec);wrong_spec["statement_controls"][side]["version"]=wrong["analysis_version"]
        with pytest.raises(HTTPException) as exc:await assign_analysis_workspace(fid,FileWorkspaceAssignment(workspace_id="business",sha256=sha256(journal).hexdigest(),query=wrong_spec),user=user,database=db)
        assert exc.value.status_code==422
        await assign_analysis_workspace(control_id,control_body,user=user,database=db)
    # A same-byte journal with a different confirmed column mapping cannot
    # silently supply the statement gate even when numeric values coincide.
    side="receivables";profile=profiles[side]
    alias_query=deepcopy(profile["ledger_query"]);alias_query["mapping"]["category"]="alt_category"
    alias_id,alias_version,_=await put_source("alias-journal.csv",journal,alias_query)
    alias_control=deepcopy(profile["query"]);alias_control.update(ledger_file_id=alias_id,ledger_version=alias_version)
    alias_id,alias_version,_=await put_source("alias-control.csv",profile["documents"],alias_control)
    alias_spec=deepcopy(spec);alias_spec["statement_controls"][side]={"file_id":alias_id,"sha256":sha256(profile["documents"]).hexdigest(),"version":alias_version}
    with pytest.raises(HTTPException) as exc:await assign_analysis_workspace(fid,FileWorkspaceAssignment(workspace_id="business",sha256=sha256(journal).hexdigest(),query=alias_spec),user=user,database=db)
    assert exc.value.status_code==422
    changed=body.model_copy(update={"query":body.query.model_copy(update={"comparison_view":"change"} if unbalanced=="comparison" else {"period_start":"2024-12-01"})})
    await assign_analysis_workspace(fid,changed,user=user,database=db)
    with pytest.raises(HTTPException) as exc:await read_upload_analysis(fid,"business",version,"primary",user=user,database=db)
    assert exc.value.status_code==409


@pytest.mark.asyncio
@pytest.mark.parametrize("fixture_name",["churn","sales_trend_public"])
async def test_supervised_snapshot_owned_query_readback_and_security_boundaries(scenario,tmp_path,monkeypatch,fixture_name):
    import io
    from hashlib import sha256
    from pathlib import Path
    from fastapi import UploadFile,HTTPException
    from app.files import routes
    from app.files.routes import upload_file,assign_analysis_workspace,read_upload_analysis,FileWorkspaceAssignment
    from app.db.file_models import FileRecord
    from tests.files.test_content_extraction import learned_predictive_evidence
    from app.cognitive.agents.tool_registry import ReadSourceBinding
    from app.cognitive.protocols.tenant_scope import TenantScope
    from app.youtab_chat.schemas import StructuredBusinessRead
    from app.youtab_chat.business_read_postcondition import compare_business_read_postcondition
    db,_,_,_,_=scenario;FileRecord.__table__.create(db.bind,checkfirst=True)
    monkeypatch.setattr(routes,"UPLOAD_ROOT",str(tmp_path));user={"tenant_id":"tenant-a","user_id":"owner"}
    raw,trained=learned_predictive_evidence();entry=trained["families"][fixture_name]
    if entry.get("source_snapshot_file"):
        root=Path(__file__).resolve().parents[4]/"docs/architecture/simorgh/zero-llm-first/evidence/P09.5/customer-pilot-20261013/r4-06-predictive"
        raw=(root/entry["source_snapshot_file"]).read_bytes()
    uploaded=await upload_file(workspace_mode="ask",uploaded_file=UploadFile(filename="predictive.json",file=io.BytesIO(raw)),user=user,database=db)
    fid=uploaded["file_id"];body=FileWorkspaceAssignment(workspace_id="business",sha256=sha256(raw).hexdigest(),query=entry["query"])
    assigned=await assign_analysis_workspace(fid,body,user=user,database=db);version=assigned["analysis_version"]
    primary=await read_upload_analysis(fid,"business",version,"primary",user=user,database=db)
    oracle=await read_upload_analysis(fid,"business",version,"readback",user=user,database=db)
    assert primary["observation"]==entry["observation"]
    request=StructuredBusinessRead(workspace_id="business",tool_name="uploads.read",source_id="upload-"+fid,source_version=version,operation_id="finance.predictive-model",entity_id=fid,language="en")
    scope=TenantScope(tenant_id="tenant-a",user_id="owner",session_id="test-session",workspace=resolve_business_read_scope(db,principal_user_id="owner",workspace_locator="business"))
    source=ReadSourceBinding(source_id=request.source_id,version=version,tenant_id="tenant-a",workspace_id="business",origin="https://primary.example",credential_env="PRIMARY_TOKEN",enabled=True,operations={request.operation_id:{"path_template":f"/v1/files/{{entity_id}}/analysis/business/{version}/primary"}})
    readback=source.model_copy(update={"source_id":"oracle-"+fid,"origin":"https://oracle.example","credential_env":"ORACLE_TOKEN","operations":{request.operation_id:source.operations[request.operation_id].model_copy(update={"path_template":f"/v1/files/{{entity_id}}/analysis/business/{version}/readback"})}})
    assert compare_business_read_postcondition(scope,request,source,primary,readback,oracle["observation"])==(True,"independent_readback_matches")
    for foreign in ({"tenant_id":"other","user_id":"owner"},{"tenant_id":"tenant-a","user_id":"auditor"}):
        with pytest.raises(HTTPException) as exc:await read_upload_analysis(fid,"business",version,"primary",user=foreign,database=db)
        assert exc.value.status_code==404
    for mode in ("write","delete"):
        with pytest.raises(HTTPException) as exc:await read_upload_analysis(fid,"business",version,mode,user=user,database=db)
        assert exc.value.status_code==409
    record=db.get(FileRecord,fid)
    for field,value in (("analysis_workspace_id","other"),("analysis_query",record.analysis_query+" ")):
        old=getattr(record,field);setattr(record,field,value);db.commit()
        with pytest.raises(HTTPException) as exc:await read_upload_analysis(fid,"business",version,"primary",user=user,database=db)
        assert exc.value.status_code==409
        setattr(record,field,old);db.commit()
    path=Path(record.storage_path);path.write_bytes(raw+b"changed")
    with pytest.raises(HTTPException) as exc:await read_upload_analysis(fid,"business",version,"readback",user=user,database=db)
    assert exc.value.status_code==409
