"""Owned PostgreSQL proof that the named HTTP code route settles before success."""

import json
import os
import time
import uuid
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from hashlib import sha256

import pytest
from app.auth import dependencies
from app.auth.register_service import personal_tenant_id
from app.auth.tokens import create_access_token
from app.apikeys import routes as apikey_routes
from app.db.apikey_models import APIKey
from app.brain.journal import BrainJournal
from app.brain.memory_link import BrainMemory
from app.brain.runtime import SimorghBrain
from app.db.cognitive_agent_models import AgentToolRegistryRow
from app.db.cognitive_models import CognitiveLayerFlag
from app.db.org_models import Organization
from app.db.subscription_models import Subscription
from app.db.usage_ledger_models import UsageLedgerEvent, UsageReservation
from app.db.user_models import ROLE_TENANT_ADMIN, User, UserSession
from app.inference import routes, simorgh
from app.youtab_chat import endpoint as chat_endpoint
from app.youtab_chat.schemas import StructuredBusinessRead
from app.usage.contracts import Workload
from app.memory.workspace_authority import resolve_private_memory_workspace
from app.office.enums import WorkspaceCapability, WorkspaceKind
from app.office.models import OrganizationWorkspaceAuthorityRecord, WorkspaceMembershipRecord, WorkspaceRecord
from app.office.scope import WorkspaceScope
from app.usage import reservation as lifecycle
from app.usage.contracts import CODE_FIRST_ROUTE_ID, UsageRefusalCode, UsageRefused
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select

from .harness import POSTGRES_ONLY, WIDE, new_account, publish_variant
from .test_simorgh_retail_binding import _publish
from .test_simorgh_retail_credit_hold import _fund

pytestmark = POSTGRES_ONLY


def test_organization_customer_key_settles_exact_code_and_revocation_refuses(db, sessions, monkeypatch):
    live_source = bool(os.getenv("SIMORGH_PILOT_RETAIL_LIVE_SOURCE"))
    real_workbook = live_source and os.getenv("SIMORGH_PILOT_REAL_WORKBOOK") == "1"
    account = "pilot-a" if live_source else new_account()
    user_id = f"org-user-{uuid.uuid4().hex}"
    workspace_id = "workspace-a" if live_source else f"org-work-{uuid.uuid4().hex}"
    session_id = f"session-{uuid.uuid4().hex}"
    chat = WIDE.allowance_for(Workload.CHAT)
    assert chat is not None
    authority = publish_variant(db, WIDE.model_copy(update={
        "allowed_profile_ids": (*WIDE.allowed_profile_ids, CODE_FIRST_ROUTE_ID),
        "workloads": {"chat": chat.model_copy(update={
            "features": (*chat.features, "office_access"),
            "allowed_profile_ids": (*chat.allowed_profile_ids, CODE_FIRST_ROUTE_ID),
        })},
    }))
    _publish(db, authority.entitlement_version_id, package_key=authority.package_key)
    db.add(Organization(id=account, name=account))
    db.add(User(id=user_id, org_id=account, username=user_id,
                hashed_password=sha256(b"test").hexdigest(), role=ROLE_TENANT_ADMIN))
    db.add(UserSession(
        id=session_id, user_id=user_id, org_id=account,
        refresh_token_hash=sha256(session_id.encode()).hexdigest(),
        expires_at=datetime.now(UTC) + timedelta(hours=1),
    ))
    db.flush()
    db.add(OrganizationWorkspaceAuthorityRecord(
        id=f"authority-{uuid.uuid4().hex}", tenant_id=account, organization_id=account,
        state="verified_active", verification_provenance_ref="verification:test",
        policy_version=1, entitlement_version=1, security_posture_satisfied=True,
        verification_valid_until=datetime.now(UTC) + timedelta(hours=1),
        authority_epoch=1, reconciliation_state="satisfied", verified_by_user_id=user_id,
    ))
    db.add(WorkspaceRecord(
        id=workspace_id, tenant_id=account, kind="organization", state="active",
        display_name="Business", organization_id=account, version=1,
        authority_epoch=1, created_by_user_id=user_id,
        business_read_enabled=True, business_read_policy_version=1,
    ))
    db.flush()
    membership_id = f"member-{uuid.uuid4().hex}"
    db.add(WorkspaceMembershipRecord(
        id=membership_id, tenant_id=account, workspace_id=workspace_id,
        user_id=user_id, generation=1, role="owner", state="active",
        authorization_version=1, granted_by_user_id=user_id, activated_at=datetime.now(UTC),
    ))
    db.add(Subscription(
        id=f"sub-{uuid.uuid4().hex}", org_id=account, product_id="youtab",
        plan_id=authority.package_key, package_key=authority.package_key,
        status="active", active=True, trial=False,
        payment_verified_at=datetime.now(UTC), payment_verification_ref="owned-test-only",
        current_period_end=datetime.now(UTC) + timedelta(days=1),
    ))
    db.add(CognitiveLayerFlag(
        tenant_id=account, flag_name="simorgh_business_read_enabled", enabled=True,
    ))
    _fund(db, account, 120_000)
    db.commit()

    monkeypatch.setattr(dependencies, "SessionLocal", sessions)
    monkeypatch.setattr(simorgh, "SessionLocal", sessions)
    monkeypatch.setattr(simorgh, "get_brain", lambda: SimorghBrain(
        memory=BrainMemory(), journal_factory=lambda rid: BrainJournal(rid, session_factory=sessions),
    ))
    monkeypatch.setattr(lifecycle, "resolve_authority", lambda db, **kw: authority)
    monkeypatch.setattr(routes, "is_flag_enabled", lambda *a, **kw: True)
    app = FastAPI()
    app.include_router(apikey_routes.router)
    app.include_router(routes.router)
    app.dependency_overrides[apikey_routes.db] = lambda: sessions()
    client = TestClient(app)
    account_token, _ = create_access_token(
        user_id=user_id, username=user_id, role=ROLE_TENANT_ADMIN,
        tenant_id=account, session_id=session_id,
    )
    issued = client.post("/v1/apikeys/simorgh/create", headers={
        "Authorization": f"Bearer {account_token}",
    }, json={"name": "org-pilot", "workspace_id": workspace_id,
             "expires_at": (datetime.now(UTC) + timedelta(days=1)).isoformat()})
    assert issued.status_code == 200, issued.text
    raw_key = issued.json()["api_key"]
    assert raw_key.startswith("YTB_")
    headers = {"Authorization": f"Bearer {raw_key}", "Idempotency-Key": "org-invoice-001"}
    assert [item["id"] for item in client.get("/v1/models", headers=headers).json()["data"]] == ["simorgh"]
    items = [(17, "12.49"), (44, "8.75"), (3, "125"), (120, "0.99"),
             (5, "48.30"), (19, "7.20"), (2, "199.99"), (11, "15.55")]
    invoice = {"version": 1, "currency": "EUR", "minor_units": 2,
               "items": [{"quantity": str(q), "unit_price": p} for q, p in items],
               "discount_percent": "5", "discount_if_subtotal_gt": "1000",
               "vat_percent": "21", "order": "discount_then_vat", "rounding": "half_up_final"}
    subtotal = sum(Fraction(q) * Fraction(p) for q, p in items)
    total = subtotal * (Fraction(95, 100) if subtotal > 1000 else 1) * Fraction(121, 100)
    cents = total * 100 + Fraction(1, 2)
    expected = f"EUR {cents.numerator // cents.denominator // 100}.{cents.numerator // cents.denominator % 100:02}"
    response = client.post("/v1/chat/completions", headers=headers, json={
        "model": "simorgh", "messages": [{"role": "user", "content": "invoice " + json.dumps(invoice)}],
        "code_first_only": True,
    })
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == expected
    assert response.json()["simorgh_result"]["verification"] == "verified"
    db.expire_all()
    hold = db.scalars(select(UsageReservation).where(UsageReservation.billing_account_id == account)).one()
    assert hold.state == "settled"
    assert [event.event_type for event in db.scalars(select(UsageLedgerEvent).where(
        UsageLedgerEvent.reservation_id == hold.id,
    ).order_by(UsageLedgerEvent.sequence))] == ["reserved", "settled"]
    primary_tool, oracle_tool = "pilot.crm.read", "pilot.crm.oracle"
    if live_source:
        from pilot_chat_registered_read_test import _oracle
        from pilot_registered_read_test import _source

        primary_metadata = _source()
        oracle_metadata = _oracle()
        primary_metadata["readback_tool_name"] = oracle_tool
    for name, source_id, origin, credential in (
        (primary_tool, "pilot-crm", "https://primary.example", "PILOT_CRM_TOKEN"),
        (oracle_tool, "pilot-oracle", "https://oracle.example", "PILOT_ORACLE_TOKEN"),
    ):
        metadata = (
            primary_metadata if name == primary_tool else oracle_metadata
        ) if live_source else {
            "source_id": source_id, "version": "v1", "tenant_id": account,
            "workspace_id": workspace_id, "origin": origin,
            "credential_env": credential, "enabled": True,
            "operations": {"orders.open": {"path_template": "/v1/orders/{entity_id}"}},
            **({"readback_tool_name": oracle_tool} if name == primary_tool else {}),
        }
        db.add(AgentToolRegistryRow(
            tool_id=f"tool-{uuid.uuid4().hex}", tenant_id=account, tool_name=name,
            category="network", sandbox_default=True, risk_class="medium",
            description="Owned registered read fixture", metadata_={"read_source": metadata},
        ))
        if not live_source:
            monkeypatch.setenv(credential, "owned-test-only")
    db.commit()
    observation = {"rows": [{"order_id": f"ORD-{index:03}", "amount_eur": str(index * 127)}
                            for index in range(1, 9)], "missing_fields": []}
    if live_source:
        from pilot_business_readback import _read as direct_oracle_sql

        oracle = direct_oracle_sql(
            os.environ["SIMORGH_PILOT_ORACLE_DB_URL"], account,
            "/v1/readback/features/top-hours" if real_workbook
            else "/v1/readback/accounts/AC-104/open-orders",
        )
        assert oracle is not None
        observation = json.loads(json.dumps(oracle["observation"], default=str))
    read_request = StructuredBusinessRead(
        workspace_id=workspace_id, tool_name=primary_tool,
        source_id="pilot-source" if live_source else "pilot-crm", source_version="v1",
        operation_id="features.top-hours" if real_workbook else "orders.open",
        entity_id=None if real_workbook else "AC-104", language="en",
    )
    async def reader(source, path, credential):
        assert path == "/v1/orders/AC-104" and credential == "owned-test-only"
        data = observation if source.source_id == "pilot-crm" else {
            "subject": {"tenant_id": account, "workspace_id": workspace_id,
                        "source_id": "pilot-crm", "source_version": "v1",
                        "operation_id": "orders.open", "entity_id": "AC-104"},
            "observation": observation,
        }
        return {"observation": data, "verified": False,
                "source_receipt_sha256": sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()}

    if live_source:
        from app.agents.tools.handlers.registered_read_transport import registered_https_reader

        monkeypatch.setenv("SIMORGH_READ_ALLOWED_PRIVATE_IPS", os.environ["SIMORGH_PILOT_ALLOWED_PEER_IP"])
        monkeypatch.setenv("SIMORGH_READ_CA_FILE", os.environ["SIMORGH_PILOT_TLS_CERT"])
        live_reader = registered_https_reader(
            allowed_private_ips=frozenset(
                peer.strip() for peer in os.environ["SIMORGH_PILOT_ALLOWED_PEER_IP"].split(",")
            ),
            ca_file=os.environ["SIMORGH_PILOT_TLS_CERT"],
        )
        reader = live_reader
    from app.db import database
    monkeypatch.setattr(database, "SessionLocal", sessions)
    monkeypatch.setattr(chat_endpoint, "SessionLocal", sessions)
    if not live_source:
        monkeypatch.setattr(chat_endpoint, "registered_https_reader", lambda **kw: reader)
    read_started = time.monotonic()
    read_response = client.post("/v1/chat/completions", headers={
        "Authorization": f"Bearer {raw_key}", "Idempotency-Key": "org-crm-001",
    }, json={"model": "simorgh", "messages": [{"role": "user",
        "content": read_request.exact_request_text()}], "code_first_only": True})
    read_ms = round((time.monotonic() - read_started) * 1000, 1)
    assert read_response.status_code == 200, read_response.text
    assert json.loads(read_response.json()["choices"][0]["message"]["content"]) == observation
    assert read_response.json()["simorgh_result"]["verification"] == "verified"
    if live_source:
        proof = read_response.json()["simorgh_result"]
        assert len(proof["source_receipt_sha256"]) == 64
        assert len(proof["readback_receipt_sha256"]) == 64
        assert proof["source_receipt_sha256"] != proof["readback_receipt_sha256"]
        large_rows = int(os.getenv("SIMORGH_PILOT_LARGE_DATA_ROWS") or "0")
        if large_rows:
            assert len(observation["rows"]) == large_rows + 2
            assert all(not row["order_id"].startswith("ORD-B-") for row in observation["rows"])
    db.expire_all()
    holds = list(db.scalars(select(UsageReservation).where(
        UsageReservation.billing_account_id == account,
    )))
    assert len(holds) == 2 and all(item.state == "settled" for item in holds)
    assert sum(item.retail_reserved_units for item in holds) == 120_000
    _fund(db, account, 60_000)
    db.commit()
    streamed = client.post("/v1/chat/completions", headers={
        "Authorization": f"Bearer {raw_key}", "Idempotency-Key": "org-crm-stream",
    }, json={"model": "simorgh", "messages": [{"role": "user",
        "content": read_request.exact_request_text()}], "code_first_only": True,
        "stream": True, "stream_options": {"include_usage": True}})
    assert streamed.status_code == 200 and streamed.text.endswith("data: [DONE]\n\n")
    assert '"verification": "verified"' in streamed.text and '"total_tokens": 0' in streamed.text
    frames = [json.loads(line[6:]) for line in streamed.text.splitlines()
              if line.startswith("data: {")]
    deltas = [frame["choices"][0]["delta"].get("content", "") for frame in frames
              if frame["choices"]]
    assert "".join(deltas) == json.dumps(observation, ensure_ascii=False,
                                          sort_keys=True, separators=(",", ":"))
    assert all(len(delta) <= 4096 for delta in deltas)
    assert any(frame["choices"] and frame["choices"][0]["finish_reason"] == "stop"
               for frame in frames)
    db.expire_all()
    holds = list(db.scalars(select(UsageReservation).where(
        UsageReservation.billing_account_id == account,
        UsageReservation.state == "settled",
    )))
    assert len(holds) == 3 and sum(item.retail_reserved_units for item in holds) == 180_000
    _fund(db, account, 60_000)
    db.commit()
    async def mismatched_reader(source, path, credential):
        result = await reader(source, path, credential)
        if source.source_id == "pilot-oracle":
            bad = result["observation"] | {"observation": {"rows": [], "missing_fields": []}}
            result = {"observation": bad, "verified": False,
                      "source_receipt_sha256": sha256(json.dumps(bad, sort_keys=True).encode()).hexdigest()}
        return result
    monkeypatch.setattr(chat_endpoint, "registered_https_reader", lambda **kw: mismatched_reader)
    mismatch = client.post("/v1/chat/completions", headers={
        "Authorization": f"Bearer {raw_key}", "Idempotency-Key": "org-crm-mismatch",
    }, json={"model": "simorgh", "messages": [{"role": "user",
        "content": read_request.exact_request_text()}], "code_first_only": True})
    assert mismatch.status_code == 503
    if not real_workbook:
        assert observation["rows"][0]["order_id"] not in mismatch.text
    db.expire_all()
    failed_hold = db.scalars(select(UsageReservation).where(
        UsageReservation.billing_account_id == account,
        UsageReservation.state == "failed",
    )).one()
    assert db.scalars(select(UsageLedgerEvent.event_type).where(
        UsageLedgerEvent.reservation_id == failed_hold.id,
    ).order_by(UsageLedgerEvent.sequence)).all() == ["reserved", "failed"]
    model_required = client.post("/v1/chat/completions", headers=headers, json={
        "model": "simorgh", "messages": [{"role": "user", "content": "Search open CRM orders"}],
    })
    # After P10.2, semantic requests reach the model path (_admit_simorgh + serve).
    # Without an engine assignment in this test DB, _admit_simorgh returns 503 simorgh-engine-unavailable.
    assert model_required.status_code == 503
    assert "retail-model-unavailable" not in model_required.text
    assert "simorgh-engine-unavailable" in model_required.text
    assert "Search open CRM orders" not in model_required.text
    with sessions.begin() as fresh:
        member = fresh.get(WorkspaceMembershipRecord, membership_id)
        member.state = "revoked"
        member.revoked_at = datetime.now(UTC)
        member.revoked_by_user_id = user_id
    assert client.get("/v1/models", headers=headers).status_code == 403
    assert client.post("/v1/chat/completions", headers=headers, json={
        "model": "simorgh", "messages": [{"role": "user", "content": "19*23"}],
        "code_first_only": True,
    }).status_code == 403
    db.expire_all()
    assert set(db.scalars(select(UsageReservation.id).where(
        UsageReservation.billing_account_id == account,
    ))) == {item.id for item in holds} | {failed_hold.id}
    if live_source:
        print(json.dumps({
            "owned_tls_sql_read": "verified", "rows": len(observation["rows"]),
            "read_latency_ms": read_ms,
            "settled_holds": len(holds), "settled_units": sum(
                item.retail_reserved_units for item in holds),
            "mismatched_readback": "refused_and_released",
            "revoked_membership": "denied", "model_calls": 0,
        }))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("mode", ["unfunded", "settled", "settled_without_header", "settlement_error"])
def test_named_retail_code_route_is_settled_or_refused(db, sessions, monkeypatch, stream, mode):
    authority = publish_variant(db, WIDE.model_copy(update={
        "allowed_profile_ids": (*WIDE.allowed_profile_ids, CODE_FIRST_ROUTE_ID),
    }))
    _publish(db, authority.entitlement_version_id, package_key=authority.package_key)
    account = new_account()
    if mode != "unfunded":
        _fund(db, account, 60_000)
    db.commit()

    principal = {
        "tenant_id": account, "user_id": "user-1", "workspace_id": "private-test",
        "session_id": "test-session", "customer_key_id": "customer-key-1",
        "retail_billing_account_id": account,
    }
    scope = WorkspaceScope(
        tenant_id=account, user_id="user-1", workspace_id="private-test",
        membership_id="test-member", membership_generation=1,
        authorization_version=1, workspace_epoch=1, workspace_kind=WorkspaceKind.PRIVATE,
        capabilities=frozenset({WorkspaceCapability.READ_CONTENT, WorkspaceCapability.WRITE_CONTENT}),
    )
    brain = SimorghBrain(
        memory=BrainMemory(), journal_factory=lambda rid: BrainJournal(rid, session_factory=sessions),
    )
    monkeypatch.setattr(simorgh, "get_brain", lambda: brain)
    monkeypatch.setattr(simorgh, "require_current_customer_key", lambda db, principal: None)
    monkeypatch.setattr(simorgh, "require_private_memory_workspace_http", lambda **kw: scope)
    monkeypatch.setattr(simorgh, "SessionLocal", sessions)
    monkeypatch.setattr(lifecycle, "resolve_authority", lambda db, **kw: authority)
    monkeypatch.setattr(routes, "is_flag_enabled", lambda *a, **kw: True)
    if mode == "settlement_error":
        monkeypatch.setattr(simorgh, "settle_verified_code", lambda *a, **kw: (_ for _ in ()).throw(
            UsageRefused(UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "settlement refused")))
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.get_simorgh_principal] = lambda: principal
    client = TestClient(app)
    payload = {"model": "simorgh", "messages": [{"role": "user", "content": "19*23"}],
               "code_first_only": True, "stream": stream}
    headers = {} if mode == "settled_without_header" else {"Idempotency-Key": "invoice-001"}
    response = client.post("/v1/chat/completions", headers=headers, json=payload)

    if mode == "unfunded":
        assert response.status_code == 402 and "437" not in response.text
        assert db.scalar(select(UsageReservation.id).where(
            UsageReservation.billing_account_id == account,
        )) is None
        return

    if mode == "settlement_error":
        assert response.status_code == 503 and "437" not in response.text
        db.expire_all()
        hold = db.scalars(select(UsageReservation).where(
            UsageReservation.billing_account_id == account,
        )).one()
        assert hold.state == "reserved"
        assert db.scalars(select(UsageLedgerEvent).where(
            UsageLedgerEvent.reservation_id == hold.id,
            UsageLedgerEvent.event_type == "settled",
        )).all() == []
        return

    assert response.status_code == 200 and "437" in response.text
    packet = (json.loads(next(x[6:] for x in response.text.split("\n\n")
                              if x.startswith("data: ") and "simorgh_result" in x))
              if stream else response.json())
    assert packet["simorgh_result"]["verification"] == "verified"
    db.expire_all()
    hold = db.scalars(select(UsageReservation).where(
        UsageReservation.billing_account_id == account,
    )).one()
    assert hold.state == "settled" and hold.retail_reserved_units == 60_000
    events = list(db.scalars(select(UsageLedgerEvent).where(
        UsageLedgerEvent.reservation_id == hold.id,
    ).order_by(UsageLedgerEvent.occurred_at)))
    assert [(event.event_type, event.retail_delta_units) for event in events] == [
        ("reserved", 60_000), ("settled", 60_000),
    ]
    assert hold.correlation_id == packet["simorgh_result"]["run_id"]
    replay = client.post("/v1/chat/completions", headers=headers, json=payload)
    assert replay.status_code == (402 if mode == "settled_without_header" else 409)
    assert "437" not in replay.text
    db.expire_all()
    assert db.scalars(select(UsageReservation.id).where(
        UsageReservation.billing_account_id == account,
    )).all() == [hold.id]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("revoke_during_turn", [None, "key", "owner", "workspace"])
def test_issued_customer_bearer_reaches_verified_charge_and_revokes(
    db, sessions, monkeypatch, stream, revoke_during_turn,
):
    user_id = f"user-{uuid.uuid4().hex}"
    account = personal_tenant_id(user_id)
    workspace_id = f"ws-{uuid.uuid4().hex}"
    raw_key = "YTB_" + uuid.uuid4().hex + uuid.uuid4().hex
    authority = publish_variant(db, WIDE.model_copy(update={
        "allowed_profile_ids": (*WIDE.allowed_profile_ids, CODE_FIRST_ROUTE_ID),
    }))
    _publish(db, authority.entitlement_version_id, package_key=authority.package_key)
    db.add(Organization(id=account, name=account))
    db.add(User(id=user_id, org_id=account, username=user_id, hashed_password=sha256(b"test").hexdigest()))
    db.flush()
    db.add(WorkspaceRecord(
        id=workspace_id, tenant_id=account, kind="private", state="active",
        display_name="Pilot", private_owner_user_id=user_id, version=1,
        authority_epoch=1, created_by_user_id=user_id,
    ))
    db.flush()
    db.add(WorkspaceMembershipRecord(
        id=f"mem-{uuid.uuid4().hex}", tenant_id=account, workspace_id=workspace_id,
        user_id=user_id, generation=1, role="owner", state="active",
        authorization_version=1, granted_by_user_id=user_id, activated_at=datetime.now(UTC),
    ))
    db.add(APIKey(
        id=f"key-{uuid.uuid4().hex}", org_id=account, user_id=user_id, name="pilot",
        hashed_key=sha256(raw_key.encode()).hexdigest(), scopes="simorgh:invoke",
        rate_limit="pending", active=True, key_kind="simorgh_customer",
        workspace_id=workspace_id, expires_at=datetime.now(UTC) + timedelta(days=1),
    ))
    _fund(db, account, 60_000)
    db.commit()

    monkeypatch.setattr(dependencies, "SessionLocal", sessions)
    monkeypatch.setattr(simorgh, "SessionLocal", sessions)
    monkeypatch.setattr(simorgh, "get_brain", lambda: SimorghBrain(
        memory=BrainMemory(), journal_factory=lambda rid: BrainJournal(rid, session_factory=sessions),
    ))
    monkeypatch.setattr(simorgh, "require_private_memory_workspace_http", lambda **kw:
                        resolve_private_memory_workspace(session_factory=sessions, **kw))
    monkeypatch.setattr(lifecycle, "resolve_authority", lambda db, **kw: authority)
    monkeypatch.setattr(routes, "is_flag_enabled", lambda *a, **kw: True)
    app = FastAPI()
    app.include_router(routes.router)
    client = TestClient(app)
    headers = {"Authorization": f"Bearer {raw_key}", "Idempotency-Key": "pilot-task-001"}
    assert [m["id"] for m in client.get("/v1/models", headers=headers).json()["data"]] == ["simorgh"]
    if revoke_during_turn is not None:
        original_reserve = simorgh._reserve_retail_code

        def reserve_then_revoke(turn, principal, idempotency_key):
            reservation_id = original_reserve(turn, principal, idempotency_key)
            with sessions.begin() as independent:
                if revoke_during_turn == "key":
                    independent.get(APIKey, principal["customer_key_id"]).active = False
                elif revoke_during_turn == "owner":
                    independent.get(User, user_id).locked = True
                else:
                    membership = independent.scalar(select(WorkspaceMembershipRecord).where(
                        WorkspaceMembershipRecord.workspace_id == workspace_id,
                        WorkspaceMembershipRecord.user_id == user_id,
                    ))
                    membership.state = "revoked"
                    membership.revoked_at = datetime.now(UTC)
                    membership.revoked_by_user_id = user_id
            return reservation_id

        monkeypatch.setattr(simorgh, "_reserve_retail_code", reserve_then_revoke)
    items = [("17", "12.49"), ("44", "8.75"), ("3", "125"), ("120", "0.99"),
             ("5", "48.30"), ("19", "7.20"), ("2", "199.99"), ("11", "15.55")]
    invoice = {"version": 1, "currency": "EUR", "minor_units": 2,
               "items": [{"quantity": q, "unit_price": p} for q, p in items],
               "discount_percent": "5", "discount_if_subtotal_gt": "1000",
               "vat_percent": "21", "order": "discount_then_vat", "rounding": "half_up_final"}
    subtotal = sum(Fraction(q) * Fraction(p) for q, p in items)
    total = subtotal * (Fraction(95, 100) if subtotal > 1000 else 1) * Fraction(121, 100)
    rounded = total * 100 + Fraction(1, 2)
    cents = rounded.numerator // rounded.denominator
    expected = f"EUR {cents // 100}.{cents % 100:02}"
    payload = {"model": "simorgh", "messages": [{"role": "user", "content": "invoice " + json.dumps(invoice)}],
               "stream": stream}
    response = client.post("/v1/chat/completions", headers=headers, json=payload)
    if revoke_during_turn is not None:
        assert response.status_code in {401, 403} and expected not in response.text
        db.expire_all()
        hold = db.scalars(select(UsageReservation).where(UsageReservation.billing_account_id == account)).one()
        assert hold.state == "reserved"
        assert db.scalars(select(UsageLedgerEvent).where(
            UsageLedgerEvent.reservation_id == hold.id,
            UsageLedgerEvent.event_type == "settled",
        )).all() == []
        return
    packet = (json.loads(next(x[6:] for x in response.text.split("\n\n")
                              if x.startswith("data: ") and "simorgh_result" in x))
              if stream else response.json())
    assert response.status_code == 200 and packet["simorgh_result"]["verification"] == "verified"
    answer = packet["choices"][0]["delta"]["content"] if stream else packet["choices"][0]["message"]["content"]
    assert answer == expected
    db.expire_all()
    hold = db.scalars(select(UsageReservation).where(UsageReservation.billing_account_id == account)).one()
    assert hold.state == "settled" and hold.retail_reserved_units == 60_000
    assert client.post("/v1/chat/completions", headers=headers, json=payload).status_code == 409
    with sessions.begin() as independent:
        independent.get(APIKey, db.scalar(select(APIKey.id).where(APIKey.org_id == account))).active = False
    assert client.get("/v1/models", headers=headers).status_code == 401
