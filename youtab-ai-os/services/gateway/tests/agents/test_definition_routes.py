"""/v1/agents/definitions — tenant-scoped Agent definition CRUD (ADR-0067).

Exercises the real SQL scoping against a shared in-memory SQLite
``agent_definitions`` table (no query mocks), so the tenant filter is genuinely
proven for list/get/create/update/soft-delete: a foreign tenant gets a
non-probeable 404.

Covers the Owner FINAL authorization policy (split write gate):

* read      — any authenticated tenant member, tenant-scoped;
* create/update — ``require_operator_or_above`` (operator+);
* delete    — the STRICTER ``require_tenant_admin_or_above`` (tenant_admin+):
  an operator delete is 403;
* cross-tenant read/update/delete → canonical 404 (no foreign payload load);
* a foreign / inactive / malformed Agent id is not resolvable by the run path
  (``registry.get_agent_for`` / ``list_agents_for``);
* the consumer projection never leaks provider/model/internal config;
* every mutation (create/update/delete) records exactly one audit event on the
  canonical ``auth_audit_log`` ledger.
"""

from __future__ import annotations

import json

import pytest
from app.agents import definition_routes as dr
from app.agents import definitions_service, registry
from app.agents.db_models import AgentDefinition, AgentDefinitionRetirement
from app.db.user_models import AuthAuditLog
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


@pytest.fixture()
def engine():
    # StaticPool + shared in-memory DB so a second connection (the run resolver's
    # own SessionLocal) sees the same rows the route/fixture wrote.
    eng = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    AgentDefinition.__table__.create(bind=eng, checkfirst=True)
    AgentDefinitionRetirement.__table__.create(bind=eng, checkfirst=True)
    AuthAuditLog.__table__.create(bind=eng, checkfirst=True)
    return eng


@pytest.fixture()
def session(engine):
    db = sessionmaker(bind=engine)()
    try:
        yield db
    finally:
        db.close()


def _user(tenant="t1", uid="u1", role="operator"):
    return {"tenant_id": tenant, "user_id": uid, "role": role}


def _audit_rows(session, kind=None):
    q = session.query(AuthAuditLog)
    if kind is not None:
        q = q.filter(AuthAuditLog.kind == kind)
    return q.order_by(AuthAuditLog.id.asc()).all()


# ---------------------------------------------------------------------------
# Reads — authenticated tenant member, tenant-scoped
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_same_tenant_member_can_read(session):
    a = await dr.create_definition({"name": "Alpha"}, user=_user(), db=session)
    # a plain viewer (member) of the same tenant can read/list
    member = _user(role="viewer")
    got = await dr.get_definition(a["id"], user=member, db=session)
    assert got["id"] == a["id"] and got["name"] == "Alpha"
    listed = await dr.list_definitions(user=member, db=session)
    assert {d["name"] for d in listed["definitions"]} == {"Alpha"}


@pytest.mark.asyncio
async def test_create_and_list_scoped_to_tenant(session):
    a = await dr.create_definition({"name": "Alpha"}, user=_user(), db=session)
    assert a["name"] == "Alpha" and a["active"] is True and a["id"].startswith("agd_")
    assert a["version"] == 1
    await dr.create_definition({"name": "Bravo"}, user=_user(tenant="t2"), db=session)

    mine = await dr.list_definitions(user=_user(), db=session)
    names = {d["name"] for d in mine["definitions"]}
    assert names == {"Alpha"}  # not t2's "Bravo"


@pytest.mark.asyncio
async def test_create_requires_name(session):
    with pytest.raises(HTTPException) as exc:
        await dr.create_definition({"name": "   "}, user=_user(), db=session)
    assert exc.value.status_code == 422


@pytest.mark.asyncio
async def test_created_by_user_id_stamped_on_create(session):
    out = await dr.create_definition({"name": "Attrib"}, user=_user(uid="creator-9"), db=session)
    assert out["created_by_user_id"] == "creator-9"
    got = await dr.get_definition(out["id"], user=_user(uid="creator-9"), db=session)
    assert got["created_by_user_id"] == "creator-9"


# ---------------------------------------------------------------------------
# Write gates — split policy (create/update=operator+, delete=tenant_admin+)
# ---------------------------------------------------------------------------


def test_create_update_gate_allows_operator_tier_and_blocks_viewer_support():
    for role in ("operator", "tenant_admin", "super_admin"):
        assert dr.require_operator_or_above(user=_user(role=role))["role"] == role
    for role in ("viewer", "support"):
        with pytest.raises(HTTPException) as exc:
            dr.require_operator_or_above(user=_user(role=role))
        assert exc.value.status_code == 403


def test_delete_gate_is_stricter_tenant_admin_or_above():
    # allowed: tenant_admin, super_admin
    for role in ("tenant_admin", "super_admin"):
        assert dr.require_tenant_admin_or_above(user=_user(role=role))["role"] == role
    # blocked: operator (below tenant_admin) plus viewer/support
    for role in ("operator", "viewer", "support"):
        with pytest.raises(HTTPException) as exc:
            dr.require_tenant_admin_or_above(user=_user(role=role))
        assert exc.value.status_code == 403


def test_delete_roles_are_a_strict_subset_of_write_roles():
    # Policy invariant: everyone who may delete may also write, but not vice
    # versa (operator writes but cannot delete).
    assert dr.DELETE_ROLES < dr.WRITE_ROLES
    assert "operator" in dr.WRITE_ROLES and "operator" not in dr.DELETE_ROLES


@pytest.mark.asyncio
async def test_operator_delete_is_denied_403_but_tenant_admin_delete_allowed(session):
    d = await dr.create_definition({"name": "Doomed"}, user=_user(), db=session)
    did = d["id"]

    # The route delete gate is require_tenant_admin_or_above — an operator is 403.
    with pytest.raises(HTTPException) as exc:
        # emulate the dependency the route declares
        gated = dr.require_tenant_admin_or_above(user=_user(role="operator"))
        await dr.delete_definition(did, user=gated, db=session)
    assert exc.value.status_code == 403
    # untouched — still active
    assert session.get(AgentDefinition, did).active is True

    # tenant_admin of the same tenant may delete
    admin = dr.require_tenant_admin_or_above(user=_user(role="tenant_admin"))
    res = await dr.delete_definition(did, user=admin, db=session)
    assert res == {"success": True, "id": did, "active": False}
    assert session.get(AgentDefinition, did).active is False


# ---------------------------------------------------------------------------
# Cross-tenant isolation — 404, no foreign payload load
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cross_tenant_read_and_update_are_404(session):
    d = await dr.create_definition({"name": "Owned"}, user=_user(tenant="t1"), db=session)
    did = d["id"]
    other = _user(tenant="t2", uid="u2", role="operator")

    for call in (
        lambda: dr.get_definition(did, user=other, db=session),
        lambda: dr.update_definition(did, {"description": "hax"}, user=other, db=session),
    ):
        with pytest.raises(HTTPException) as exc:
            await call()
        assert exc.value.status_code == 404

    theirs = await dr.list_definitions(user=other, db=session)
    assert theirs["definitions"] == []
    assert session.get(AgentDefinition, did).active is True


@pytest.mark.asyncio
async def test_cross_tenant_delete_is_404_for_passing_role(session):
    # Actor must pass the delete role gate first (tenant_admin) so we reach the
    # tenant-scope check and prove it returns 404 (not 403) on a foreign id.
    d = await dr.create_definition({"name": "Owned"}, user=_user(tenant="t1"), db=session)
    did = d["id"]
    foreign_admin = _user(tenant="t2", uid="u2", role="tenant_admin")
    with pytest.raises(HTTPException) as exc:
        await dr.delete_definition(did, user=foreign_admin, db=session)
    assert exc.value.status_code == 404
    assert session.get(AgentDefinition, did).active is True  # not touched


@pytest.mark.asyncio
async def test_malformed_id_is_404(session):
    # a garbage / non-existent id is indistinguishable from a foreign one
    with pytest.raises(HTTPException) as exc:
        await dr.get_definition("!!!not-an-id!!!", user=_user(), db=session)
    assert exc.value.status_code == 404
    admin = _user(role="tenant_admin")
    with pytest.raises(HTTPException) as exc:
        await dr.delete_definition("garbage-42", user=admin, db=session)
    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_update_mutates_only_allowed_fields(session):
    d = await dr.create_definition({"name": "M"}, user=_user(), db=session)
    did = d["id"]
    upd = await dr.update_definition(
        did,
        {
            "description": "new",
            "reasoning_strategy": "react",
            "token_budget": 1234,
            "name": "RENAMED",
            "tenant_id": "t2",
            "version": 99,
        },
        user=_user(),
        db=session,
    )
    assert upd["description"] == "new"
    assert upd["reasoning_strategy"] == "react"
    assert upd["token_budget"] == 1234
    assert upd["name"] == "M"
    assert upd["version"] == 1
    row = session.get(AgentDefinition, did)
    assert row.tenant_id == "t1"


# ---------------------------------------------------------------------------
# Run-resolution path (registry) — foreign / inactive Agent not resolvable
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cross_tenant_run_cannot_resolve_foreign_agent(engine, session, monkeypatch):
    # A run in tenant t1 resolves its agent via registry.get_agent_for(name, tenant).
    # Point the resolver's own SessionLocal at the same in-memory DB.
    monkeypatch.setattr("app.agents.registry.SessionLocal", sessionmaker(bind=engine))
    await dr.create_definition({"name": "Prod"}, user=_user(tenant="t2"), db=session)

    # tenant t1 tries to run t2's "Prod" agent by name -> not resolvable
    assert registry.get_agent_for("Prod", tenant_id="t1") is None
    # and the real owner does resolve it
    assert registry.get_agent_for("Prod", tenant_id="t2")["name"] == "Prod"


@pytest.mark.asyncio
async def test_inactive_agent_is_not_resolvable_for_a_run(engine, session, monkeypatch):
    monkeypatch.setattr("app.agents.registry.SessionLocal", sessionmaker(bind=engine))
    d = await dr.create_definition({"name": "Ghost"}, user=_user(tenant="t1"), db=session)
    admin = _user(role="tenant_admin")
    await dr.delete_definition(d["id"], user=admin, db=session)  # soft-delete

    # active-only run resolver no longer returns it
    assert registry.get_agent_for("Ghost", tenant_id="t1") is None
    assert all(a["name"] != "Ghost" for a in registry.list_agents_for("t1"))


# ---------------------------------------------------------------------------
# Consumer projection — no provider/model/internal config leaks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_response_does_not_leak_provider_model_or_internal_config(session):
    out = await dr.create_definition(
        {
            "name": "Secret",
            "model_preference": "deepseek",
            "voice": "shimmer",
            "system_prompt": "INTERNAL PROMPT",
        },
        user=_user(),
        db=session,
    )
    blob = json.dumps(out).lower()
    assert "model_preference" not in out
    assert "voice" not in out
    assert "system_prompt" not in out
    assert "tool_acl" not in out
    assert "deepseek" not in blob and "shimmer" not in blob and "internal prompt" not in blob
    # the row DID persist the pinned hints (settable, just not disclosed)
    row = session.get(AgentDefinition, out["id"])
    assert row.model_preference == "deepseek" and row.voice == "shimmer"
    assert row.system_prompt == "INTERNAL PROMPT"


@pytest.mark.asyncio
async def test_soft_delete_hides_from_default_list_but_row_survives(session):
    d = await dr.create_definition({"name": "Doomed"}, user=_user(), db=session)
    did = d["id"]
    admin = _user(role="tenant_admin")

    res = await dr.delete_definition(did, user=admin, db=session)
    assert res == {"success": True, "id": did, "active": False}

    active = await dr.list_definitions(user=_user(), db=session)
    assert did not in {x["id"] for x in active["definitions"]}
    inactive = await dr.list_definitions(user=_user(), db=session, include_inactive=True)
    assert did in {x["id"] for x in inactive["definitions"]}
    assert session.get(AgentDefinition, did) is not None
    assert session.get(AgentDefinition, did).active is False


# ---------------------------------------------------------------------------
# Audit — one event per mutation on the canonical auth_audit_log ledger
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_create_emits_audit_event(session):
    out = await dr.create_definition({"name": "Audited"}, user=_user(uid="op-1"), db=session)
    rows = _audit_rows(session, kind=dr.AUDIT_CREATED)
    assert len(rows) == 1
    row = rows[0]
    assert row.org_id == "t1"
    assert row.user_id == "op-1" and row.actor_user_id == "op-1"
    payload = json.loads(row.payload)
    assert payload["definition_id"] == out["id"]
    assert payload["name"] == "Audited" and payload["actor_role"] == "operator"


@pytest.mark.asyncio
async def test_update_emits_audit_event(session):
    d = await dr.create_definition({"name": "U"}, user=_user(), db=session)
    await dr.update_definition(d["id"], {"description": "x"}, user=_user(), db=session)
    rows = _audit_rows(session, kind=dr.AUDIT_UPDATED)
    assert len(rows) == 1
    payload = json.loads(rows[0].payload)
    assert payload["definition_id"] == d["id"]
    assert "description" in payload["fields"]


@pytest.mark.asyncio
async def test_delete_emits_audit_event(session):
    d = await dr.create_definition({"name": "D"}, user=_user(), db=session)
    admin = _user(uid="admin-1", role="tenant_admin")
    await dr.delete_definition(d["id"], user=admin, db=session)
    rows = _audit_rows(session, kind=dr.AUDIT_DELETED)
    assert len(rows) == 1
    assert rows[0].actor_user_id == "admin-1"
    assert json.loads(rows[0].payload)["definition_id"] == d["id"]


@pytest.mark.asyncio
async def test_every_mutation_records_exactly_one_event(session):
    # create + update + delete => 3 audit rows, one per mutation
    d = await dr.create_definition({"name": "Full"}, user=_user(), db=session)
    await dr.update_definition(d["id"], {"token_budget": 42}, user=_user(), db=session)
    admin = _user(role="tenant_admin")
    await dr.delete_definition(d["id"], user=admin, db=session)
    kinds = [r.kind for r in _audit_rows(session)]
    assert kinds == [dr.AUDIT_CREATED, dr.AUDIT_UPDATED, dr.AUDIT_DELETED]


# ---------------------------------------------------------------------------
# Greptile review hardening (ADR-0067): lifecycle-authz, one-active-version,
# payload validation, and version-race handling.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_operator_patch_cannot_change_active_lifecycle(session):
    # A tenant admin retires a definition (the delete boundary).
    op = _user(role="operator")
    d = await dr.create_definition({"name": "Life"}, user=op, db=session)
    did = d["id"]
    await dr.delete_definition(did, user=_user(role="tenant_admin"), db=session)
    assert session.get(AgentDefinition, did).active is False
    # An operator PATCH must NOT be able to revive it: active is not mutable.
    await dr.update_definition(did, {"active": True, "description": "x"}, user=op, db=session)
    assert session.get(AgentDefinition, did).active is False
    # Nor deactivate an active one through PATCH (that is the delete gate's job).
    d2 = await dr.create_definition({"name": "Life2"}, user=op, db=session)
    await dr.update_definition(d2["id"], {"active": False}, user=op, db=session)
    assert session.get(AgentDefinition, d2["id"]).active is True
    # "active" is deliberately not a PATCH-mutable field.
    assert "active" not in definitions_service.MUTABLE_FIELDS


@pytest.mark.asyncio
async def test_create_deactivates_previous_active_version(session):
    op = _user(role="operator")
    v1 = await dr.create_definition({"name": "Dup"}, user=op, db=session)
    v2 = await dr.create_definition({"name": "Dup"}, user=op, db=session)
    assert v2["version"] == 2
    # Active-only listing returns exactly one version for the name (the newest).
    active = await dr.list_definitions(user=op, db=session)
    dup = [x for x in active["definitions"] if x["name"] == "Dup"]
    assert len(dup) == 1 and dup[0]["version"] == 2
    assert session.get(AgentDefinition, v1["id"]).active is False
    assert session.get(AgentDefinition, v2["id"]).active is True
    # The older version survives (replay-only), retrievable with include_inactive.
    allv = await dr.list_definitions(user=op, db=session, include_inactive=True)
    assert {x["version"] for x in allv["definitions"] if x["name"] == "Dup"} == {1, 2}


@pytest.mark.asyncio
async def test_malformed_payload_types_are_422(session):
    op = _user(role="operator")
    for bad in (
        {"name": "B", "capabilities": "notalist"},  # str would become char list
        {"name": "B", "memory_recall_kinds": [1, 2]},  # not strings
        {"name": "B", "token_budget": "abc"},  # int() would 500
        {"name": "B", "cost_budget_cents": True},  # bool is not an int here
        {"name": "B", "reasoning_strategy": "bogus"},  # unsupported strategy
    ):
        with pytest.raises(HTTPException) as exc:
            await dr.create_definition(bad, user=op, db=session)
        assert exc.value.status_code == 422, bad
    # A well-formed create still works; a malformed PATCH is a 422 too.
    good = await dr.create_definition(
        {"name": "Ok", "capabilities": ["c"], "reasoning_strategy": "react"},
        user=op,
        db=session,
    )
    with pytest.raises(HTTPException) as exc:
        await dr.update_definition(good["id"], {"token_budget": "nan"}, user=op, db=session)
    assert exc.value.status_code == 422


@pytest.mark.asyncio
async def test_version_allocation_conflict_returns_409(session, monkeypatch):
    op = _user(role="operator")
    await dr.create_definition({"name": "Race"}, user=op, db=session)
    # Force every allocation to collide on the existing (tenant, name, 1) row so
    # the unique index rejects the insert on both the first try and the retry.
    monkeypatch.setattr(definitions_service, "_next_version", lambda *a, **k: 1)
    with pytest.raises(HTTPException) as exc:
        await dr.create_definition({"name": "Race"}, user=op, db=session)
    assert exc.value.status_code == 409


@pytest.mark.asyncio
async def test_non_string_and_out_of_range_fields_are_422(session):
    op = _user(role="operator")
    for bad in (
        {"name": "S", "system_prompt": {"not": "a string"}},
        {"name": "S", "model_preference": 123},
        {"name": "S", "voice": ["a"]},
        {"name": "S", "token_budget": 2_147_483_648},  # > int4 max
        {"name": "S", "cost_budget_cents": -1},  # negative
        {"name": "S", "memory_recall_limit": 32768},  # > SMALLINT max
    ):
        with pytest.raises(HTTPException) as exc:
            await dr.create_definition(bad, user=op, db=session)
        assert exc.value.status_code == 422, bad
    # the same guards apply to PATCH
    good = await dr.create_definition({"name": "SOk"}, user=op, db=session)
    with pytest.raises(HTTPException) as exc:
        await dr.update_definition(good["id"], {"voice": 9}, user=op, db=session)
    assert exc.value.status_code == 422


@pytest.mark.asyncio
async def test_operator_cannot_revive_a_tenant_admin_retired_name_403(session):
    op = _user(role="operator")
    admin = _user(role="tenant_admin")
    d = await dr.create_definition({"name": "Retired"}, user=op, db=session)
    # tenant admin retires the whole name (its only version is now inactive)
    await dr.delete_definition(d["id"], user=admin, db=session)
    assert definitions_service.name_is_retired(session, tenant_id="t1", name="Retired")
    # an operator create of that retired name is a 403 (revival is tenant-admin)
    with pytest.raises(HTTPException) as exc:
        await dr.create_definition({"name": "Retired"}, user=op, db=session)
    assert exc.value.status_code == 403
    # nothing was revived
    assert (
        session.query(AgentDefinition)
        .filter(AgentDefinition.name == "Retired", AgentDefinition.active.is_(True))
        .count()
        == 0
    )


@pytest.mark.asyncio
async def test_tenant_admin_may_revive_a_retired_name(session):
    op = _user(role="operator")
    admin = _user(role="tenant_admin")
    d = await dr.create_definition({"name": "Revivable"}, user=op, db=session)
    await dr.delete_definition(d["id"], user=admin, db=session)
    revived = await dr.create_definition({"name": "Revivable"}, user=admin, db=session)
    assert revived["active"] is True
    assert (
        session.query(AgentDefinition)
        .filter(AgentDefinition.name == "Revivable", AgentDefinition.active.is_(True))
        .count()
        == 1
    )


@pytest.mark.asyncio
async def test_operator_may_create_new_names_and_version_active_names(session):
    op = _user(role="operator")
    # brand-new name: allowed
    await dr.create_definition({"name": "Fresh"}, user=op, db=session)
    # a new version of an already-active name: allowed (not a revival)
    v2 = await dr.create_definition({"name": "Fresh"}, user=op, db=session)
    assert v2["version"] == 2 and v2["active"] is True


@pytest.mark.asyncio
async def test_long_name_prefix_cannot_bypass_the_retirement_gate(session):
    op = _user(role="operator")
    admin = _user(role="tenant_admin")
    base = "R" * 200  # the stored (canonical) name is exactly 200 chars
    d = await dr.create_definition({"name": base}, user=op, db=session)
    await dr.delete_definition(d["id"], user=admin, db=session)  # retire it
    assert definitions_service.name_is_retired(session, tenant_id="t1", name=base)
    # A longer name whose first 200 chars equal the retired name must NOT slip
    # past the gate by being truncated only at insert time.
    with pytest.raises(HTTPException) as exc:
        await dr.create_definition({"name": base + "OVERFLOW"}, user=op, db=session)
    assert exc.value.status_code == 403
    assert (
        session.query(AgentDefinition)
        .filter(AgentDefinition.name == base, AgentDefinition.active.is_(True))
        .count()
        == 0
    )


@pytest.mark.asyncio
async def test_patch_null_on_non_null_fields_is_422(session):
    op = _user(role="operator")
    d = await dr.create_definition({"name": "N", "capabilities": ["c"]}, user=op, db=session)
    for bad in (
        {"capabilities": None},
        {"memory_recall_kinds": None},
        {"reasoning_strategy": None},
    ):
        with pytest.raises(HTTPException) as exc:
            await dr.update_definition(d["id"], bad, user=op, db=session)
        assert exc.value.status_code == 422, bad
    # the stored capabilities are unchanged (not cleared)
    row = session.get(AgentDefinition, d["id"])
    assert row.capabilities == ["c"]


@pytest.mark.asyncio
async def test_casing_and_whitespace_variants_cannot_bypass_retirement(session):
    op = _user(role="operator")
    admin = _user(role="tenant_admin")
    d = await dr.create_definition({"name": "My Agent"}, user=op, db=session)
    await dr.delete_definition(d["id"], user=admin, db=session)  # name-scoped retire
    assert definitions_service.is_retired(session, tenant_id="t1", name="my agent")
    for variant in ("my agent", "MY AGENT", "  My   Agent  "):
        with pytest.raises(HTTPException) as exc:
            await dr.create_definition({"name": variant}, user=op, db=session)
        assert exc.value.status_code == 403, variant
    # tenant admin may revive via any variant
    revived = await dr.create_definition({"name": "MY AGENT"}, user=admin, db=session)
    assert revived["active"] is True
    assert not definitions_service.is_retired(session, tenant_id="t1", name="My Agent")


# --- ADR-0067 hardening (Agents 1-4 audit; PR #593 integration): NUL-byte 500s,
# --- create/PATCH type parity, consumer projection, payload forgery, PATCH parity.


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"name": "a\x00b"},
        {"name": "ok", "system_prompt": "a\x00b"},
        {"name": "ok", "description": "a\x00b"},
        {"name": "ok", "voice": "a\x00b"},
        {"name": "ok", "model_preference": "a\x00b"},
        {"name": "ok", "capabilities": ["good", "a\x00b"]},
        {"name": "ok", "memory_recall_kinds": ["a\x00b"]},
    ],
)
async def test_create_rejects_nul_in_any_string_field_422(session, payload):
    # A NUL byte reaches PostgreSQL as a raw psycopg2 ValueError (not IntegrityError)
    # -> unmapped 500. Reject at the validator so it is a clean 422 on every backend.
    with pytest.raises(HTTPException) as exc:
        await dr.create_definition(payload, user=_user(role="operator"), db=session)
    assert exc.value.status_code == 422, payload


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "patch",
    [
        {"system_prompt": "a\x00b"},
        {"description": "a\x00b"},
        {"capabilities": ["a\x00b"]},
        {"voice": "a\x00b"},
    ],
)
async def test_patch_rejects_nul_in_string_fields_422(session, patch):
    op = _user(role="operator")
    d = await dr.create_definition({"name": "NulPatch"}, user=op, db=session)
    with pytest.raises(HTTPException) as exc:
        await dr.update_definition(d["id"], patch, user=op, db=session)
    assert exc.value.status_code == 422, patch


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_name", [123, ["a"], {"n": 1}, 4.5])
async def test_create_rejects_non_string_name_422(session, bad_name):
    with pytest.raises(HTTPException) as exc:
        await dr.create_definition({"name": bad_name}, user=_user(role="operator"), db=session)
    assert exc.value.status_code == 422, bad_name


@pytest.mark.asyncio
async def test_create_rejects_non_string_description_like_patch_422(session):
    # create used to str()-coerce description while PATCH rejected it; parity now.
    op = _user(role="operator")
    with pytest.raises(HTTPException) as exc:
        await dr.create_definition({"name": "Div", "description": {"a": 1}}, user=op, db=session)
    assert exc.value.status_code == 422
    d = await dr.create_definition({"name": "Div2"}, user=op, db=session)
    with pytest.raises(HTTPException) as exc:
        await dr.update_definition(d["id"], {"description": {"a": 1}}, user=op, db=session)
    assert exc.value.status_code == 422


@pytest.mark.asyncio
async def test_get_and_list_strip_provider_hints(session):
    op = _user(role="operator")
    made = await dr.create_definition(
        {
            "name": "Hidden",
            "model_preference": "deepseek",
            "voice": "shimmer",
            "system_prompt": "SECRET",
        },
        user=op,
        db=session,
    )
    got = await dr.get_definition(made["id"], user=_user(role="viewer"), db=session)
    for leaked in ("model_preference", "voice", "system_prompt", "tool_acl"):
        assert leaked not in got, ("GET leaked", leaked)
    listed = await dr.list_definitions(user=_user(role="viewer"), db=session)
    row = next(d for d in listed["definitions"] if d["id"] == made["id"])
    for leaked in ("model_preference", "voice", "system_prompt", "tool_acl"):
        assert leaked not in row, ("LIST leaked", leaked)
    blob = json.dumps([got, row]).lower()
    assert "deepseek" not in blob and "shimmer" not in blob and "secret" not in blob
    stored = session.get(AgentDefinition, made["id"])
    assert stored.model_preference == "deepseek" and stored.voice == "shimmer"


@pytest.mark.asyncio
async def test_create_payload_cannot_forge_identity_or_attribution(session):
    op = _user(uid="realuser", role="operator")
    out = await dr.create_definition(
        {
            "name": "Inj",
            "tenant_id": "EVIL",
            "id": "agd_forged",
            "version": 999,
            "created_by_user_id": "victim",
            "active": False,
        },
        user=op,
        db=session,
    )
    row = session.get(AgentDefinition, out["id"])
    assert row.tenant_id == "t1"
    assert out["id"].startswith("agd_") and out["id"] != "agd_forged"
    assert row.version == 1
    assert row.created_by_user_id == "realuser"
    assert row.active is True


@pytest.mark.asyncio
async def test_patch_payload_cannot_forge_attribution_or_identity(session):
    op = _user(uid="realuser", role="operator")
    d = await dr.create_definition({"name": "P"}, user=op, db=session)
    await dr.update_definition(
        d["id"],
        {
            "created_by_user_id": "victim",
            "active": False,
            "tenant_id": "EVIL",
            "version": 5,
            "id": "agd_other",
            "description": "legit",
        },
        user=op,
        db=session,
    )
    row = session.get(AgentDefinition, d["id"])
    assert row.created_by_user_id == "realuser"
    assert row.active is True
    assert row.tenant_id == "t1"
    assert row.version == 1
    assert row.description == "legit"


@pytest.mark.asyncio
async def test_capabilities_defaults_to_empty_list_and_tool_acl_stays_null(session):
    out = await dr.create_definition({"name": "Caps"}, user=_user(role="operator"), db=session)
    assert out["capabilities"] == []
    assert session.get(AgentDefinition, out["id"]).tool_acl is None
    assert "tool_acl" not in out


@pytest.mark.asyncio
async def test_over_long_name_is_truncated_to_200(session):
    out = await dr.create_definition({"name": "L" * 250}, user=_user(role="operator"), db=session)
    assert len(out["name"]) == 200
    assert session.get(AgentDefinition, out["id"]).name == "L" * 200


@pytest.mark.asyncio
async def test_delete_is_idempotent(session):
    admin = _user(role="tenant_admin")
    d = await dr.create_definition({"name": "Twice"}, user=_user(role="operator"), db=session)
    first = await dr.delete_definition(d["id"], user=admin, db=session)
    second = await dr.delete_definition(d["id"], user=admin, db=session)
    assert first == second == {"success": True, "id": d["id"], "active": False}
    assert session.get(AgentDefinition, d["id"]).active is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    [
        {"token_budget": 2_147_483_648},
        {"cost_budget_cents": -1},
        {"memory_recall_limit": 32768},
        {"reasoning_strategy": "bogus"},
        {"capabilities": "notalist"},
    ],
)
async def test_patch_validation_matches_create(session, bad):
    op = _user(role="operator")
    d = await dr.create_definition({"name": "PV"}, user=op, db=session)
    with pytest.raises(HTTPException) as exc:
        await dr.update_definition(d["id"], bad, user=op, db=session)
    assert exc.value.status_code == 422, bad


# ---------------------------------------------------------------------------
# ADR-0067 reconcile hardening (Greptile P1s on the reconciled head):
#   1. reasoning_strategy validation must track the runtime strategy registry
#      so a definition can never validate here and then fail at execution with
#      UnknownStrategyError (reflexion/tot had no registered implementation).
#   2. legacy /register must serialize on the same per-identity advisory lock as
#      Definitions CRUD and map a one-active-per-name collision to a 409, never a
#      raw 500 (uq_agent_definitions_active_name, migration 0111).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unregistered_strategies_reflexion_and_tot_are_422(session):
    op = _user(role="operator")
    for bad in ("reflexion", "tot"):
        with pytest.raises(HTTPException) as exc:
            await dr.create_definition(
                {"name": "S", "reasoning_strategy": bad}, user=op, db=session
            )
        assert exc.value.status_code == 422, bad
        assert exc.value.detail == "reasoning_strategy_unsupported"


def test_strategy_validation_tracks_the_live_registry():
    from app.agents.strategies import list_strategies
    from app.agents.strategies import registry as strategy_registry
    from app.agents.strategies.echo import EchoStrategy

    # Every strategy the runtime can currently execute validates — nothing the
    # runtime can run is rejected.
    for good in list_strategies():
        assert dr._strategy(good) == good
    # The previously-drifting names have no registered implementation, so they
    # never validate (would have raised UnknownStrategyError at execution).
    for bad in ("reflexion", "tot"):
        with pytest.raises(HTTPException) as exc:
            dr._strategy(bad)
        assert exc.value.status_code == 422
    # Read LIVE, not frozen at import: a strategy registered now is accepted
    # immediately — the allow-set can never lag the registry get_strategy uses.
    strategy_registry.register_strategy("unit_probe_strategy", EchoStrategy)
    try:
        assert dr._strategy("unit_probe_strategy") == "unit_probe_strategy"
    finally:
        strategy_registry._REGISTRY.pop("unit_probe_strategy", None)


def test_legacy_register_takes_the_shared_identity_lock(engine, monkeypatch):
    # Legacy /register must serialize on the SAME per-identity lock as the CRUD
    # create, or the two paths can race the one-active-per-name unique index.
    monkeypatch.setattr("app.agents.registry.SessionLocal", sessionmaker(bind=engine))
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(
        definitions_service,
        "_serialize_identity",
        lambda db, *, tenant_id, name: seen.append((tenant_id, name)),
    )
    registry.register_agent(
        tenant_id="t1",
        name="Locked",
        description="d",
        system_prompt="s",
        capabilities=[],
        tool_acl=None,
    )
    assert ("t1", "Locked") in seen


def test_legacy_register_active_name_conflict_is_409_not_500(engine, monkeypatch):
    from sqlalchemy.exc import IntegrityError

    Maker = sessionmaker(bind=engine)
    monkeypatch.setattr("app.agents.registry.SessionLocal", Maker)
    # First registration holds the single active slot.
    registry.register_agent(
        tenant_id="t1",
        name="Dup",
        description="d",
        system_prompt="s",
        capabilities=[],
        tool_acl=None,
    )

    # Simulate a concurrent create winning the active slot: the commit of this
    # legacy registration raises the partial-unique-index IntegrityError. The
    # handler must roll back and raise the typed conflict (route → 409), never a
    # raw 500 with a poisoned session.
    class _CommitRaisesOnce:
        def __call__(self):
            s = Maker()
            s.commit = lambda: (_ for _ in ()).throw(  # type: ignore[assignment]
                IntegrityError("INSERT", {}, Exception("uq_agent_definitions_active_name"))
            )
            return s

    monkeypatch.setattr("app.agents.registry.SessionLocal", _CommitRaisesOnce())
    with pytest.raises(definitions_service.DefinitionVersionConflictError):
        registry.register_agent(
            tenant_id="t1",
            name="Dup",
            description="d2",
            system_prompt="s2",
            capabilities=[],
            tool_acl=None,
        )
    # The session was rolled back, not left poisoned: a fresh registration for a
    # different name still commits cleanly.
    monkeypatch.setattr("app.agents.registry.SessionLocal", Maker)
    ok = registry.register_agent(
        tenant_id="t1",
        name="Fresh",
        description="d",
        system_prompt="s",
        capabilities=[],
        tool_acl=None,
    )
    assert ok["name"] == "Fresh"


def test_legacy_register_of_a_retired_name_clears_the_tombstone(engine, monkeypatch):
    # ADR-0067: /register is super-admin-gated (an authorized revival path). It
    # must not leave an active version coexisting with a live retirement
    # tombstone — that contradictory state would keep operator CRUD creates
    # blocked while the name is runtime-resolvable.
    Maker = sessionmaker(bind=engine)
    monkeypatch.setattr("app.agents.registry.SessionLocal", Maker)

    seed = Maker()
    seed.add(
        AgentDefinitionRetirement(
            tenant_id="t1", normalized_name=definitions_service._normalize_name("Retired")
        )
    )
    seed.commit()
    seed.close()

    out = registry.register_agent(
        tenant_id="t1",
        name="Retired",
        description="d",
        system_prompt="s",
        capabilities=[],
        tool_acl=None,
    )
    assert out["name"] == "Retired"

    check = Maker()
    try:
        tombstone = (
            check.query(AgentDefinitionRetirement)
            .filter(
                AgentDefinitionRetirement.tenant_id == "t1",
                AgentDefinitionRetirement.normalized_name == "retired",
            )
            .first()
        )
        assert tombstone is None, "register must clear the retirement tombstone (revive)"
        active = (
            check.query(AgentDefinition)
            .filter(
                AgentDefinition.tenant_id == "t1",
                AgentDefinition.name == "Retired",
                AgentDefinition.active.is_(True),
            )
            .count()
        )
        assert active == 1
    finally:
        check.close()


def test_name_is_a_fixed_point_of_the_retirement_identity():
    # _name() must collapse-then-cap exactly as _normalize_name does (bar the
    # final lower-case), so no whitespace/length variant normalizes to a
    # different retirement key than its collapsed identity.
    canonical = " ".join(["ab"] * 66)  # collapsed, 197 chars
    variant = "   ".join(["ab"] * 66)  # same identity, 327 raw chars (triple spaces)
    assert len(variant) > 200 and len(canonical) <= 200
    stored = dr._name(variant)
    assert definitions_service._normalize_name(stored) == definitions_service._normalize_name(
        canonical
    )


@pytest.mark.asyncio
async def test_whitespace_variant_cannot_bypass_the_retirement_gate(session):
    op = _user(role="operator")
    admin = _user(role="tenant_admin")
    canonical = " ".join(["ab"] * 66)  # collapsed identity, <= 200 chars
    d = await dr.create_definition({"name": canonical}, user=op, db=session)
    await dr.delete_definition(d["id"], user=admin, db=session)  # retire the identity
    assert definitions_service.name_is_retired(session, tenant_id="t1", name=canonical)
    # A whitespace-inflated variant that OVERFLOWS 200 raw chars but collapses to
    # the same identity must NOT slip past the gate by being capped uncollapsed.
    variant = "   ".join(["ab"] * 66)  # 327 raw chars, same collapsed identity
    with pytest.raises(HTTPException) as exc:
        await dr.create_definition({"name": variant}, user=op, db=session)
    assert exc.value.status_code == 403
    assert (
        session.query(AgentDefinition)
        .filter(AgentDefinition.name == canonical, AgentDefinition.active.is_(True))
        .count()
        == 0
    )
