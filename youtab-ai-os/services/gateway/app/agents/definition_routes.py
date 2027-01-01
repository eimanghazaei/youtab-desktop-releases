"""Tenant-scoped Agent definition CRUD — /v1/agents/definitions (ADR-0067).

The product surface for a tenant to manage its own agent definitions. It reuses
the existing ``agent_definitions`` table (no new table) through
:mod:`app.agents.definitions_service`, whose every query filters ``tenant_id`` —
so a foreign or missing id returns 404 (non-probeable), matching the sessions,
projects and files surfaces. Responses go through the consumer projection
(:func:`app.agents.consumer_view.consumer_definition`), so provider/routing hints
(``model_preference``/``voice``) never reach the client.

Distinct from and does not touch the two sibling capabilities on
``/v1/agents``: ``/registry`` (engine agent discovery) and ``/register`` (the
legacy versioning control-plane path) both stay intact.

The write gate is SPLIT (ADR-0067, Owner final policy):

* Create / update — :func:`require_operator_or_above` (:data:`WRITE_ROLES`:
  operator, tenant_admin, super_admin).
* Delete — the stricter :func:`require_tenant_admin_or_above`
  (:data:`DELETE_ROLES`: tenant_admin, super_admin only) — an operator may
  author but not remove a tenant's shared agent.

Each role-set lives in one named constant so a threshold change is one line.
Reads only require an authenticated caller. Every mutation (create/update/delete)
emits a structured audit event through the canonical auth-audit ledger
(:func:`app.auth.audit.record` → ``auth_audit_log``); the write is best-effort and
never fails the request (matches the existing auth-audit convention).
"""

from __future__ import annotations

from typing import Any

from app.agents import consumer_view, definitions_service
from app.auth import audit
from app.auth.dependencies import (
    ROLE_OPERATOR,
    ROLE_SUPER_ADMIN,
    ROLE_TENANT_ADMIN,
    get_current_user,
)
from app.db.database import SessionLocal
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

router = APIRouter(prefix="/v1/agents/definitions", tags=["agents"])


# The source of truth for who may CREATE/UPDATE an agent definition (ADR-0067).
# operator, tenant_admin, super_admin allowed; viewer/support -> 403. Change the
# threshold by editing this one line.
WRITE_ROLES: frozenset[str] = frozenset({ROLE_SUPER_ADMIN, ROLE_TENANT_ADMIN, ROLE_OPERATOR})

# The source of truth for who may DELETE an agent definition (ADR-0067 final
# policy). Deliberately STRICTER than WRITE_ROLES: tenant_admin, super_admin only
# — an operator can author but must not remove a tenant's shared agent. viewer/
# support/operator -> 403. Change the threshold by editing this one line.
DELETE_ROLES: frozenset[str] = frozenset({ROLE_SUPER_ADMIN, ROLE_TENANT_ADMIN})

# Audit event kinds emitted for every state-changing operation on this surface.
AUDIT_CREATED = "agent_definition_created"
AUDIT_UPDATED = "agent_definition_updated"
AUDIT_DELETED = "agent_definition_deleted"


def _registered_strategies() -> frozenset[str]:
    """The strategy names the runtime can actually execute, read LIVE.

    The runtime strategy registry is the single source of truth: it is what
    execution resolves through ``get_strategy``, and ``app.agents.strategies``
    registers the built-ins eagerly on import. Read on every validation (not
    frozen at import) so the allow-set can never drift from — or lag — what the
    runtime will actually run. A hand-kept literal drifted the other way: it
    admitted ``reflexion`` and ``tot``, which have no registered implementation,
    so a definition pinning them validated here and then raised
    ``UnknownStrategyError`` at execution instead."""
    from app.agents.strategies import list_strategies

    return frozenset(list_strategies())


def _string_list(value: Any, field: str) -> list[str]:
    """A JSON array of strings, or 422. Guards against the ``list("abc")``
    trap (a bare string silently becoming a character list)."""
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise HTTPException(status_code=422, detail=f"{field}_must_be_a_string_array")
    if any("\x00" in x for x in value):
        raise HTTPException(status_code=422, detail=f"{field}_must_not_contain_nul")
    return value


def _int_field(
    value: Any, default: int | None, field: str, *, max_value: int = 2_147_483_647
) -> int:
    """A JSON integer (not a bool, not a numeric string), or 422. ``default`` is
    used only when the key is absent (``value is None``); an explicit non-int is
    always rejected rather than coerced or crashing with a 500."""
    if value is None:
        if default is None:
            raise HTTPException(status_code=422, detail=f"{field}_is_required")
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise HTTPException(status_code=422, detail=f"{field}_must_be_an_integer")
    # Bound to a non-negative integer within the target column's width
    # (``max_value``): the budget columns are SQL INTEGER and memory_recall_limit
    # is SMALLINT, so an out-of-range value is a 422 here rather than a
    # PostgreSQL overflow 500 at commit.
    if not 0 <= value <= max_value:
        raise HTTPException(status_code=422, detail=f"{field}_out_of_range")
    return int(value)


def _strategy(value: Any) -> str:
    """A supported reasoning strategy, or 422."""
    resolved = "echo" if value is None else value
    if not isinstance(resolved, str) or resolved not in _registered_strategies():
        raise HTTPException(status_code=422, detail="reasoning_strategy_unsupported")
    return resolved


def _opt_str(value: Any, field: str) -> str | None:
    """An optional free-text string. ``None`` stays ``None``; a non-string (dict,
    list, number) is a 422 rather than a value the String/Text column rejects at
    commit with a 500."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise HTTPException(status_code=422, detail=f"{field}_must_be_a_string")
    if "\x00" in value:
        raise HTTPException(status_code=422, detail=f"{field}_must_not_contain_nul")
    return value


def _name(value: Any) -> str:
    """The definition name: a required, NUL-free string, whitespace-collapsed and
    200-capped so the stored value is a fixed point of the retirement identity. A
    non-string is a 422 (not a ``str()`` coercion — that diverged from PATCH,
    which rejects it), and a NUL byte is a 422 (not a raw psycopg2 "cannot contain
    NUL" 500 on PostgreSQL).

    The collapse-then-cap MUST match ``_normalize_name`` (which does
    ``" ".join(name.split())[:200].lower()``) apart from the final lower-casing:
    doing a bare ``strip()[:200]`` here instead capped the *un*-collapsed input,
    so a name with internal whitespace near the 200-char boundary normalized to a
    different retirement key than its collapsed identity and slipped past the
    retirement gate. Collapsing first makes ``_normalize_name(_name(x))`` equal to
    the tombstone key for the same logical name, so no whitespace/length variant
    can revive a retired name."""
    if value is not None and not isinstance(value, str):
        raise HTTPException(status_code=422, detail="name_must_be_a_string")
    if isinstance(value, str) and "\x00" in value:
        raise HTTPException(status_code=422, detail="name_must_not_contain_nul")
    name = " ".join(str(value or "").split())[:200]
    if not name:
        raise HTTPException(status_code=422, detail="name_required")
    return name


def require_operator_or_above(user: dict = Depends(get_current_user)) -> dict:
    """Create/update gate: allow only roles in :data:`WRITE_ROLES`, else 403."""
    if user.get("role") not in WRITE_ROLES:
        raise HTTPException(status_code=403, detail="insufficient_permissions")
    return user


def require_tenant_admin_or_above(user: dict = Depends(get_current_user)) -> dict:
    """Delete gate: allow only roles in :data:`DELETE_ROLES` (tenant_admin,
    super_admin), else 403. Stricter than the create/update gate on purpose."""
    if user.get("role") not in DELETE_ROLES:
        raise HTTPException(status_code=403, detail="insufficient_permissions")
    return user


def _audit(
    db: Session, *, kind: str, user: dict, definition_id: str, extra: dict | None = None
) -> None:
    """Record a state-changing agent-definition mutation on the canonical
    auth-audit ledger. ``org_id`` is the tenant scope; ``actor_user_id`` and
    ``user_id`` are both the authenticated caller (self-acting). Best-effort:
    :func:`app.auth.audit.record` swallows storage failures so a mutation is
    never lost to an audit-write error."""
    payload: dict[str, Any] = {"definition_id": definition_id, "actor_role": user.get("role")}
    if extra:
        payload.update(extra)
    audit.record(
        db,
        kind=kind,
        org_id=user["tenant_id"],
        user_id=user["user_id"],
        actor_user_id=user["user_id"],
        payload=payload,
    )


def _db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Reads — authenticated caller, tenant-scoped.
# ---------------------------------------------------------------------------


@router.get("")
async def list_definitions(
    user=Depends(get_current_user),
    db: Session = Depends(_db),
    include_inactive: bool = False,
) -> dict[str, Any]:
    """List the caller tenant's agent definitions (active-only by default)."""
    rows = definitions_service.list_for_tenant(
        db, tenant_id=user["tenant_id"], include_inactive=bool(include_inactive)
    )
    return consumer_view.consumer_definitions(rows)


@router.get("/{definition_id}")
async def get_definition(
    definition_id: str, user=Depends(get_current_user), db: Session = Depends(_db)
) -> dict[str, Any]:
    """One definition owned by the caller tenant; 404 (non-probeable) otherwise."""
    row = definitions_service.get(db, tenant_id=user["tenant_id"], definition_id=definition_id)
    if row is None:
        raise HTTPException(status_code=404, detail="definition_not_found")
    return consumer_view.consumer_definition(row)


# ---------------------------------------------------------------------------
# Writes — create/update gated by require_operator_or_above, delete gated by the
# stricter require_tenant_admin_or_above; all still tenant-scoped and audited.
# ---------------------------------------------------------------------------


@router.post("")
async def create_definition(
    payload: dict[str, Any],
    user=Depends(require_operator_or_above),
    db: Session = Depends(_db),
) -> dict[str, Any]:
    """Create a definition for the caller's tenant. ``created_by_user_id`` is
    stamped from the authenticated identity (attribution only)."""
    # Canonicalize once (strip + 200-char cap) so the retirement gate and the
    # insert operate on the IDENTICAL stored value — a longer name whose 200-char
    # prefix matches a retired definition must not slip past the gate.
    name = _name(payload.get("name"))
    # Retirement is durable (ADR-0067): reviving a name whose every version is
    # soft-deleted is a tenant-admin-gated lifecycle action. The decision is made
    # inside create() under a row lock (see RevivalForbiddenError) so it cannot be
    # raced by a concurrent delete; here we only pass whether the caller is
    # allowed to revive. A brand-new name or a new version of an already-active
    # name stays operator-allowed.
    try:
        row = definitions_service.create(
            db,
            tenant_id=user["tenant_id"],
            created_by_user_id=user["user_id"],
            name=name,
            caller_may_revive=(user.get("role") in DELETE_ROLES),
            description=(
                (_opt_str(payload.get("description"), "description") or "").strip() or None
            ),
            system_prompt=_opt_str(payload.get("system_prompt"), "system_prompt"),
            capabilities=_string_list(payload.get("capabilities"), "capabilities"),
            reasoning_strategy=_strategy(payload.get("reasoning_strategy")),
            token_budget=_int_field(payload.get("token_budget"), 8000, "token_budget"),
            cost_budget_cents=_int_field(
                payload.get("cost_budget_cents"), 100, "cost_budget_cents"
            ),
            latency_budget_ms=_int_field(
                payload.get("latency_budget_ms"), 60_000, "latency_budget_ms"
            ),
            memory_recall_kinds=_string_list(
                payload.get("memory_recall_kinds"), "memory_recall_kinds"
            ),
            memory_recall_limit=_int_field(
                payload.get("memory_recall_limit"), 8, "memory_recall_limit", max_value=32767
            ),
            model_preference=_opt_str(payload.get("model_preference"), "model_preference"),
            voice=_opt_str(payload.get("voice"), "voice"),
        )
    except definitions_service.RevivalForbiddenError:
        raise HTTPException(
            status_code=403, detail="reviving_a_retired_definition_requires_tenant_admin"
        ) from None
    except definitions_service.DefinitionVersionConflictError:
        raise HTTPException(status_code=409, detail="definition_version_conflict") from None
    _audit(
        db,
        kind=AUDIT_CREATED,
        user=user,
        definition_id=row["id"],
        extra={"name": row["name"], "version": row["version"]},
    )
    return consumer_view.consumer_definition(row)


@router.patch("/{definition_id}")
async def update_definition(
    definition_id: str,
    payload: dict[str, Any],
    user=Depends(require_operator_or_above),
    db: Session = Depends(_db),
) -> dict[str, Any]:
    """Patch mutable fields on an owned definition; 404 if not owned."""
    changes = {k: v for k, v in payload.items() if k in definitions_service.MUTABLE_FIELDS}
    # Validate the types of the mutable fields a client actually sent, so a
    # malformed PATCH is a 422 rather than a 500 or a silently corrupted row.
    # On PATCH an explicit null for a non-null field is a 422, not a silent reset:
    # the create-time helpers treat None as "use default" (right for create, wrong
    # for an explicit PATCH clear).
    for _nn_key in ("capabilities", "memory_recall_kinds", "reasoning_strategy"):
        if _nn_key in changes and changes[_nn_key] is None:
            raise HTTPException(status_code=422, detail=f"{_nn_key}_must_not_be_null")
    if "capabilities" in changes:
        changes["capabilities"] = _string_list(changes["capabilities"], "capabilities")
    if "memory_recall_kinds" in changes:
        changes["memory_recall_kinds"] = _string_list(
            changes["memory_recall_kinds"], "memory_recall_kinds"
        )
    if "reasoning_strategy" in changes:
        changes["reasoning_strategy"] = _strategy(changes["reasoning_strategy"])
    for _str_key in ("system_prompt", "description", "model_preference", "voice"):
        if _str_key in changes:
            changes[_str_key] = _opt_str(changes[_str_key], _str_key)
    for _int_key in ("token_budget", "cost_budget_cents", "latency_budget_ms"):
        if _int_key in changes:
            changes[_int_key] = _int_field(changes[_int_key], None, _int_key)
    if "memory_recall_limit" in changes:
        changes["memory_recall_limit"] = _int_field(
            changes["memory_recall_limit"], None, "memory_recall_limit", max_value=32767
        )
    row = definitions_service.update(
        db,
        tenant_id=user["tenant_id"],
        definition_id=definition_id,
        changes=changes,
    )
    if row is None:
        raise HTTPException(status_code=404, detail="definition_not_found")
    _audit(
        db,
        kind=AUDIT_UPDATED,
        user=user,
        definition_id=definition_id,
        extra={"fields": sorted(changes.keys())},
    )
    return consumer_view.consumer_definition(row)


@router.delete("/{definition_id}")
async def delete_definition(
    definition_id: str,
    user=Depends(require_tenant_admin_or_above),
    db: Session = Depends(_db),
) -> dict[str, Any]:
    """Soft-delete (``active=False``) an owned definition; 404 if not owned. No
    hard delete — historical runs must stay replayable. Gated stricter than
    create/update: :func:`require_tenant_admin_or_above` (ADR-0067 final policy)."""
    row = definitions_service.soft_delete(
        db,
        tenant_id=user["tenant_id"],
        definition_id=definition_id,
        retired_by_user_id=user["user_id"],
    )
    if row is None:
        raise HTTPException(status_code=404, detail="definition_not_found")
    _audit(db, kind=AUDIT_DELETED, user=user, definition_id=definition_id)
    return {"success": True, "id": definition_id, "active": False}
