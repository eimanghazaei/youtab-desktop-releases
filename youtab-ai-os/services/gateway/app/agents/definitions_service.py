"""Ownership-scoped data access for tenant agent definitions (ADR-0067).

The product CRUD surface (``/v1/agents/definitions``) reuses the existing
``agent_definitions`` table (see :mod:`app.agents.db_models`) but never crosses a
tenant boundary. Every query in this module filters ``tenant_id`` — including
:func:`get`, :func:`update` and :func:`soft_delete`, which resolve a row by id
*and* tenant so a foreign or missing id is indistinguishable (the route turns a
``None`` into a non-probeable 404). ``created_by_user_id`` is attribution only
and is never a filter: ``tenant_id`` is the sole isolation key, so no
cross-tenant read is possible even for a super_admin at this product surface.

Retirement is name-scoped and durable (ADR-0067): a tenant admin retiring a name
deactivates every active version and writes a tombstone keyed on
``(tenant_id, normalized_name)`` that survives with no active version. Create,
retire and revive on the same identity serialize under a PostgreSQL
transaction-scoped advisory lock, so a concurrent operator create cannot revive a
retired name and a concurrent create cannot outlive a retirement. Only an
explicit tenant-admin revive clears the tombstone.

Distinct from :mod:`app.agents.registry` (the versioning ``/register``
control-plane path) and from engine discovery (``/registry``): those stay
intact. This module is the owner-scoped read/write store the workspace UI uses.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import sqlalchemy as sa
from app.agents.db_models import AgentDefinition, AgentDefinitionRetirement
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

# Fields a PATCH may mutate. ``model_preference`` and ``voice`` are settable
# (a definition can pin them) but the route's consumer projection never returns
# them, so they never leak back out. ``name``/``version``/``tenant_id`` are
# immutable identity and are deliberately absent. ``active`` is ALSO absent on
# purpose: lifecycle (deactivation) is the tenant-admin-gated delete boundary,
# so an operator PATCH must never be able to deactivate a shared definition or
# revive one a tenant admin retired.
MUTABLE_FIELDS: frozenset[str] = frozenset(
    {
        "description",
        "system_prompt",
        "capabilities",
        "reasoning_strategy",
        "token_budget",
        "cost_budget_cents",
        "latency_budget_ms",
        "memory_recall_kinds",
        "memory_recall_limit",
        "model_preference",
        "voice",
    }
)


class DefinitionVersionConflictError(Exception):
    """A concurrent create for the same ``(tenant_id, name)`` won the single
    active slot — enforced at the database boundary by the
    ``uq_agent_definitions_active_name`` partial unique index (``WHERE active``)
    — or collided on the same version. The route maps this to a 409, never a raw
    500. ``active_id`` is the definition currently holding the active slot for
    this tenant/name (tenant-scoped; never another tenant's row), if present
    after rollback."""

    def __init__(self, name: str, *, active_id: str | None = None) -> None:
        super().__init__(name)
        self.name = name
        self.active_id = active_id


class RevivalForbiddenError(Exception):
    """Reviving a retired ``(tenant_id, normalized_name)`` — creating a new active
    version while a retirement tombstone exists — is a tenant-admin-gated
    lifecycle action (ADR-0067). Raised inside ``create()`` under the per-identity
    advisory lock so the decision cannot be raced by a concurrent retire; the
    route maps it to a 403."""


def _now() -> datetime:
    return datetime.now(UTC)


def _normalize_name(name: str) -> str:
    """The retirement identity for a name: whitespace-collapsed, 200-capped and
    lower-cased, so casing/whitespace variants map to one retirement key. Identity
    matching is done in Python (not a SQL ``lower()``) so it is consistent on
    every database and for legacy rows whose stored name was never collapsed."""
    return " ".join(name.split())[:200].lower()


def _serialize_identity(db: Session, *, tenant_id: str, name: str) -> None:
    """Take a transaction-scoped advisory lock on the ``(tenant, normalized-name)``
    retirement identity so create / retire / revive on the same identity
    serialize — even when no rows exist yet. PostgreSQL only; on SQLite the
    single-writer model already serializes writes, so this is a no-op there and
    the unit tests still exercise the logic."""
    if db.get_bind().dialect.name != "postgresql":
        return
    # Length-prefixed, injective join: the leading len(tenant_id) makes the
    # split unambiguous whatever characters tenant_id or the name contain. A NUL
    # (0x00) separator is rejected by psycopg2 ("string literal cannot contain
    # NUL"), so it must never be used in a bound SQL parameter.
    key = f"{len(tenant_id)}:{tenant_id}:{_normalize_name(name)}"
    db.execute(sa.text("SELECT pg_advisory_xact_lock(hashtext(:k)::bigint)"), {"k": key})


def _to_dict(row: AgentDefinition) -> dict[str, Any]:
    """Full row → dict. The route applies the consumer allowlist on top; this
    keeps provider hints (``model_preference``/``voice``) available to callers
    that legitimately need them (never the ordinary consumer response)."""
    return {
        "id": row.id,
        "tenant_id": row.tenant_id,
        "name": row.name,
        "version": row.version,
        "description": row.description,
        "system_prompt": row.system_prompt,
        "capabilities": list(row.capabilities or []),
        "reasoning_strategy": row.reasoning_strategy,
        "model_preference": row.model_preference,
        "voice": row.voice,
        "token_budget": row.token_budget,
        "cost_budget_cents": row.cost_budget_cents,
        "latency_budget_ms": row.latency_budget_ms,
        "memory_recall_kinds": list(row.memory_recall_kinds or []),
        "memory_recall_limit": row.memory_recall_limit,
        "active": bool(row.active),
        "created_by_user_id": row.created_by_user_id,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
    }


def list_for_tenant(
    db: Session, *, tenant_id: str, include_inactive: bool = False
) -> list[dict[str, Any]]:
    """List a tenant's definitions. Active-only unless ``include_inactive``."""
    q = db.query(AgentDefinition).filter(AgentDefinition.tenant_id == tenant_id)
    if not include_inactive:
        q = q.filter(AgentDefinition.active.is_(True))
    rows = q.order_by(AgentDefinition.name.asc(), AgentDefinition.version.desc()).all()
    return [_to_dict(r) for r in rows]


def get(db: Session, *, tenant_id: str, definition_id: str) -> dict[str, Any] | None:
    """Resolve one owned definition, or ``None`` (→ 404 at the route)."""
    row = _owned(db, tenant_id=tenant_id, definition_id=definition_id)
    return _to_dict(row) if row else None


def _owned(db: Session, *, tenant_id: str, definition_id: str) -> AgentDefinition | None:
    return (
        db.query(AgentDefinition)
        .filter(
            AgentDefinition.id == definition_id,
            AgentDefinition.tenant_id == tenant_id,
        )
        .first()
    )


def is_retired(db: Session, *, tenant_id: str, name: str) -> bool:
    """True when a durable retirement tombstone exists for the name's identity
    ``(tenant_id, normalized_name)``. Tenant-scoped; casing/whitespace variants
    share one tombstone, so none of them can bypass the gate."""
    return (
        db.query(AgentDefinitionRetirement)
        .filter(
            AgentDefinitionRetirement.tenant_id == tenant_id,
            AgentDefinitionRetirement.normalized_name == _normalize_name(name),
        )
        .first()
        is not None
    )


# Back-compat alias for the older call site / tests.
name_is_retired = is_retired


def _next_version(db: Session, *, tenant_id: str, name: str) -> int:
    previous = (
        db.query(AgentDefinition)
        .filter(
            AgentDefinition.tenant_id == tenant_id,
            AgentDefinition.name == name,
        )
        .order_by(AgentDefinition.version.desc())
        .first()
    )
    return (previous.version + 1) if previous else 1


def _active_identity_rows(db: Session, *, tenant_id: str, normalized: str) -> list[AgentDefinition]:
    """Every ACTIVE row of the tenant whose name normalizes to ``normalized``.

    The match is done in Python with :func:`_normalize_name` — the same
    normalization used for the tombstone — so casing AND repeated/edge whitespace
    are handled identically on every database, including rows created through the
    legacy ``/register`` path whose stored name was never whitespace-collapsed. A
    SQL ``lower()`` alone would miss those and leave a retired name resolvable."""
    return [
        row
        for row in db.query(AgentDefinition)
        .filter(
            AgentDefinition.tenant_id == tenant_id,
            AgentDefinition.active.is_(True),
        )
        .all()
        if _normalize_name(row.name) == normalized
    ]


def _deactivate_identity(db: Session, *, tenant_id: str, normalized: str) -> None:
    """Deactivate EVERY active version of the normalized identity (all casing/
    whitespace variants), so exactly one — or zero — is active per identity."""
    for row in _active_identity_rows(db, tenant_id=tenant_id, normalized=normalized):
        row.active = False
    db.flush()


def create(
    db: Session,
    *,
    tenant_id: str,
    created_by_user_id: str,
    name: str,
    description: str | None = None,
    system_prompt: str | None = None,
    capabilities: list[str] | None = None,
    reasoning_strategy: str = "echo",
    token_budget: int = 8000,
    cost_budget_cents: int = 100,
    latency_budget_ms: int = 60_000,
    memory_recall_kinds: list[str] | None = None,
    memory_recall_limit: int = 8,
    model_preference: str | None = None,
    voice: str | None = None,
    caller_may_revive: bool = True,
) -> dict[str, Any]:
    """Create (or, for a tenant-admin, revive) a definition for ``tenant_id``.

    Under the per-identity advisory lock: if a retirement tombstone exists, only a
    caller with ``caller_may_revive`` may proceed (clearing the tombstone) — an
    operator gets :class:`RevivalForbiddenError`. Every active version of the
    identity is deactivated before the new one becomes active, and the
    ``uq_agent_definitions_active_name`` partial unique index is defence in depth
    against a concurrent same-name create."""
    normalized = _normalize_name(name)
    # Serialize create / retire / revive on this identity (PostgreSQL advisory
    # xact lock; held until commit). A concurrent retire either commits before
    # this (tombstone visible below → refused/revived) or waits until this
    # commits (then retires the version created here).
    _serialize_identity(db, tenant_id=tenant_id, name=name)

    tombstone = (
        db.query(AgentDefinitionRetirement)
        .filter(
            AgentDefinitionRetirement.tenant_id == tenant_id,
            AgentDefinitionRetirement.normalized_name == normalized,
        )
        .first()
    )
    if tombstone is not None:
        if not caller_may_revive:
            raise RevivalForbiddenError(name)
        # Explicit tenant-admin revive: clear the durable retirement.
        db.delete(tombstone)
        db.flush()

    _deactivate_identity(db, tenant_id=tenant_id, normalized=normalized)
    row = AgentDefinition(
        id="agd_" + uuid.uuid4().hex,
        tenant_id=tenant_id,
        name=name,
        version=_next_version(db, tenant_id=tenant_id, name=name),
        description=description,
        system_prompt=system_prompt,
        capabilities=list(capabilities or []),
        reasoning_strategy=reasoning_strategy or "echo",
        model_preference=model_preference,
        voice=voice,
        token_budget=int(token_budget),
        cost_budget_cents=int(cost_budget_cents),
        latency_budget_ms=int(latency_budget_ms),
        memory_recall_kinds=list(memory_recall_kinds or []),
        memory_recall_limit=int(memory_recall_limit),
        active=True,
        created_by_user_id=created_by_user_id,
    )
    db.add(row)
    try:
        db.commit()
    except IntegrityError:
        # A concurrent create for the same (tenant, name) committed first and
        # holds the single active slot (or the same version). Roll back so the
        # session is never left poisoned, then re-read the authoritative active
        # row — tenant-scoped, so never another tenant's record — and surface a
        # deterministic 409 conflict rather than a raw 500.
        db.rollback()
        current_rows = _active_identity_rows(db, tenant_id=tenant_id, normalized=normalized)
        raise DefinitionVersionConflictError(
            name, active_id=(current_rows[0].id if current_rows else None)
        ) from None
    db.refresh(row)
    return _to_dict(row)


def update(
    db: Session,
    *,
    tenant_id: str,
    definition_id: str,
    changes: dict[str, Any],
) -> dict[str, Any] | None:
    """Patch mutable fields on an owned definition. Returns ``None`` (→ 404) if
    the id is not owned by ``tenant_id``. Only keys in :data:`MUTABLE_FIELDS`
    are applied; anything else in ``changes`` is ignored."""
    row = _owned(db, tenant_id=tenant_id, definition_id=definition_id)
    if row is None:
        return None
    for field in MUTABLE_FIELDS:
        if field in changes:
            setattr(row, field, changes[field])
    row.updated_at = _now()
    db.commit()
    db.refresh(row)
    return _to_dict(row)


def retire(
    db: Session, *, tenant_id: str, name: str, retired_by_user_id: str | None = None
) -> None:
    """Name-scoped durable retirement (ADR-0067). Under the per-identity advisory
    lock: deactivate EVERY active version of ``(tenant, normalized-name)`` and
    write a tombstone so the name stays retired even with no active version and
    against a concurrent create. Idempotent — retiring an already-retired name
    just re-asserts the state."""
    normalized = _normalize_name(name)
    _serialize_identity(db, tenant_id=tenant_id, name=name)
    _deactivate_identity(db, tenant_id=tenant_id, normalized=normalized)
    exists = (
        db.query(AgentDefinitionRetirement)
        .filter(
            AgentDefinitionRetirement.tenant_id == tenant_id,
            AgentDefinitionRetirement.normalized_name == normalized,
        )
        .first()
    )
    if exists is None:
        db.add(
            AgentDefinitionRetirement(
                tenant_id=tenant_id,
                normalized_name=normalized,
                retired_by_user_id=retired_by_user_id,
            )
        )
    db.commit()


def soft_delete(
    db: Session,
    *,
    tenant_id: str,
    definition_id: str,
    retired_by_user_id: str | None = None,
) -> dict[str, Any] | None:
    """Tenant-admin delete = name-scoped durable retirement. Resolves the owned
    row (``None`` → 404 at the route) then retires its whole name: every active
    version is deactivated and a durable tombstone is written. No hard delete —
    historical versions stay replayable."""
    row = _owned(db, tenant_id=tenant_id, definition_id=definition_id)
    if row is None:
        return None
    retire(db, tenant_id=tenant_id, name=row.name, retired_by_user_id=retired_by_user_id)
    db.refresh(row)
    return _to_dict(row)
