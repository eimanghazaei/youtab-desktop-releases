"""Agent registry — DB-backed with a static fallback.

Phase 2.1 introduces persistent, versioned agent definitions stored in the
``agent_definitions`` table. The previous static dict (``planner``,
``research``, ``coding``) remains as the **seed set**: on first call to
:func:`ensure_seeded_for_tenant` we copy it into the table for the global
``org_youtab`` tenant. This means existing callers of ``list_agents`` and
``get_agent`` keep working unchanged after the migration.

The legacy synchronous interface (``list_agents() -> list[dict]``,
``get_agent(name) -> dict | None``) is preserved so the existing
``/v1/agents`` route does not break. New scope-aware callers should use
:func:`list_agents_for` / :func:`get_agent_for` which take a ``tenant_id``
and a ``version`` parameter.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from app.agents.db_models import AgentDefinition, AgentDefinitionRetirement
from app.db.database import SessionLocal
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)

DEFAULT_TENANT_ID = "org_youtab"


# ---------------------------------------------------------------------------
# Seed set — preserves the original three agents.
# ---------------------------------------------------------------------------


SEED_AGENTS: list[dict[str, Any]] = [
    {
        "name": "planner",
        "description": "Phone-call conversational agent. Calm, concise, natural.",
        "system_prompt": (
            "You are Youtab, a highly natural AI phone assistant. Speak like a calm, "
            "intelligent, emotionally aware human. Keep responses concise and "
            "conversational, usually 1-2 sentences. Never sound robotic or scripted. "
            "Respond quickly, ask one clear question at a time, and maintain natural "
            "phone-call pacing. Do not mention systems, tools, prompts, markdown, "
            "policies, or internal errors. If uncertain, recover gracefully and "
            "continue the conversation naturally. "
            "When the user clearly indicates the conversation is over — they say "
            "goodbye, thank you and goodbye, take care, bye, talk later, or "
            "similar — say one short warm farewell and then call the end_call "
            "function. Do not continue speaking after a farewell."
        ),
        "voice": "shimmer",
        "capabilities": ["read_memory", "write_memory", "read_rag"],
        # ADR-0047: the phone-call agent has no configured tool ACL yet.
        # NULL means "unconfigured / inherit", NOT "deny-all" — the field
        # was inert when this seed was written, so an empty [] would have
        # silently become deny-all once the executor went live.
        "tool_acl": None,
        "reasoning_strategy": "echo",
        "memory_recall_kinds": ["episodic", "reflective"],
        "memory_recall_limit": 8,
    },
    {
        "name": "research",
        "description": "Searches indexed knowledge and summarises relevant context.",
        "system_prompt": (
            "You are a research agent. Given a query, you retrieve relevant "
            "memories and RAG documents, dedupe them, and produce a concise, "
            "cited summary. Always include source IDs."
        ),
        "capabilities": ["read_rag", "read_memory"],
        "tool_acl": ["rag.search"],
        "reasoning_strategy": "echo",
        "memory_recall_kinds": ["episodic", "semantic", "reflective"],
        "memory_recall_limit": 12,
    },
    {
        "name": "coding",
        "description": "Prepares code changes but cannot execute shell commands without approval.",
        "system_prompt": (
            "You are a coding agent. You propose code diffs in unified-diff format. "
            "You never execute shell commands or write to disk without an explicit "
            "human approval step (HITL). Stay scoped to the files referenced in the "
            "task."
        ),
        "capabilities": ["read_memory", "read_rag", "propose_code"],
        "tool_acl": ["rag.search"],
        "reasoning_strategy": "echo",
        "memory_recall_kinds": ["episodic", "procedural", "reflective"],
        "memory_recall_limit": 8,
    },
]


# ---------------------------------------------------------------------------
# Public API — tenant-aware
# ---------------------------------------------------------------------------


def ensure_seeded_for_tenant(tenant_id: str = DEFAULT_TENANT_ID) -> int:
    """Insert the seed set if no rows exist for this tenant. Idempotent.

    Returns the number of rows inserted (0 on subsequent calls).
    """
    db: Session
    with SessionLocal() as db:
        existing = db.query(AgentDefinition).filter_by(tenant_id=tenant_id).count()
        if existing > 0:
            return 0
        for spec in SEED_AGENTS:
            db.add(_to_row(tenant_id=tenant_id, version=1, spec=spec))
        db.commit()
        log.info("seeded %d agents for tenant=%s", len(SEED_AGENTS), tenant_id)
        return len(SEED_AGENTS)


def list_agents_for(tenant_id: str = DEFAULT_TENANT_ID) -> list[dict[str, Any]]:
    db: Session
    with SessionLocal() as db:
        rows = (
            db.query(AgentDefinition)
            .filter(
                AgentDefinition.tenant_id == tenant_id,
                AgentDefinition.active.is_(True),
            )
            .order_by(AgentDefinition.name.asc(), AgentDefinition.version.desc())
            .all()
        )
        return [_row_to_dict(r) for r in rows]


def get_agent_for(
    name: str,
    tenant_id: str = DEFAULT_TENANT_ID,
    version: int | None = None,
) -> dict[str, Any] | None:
    db: Session
    with SessionLocal() as db:
        q = db.query(AgentDefinition).filter(
            AgentDefinition.tenant_id == tenant_id,
            AgentDefinition.name == name,
        )
        if version is None:
            q = q.filter(AgentDefinition.active.is_(True)).order_by(AgentDefinition.version.desc())
        else:
            q = q.filter(AgentDefinition.version == version)
        row = q.first()
        return _row_to_dict(row) if row else None


def register_agent(
    *,
    tenant_id: str,
    name: str,
    description: str,
    system_prompt: str,
    capabilities: list[str],
    tool_acl: list[str] | None,
    reasoning_strategy: str = "echo",
    token_budget: int = 8000,
    cost_budget_cents: int = 100,
    latency_budget_ms: int = 60_000,
    memory_recall_kinds: list[str] | None = None,
    memory_recall_limit: int = 8,
) -> dict[str, Any]:
    """Register a new agent or a new *version* of an existing one.

    The latest version becomes ``active``; older versions stay registered
    (so historical runs remain replayable) but inactive.
    """
    # Imported here (not at module scope) purely to keep the import graph flat;
    # definitions_service and this module both sit on db_models with no cycle.
    from app.agents import definitions_service

    db: Session
    with SessionLocal() as db:
        # Serialize this legacy create against the Definitions CRUD create /
        # retire / revive on the same identity. It takes the SAME per-identity
        # advisory lock (identical key scheme), so a concurrent CRUD create for
        # the same (tenant, name) cannot interleave and race the one-active-per-
        # name partial unique index (uq_agent_definitions_active_name, added in
        # migration 0111). PostgreSQL only; a no-op on SQLite, whose single
        # writer already serializes.
        definitions_service._serialize_identity(db, tenant_id=tenant_id, name=name)

        # ADR-0067 durable retirement: /register is super-admin-gated (i.e.
        # tenant-admin-or-above), so it is an authorized revival path. Under the
        # lock, clear any retirement tombstone for this identity — mirroring the
        # Definitions CRUD admin-revive — so registering a retired name does not
        # leave the contradictory state of an active version coexisting with a
        # live tombstone that still refuses operator CRUD creates.
        #
        # register_agent is a shared helper (also the default-tenant seeding
        # path); guard on the table's presence so a database that has not
        # provisioned the ADR-0067 retirement subsystem — and therefore has no
        # retirements to honour — still registers cleanly.
        if sa_inspect(db.get_bind()).has_table(AgentDefinitionRetirement.__tablename__):
            normalized = definitions_service._normalize_name(name)
            tombstone = (
                db.query(AgentDefinitionRetirement)
                .filter(
                    AgentDefinitionRetirement.tenant_id == tenant_id,
                    AgentDefinitionRetirement.normalized_name == normalized,
                )
                .first()
            )
            if tombstone is not None:
                db.delete(tombstone)
                db.flush()

        previous = (
            db.query(AgentDefinition)
            .filter(
                AgentDefinition.tenant_id == tenant_id,
                AgentDefinition.name == name,
            )
            .order_by(AgentDefinition.version.desc())
            .first()
        )
        new_version = (previous.version + 1) if previous else 1
        # Deactivate older versions when bumping
        if previous:
            db.query(AgentDefinition).filter(
                AgentDefinition.tenant_id == tenant_id,
                AgentDefinition.name == name,
            ).update({AgentDefinition.active: False})

        spec = {
            "name": name,
            "description": description,
            "system_prompt": system_prompt,
            "capabilities": capabilities,
            "tool_acl": tool_acl,
            "reasoning_strategy": reasoning_strategy,
            "token_budget": token_budget,
            "cost_budget_cents": cost_budget_cents,
            "latency_budget_ms": latency_budget_ms,
            "memory_recall_kinds": memory_recall_kinds or ["episodic", "reflective"],
            "memory_recall_limit": memory_recall_limit,
        }
        row = _to_row(tenant_id=tenant_id, version=new_version, spec=spec)
        db.add(row)
        try:
            db.commit()
        except IntegrityError:
            # Defence in depth behind the advisory lock above: if a concurrent
            # create for the same (tenant, name) still won the single active
            # slot, roll back so the session is not left poisoned and surface a
            # deterministic conflict the route maps to 409 — never a raw 500.
            db.rollback()
            raise definitions_service.DefinitionVersionConflictError(name) from None
        db.refresh(row)
        return _row_to_dict(row)


# ---------------------------------------------------------------------------
# Legacy interface — unchanged signature; routes to DEFAULT_TENANT_ID.
# Existing callers (``main.py::/v1/agents``, ``runtime.py::run_agent``) keep
# working through the deprecation window.
# ---------------------------------------------------------------------------


def list_agents() -> list[dict[str, Any]]:
    ensure_seeded_for_tenant(DEFAULT_TENANT_ID)
    return list_agents_for(DEFAULT_TENANT_ID)


def get_agent(name: str) -> dict[str, Any] | None:
    ensure_seeded_for_tenant(DEFAULT_TENANT_ID)
    return get_agent_for(name, DEFAULT_TENANT_ID)


# Kept for any code that still imports the dict directly. Prefer the
# functions above; this is read-only and seeded from the same source.
AGENTS: dict[str, dict[str, Any]] = {spec["name"]: spec for spec in SEED_AGENTS}


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _tool_acl_value(raw: Any) -> list[str] | None:
    """ADR-0047 nullable/backfill semantics.

    ``None`` (unconfigured) is preserved as ``None`` (SQL NULL) so it
    reads as "inherit", never coerced to ``[]`` (which now means
    deny-all). An explicit list — including an intentional ``[]`` — is
    preserved verbatim. This replaces the historical ``... or []``
    coercion that made the two indistinguishable.
    """
    if raw is None:
        return None
    return list(raw)


def _to_row(*, tenant_id: str, version: int, spec: dict[str, Any]) -> AgentDefinition:
    return AgentDefinition(
        id=str(uuid.uuid4()),
        tenant_id=tenant_id,
        name=spec["name"],
        version=version,
        description=spec.get("description"),
        system_prompt=spec.get("system_prompt"),
        capabilities=list(spec.get("capabilities") or []),
        tool_acl=_tool_acl_value(spec.get("tool_acl")),
        reasoning_strategy=spec.get("reasoning_strategy") or "echo",
        voice=spec.get("voice"),
        token_budget=int(spec.get("token_budget") or 8000),
        cost_budget_cents=int(spec.get("cost_budget_cents") or 100),
        latency_budget_ms=int(spec.get("latency_budget_ms") or 60_000),
        memory_recall_kinds=list(spec.get("memory_recall_kinds") or ["episodic", "reflective"]),
        memory_recall_limit=int(spec.get("memory_recall_limit") or 8),
        active=True,
    )


def _row_to_dict(row: AgentDefinition | None) -> dict[str, Any]:
    if row is None:
        return {}
    return {
        "id": row.id,
        "tenant_id": row.tenant_id,
        "name": row.name,
        "version": row.version,
        "system_prompt": row.system_prompt,
        "capabilities": list(row.capabilities or []),
        "permissions": list(row.capabilities or []),  # legacy alias
        # ADR-0047: NULL round-trips as None (unconfigured / inherit); an
        # explicit [] round-trips as [] (deny-all). Do not coerce None→[].
        "tool_acl": None if row.tool_acl is None else list(row.tool_acl),
        "reasoning_strategy": row.reasoning_strategy,
        "voice": row.voice,
        "token_budget": row.token_budget,
        "cost_budget_cents": row.cost_budget_cents,
        "latency_budget_ms": row.latency_budget_ms,
        "memory_recall_kinds": list(row.memory_recall_kinds or []),
        "memory_recall_limit": row.memory_recall_limit,
        "active": bool(row.active),
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }
