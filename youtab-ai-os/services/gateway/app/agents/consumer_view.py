"""Consumer-facing projections for /v1/agents (Owner disclosure correction).

Ordinary users must never see the underlying engine/provider/model, versions,
internal API/topology, tenant/role internals, or raw backend errors. The engine
and connector return rich internal data (engine_version, contract_version,
model, provider, usage, ...); these projections are **allowlists** — a field not
explicitly kept is dropped — so a new internal field can never leak by default.

The product stays model-agnostic and multi-engine INTERNALLY: this only changes
what the consumer DTO carries, not routing. Internal metadata remains available
to privileged diagnostics (see routes: /v1/agents/diagnostics) and to
audit/billing/provenance paths, never in the ordinary consumer response.
"""

from __future__ import annotations

from typing import Any, cast

# Engine/connector honest status -> product-level status shown to users.
_STATUS_TO_PRODUCT = {
    "CONNECTED": "online",
    "NOT_CONFIGURED": "not_configured",
    "RUNTIME_UNAVAILABLE": "unavailable",
    "VERSION_MISMATCH": "unavailable",
}

# Consumer run projection — allowlist. NB: model/provider/usage/*version dropped.
_RUN_KEEP = frozenset(
    {
        "run_id",
        "status",
        "task",
        # NB: 'title' is deliberately NOT kept — the engine prefixes it with the
        # internal tenant id (e.g. "[_platform] ..."); the clean 'task' is shown.
        "result",
        "execution_mode",  # "model" | "deterministic" — a capability, not a provider
        "agent_name",
        "agent_id",
        "created_at",
        "started_at",
        "finished_at",
        "artifacts",  # already provider-free (name/size/kind/id)
        "goal_mode",
        "engine_selection",  # branded product-engine decision — see allowlist below
    }
)

# Consumer engine-selection projection — allowlist. The engine reports
# {profile_id, public_label}; the gateway may attach the fuller resolution
# {engine_id, selected_engine, selection_mode, routing_reason, fallback_used,
# available}. Every one of these is a branded product fact or a boolean —
# provider/model/endpoint are structurally absent — but the allowlist keeps a
# future field from leaking by default.
_ENGINE_SELECTION_KEEP = frozenset(
    {
        "engine_id",
        "profile_id",
        "public_label",
        "selected_engine",
        "selection_mode",
        "requested_engine",
        "routing_reason",
        "fallback_used",
        "available",
    }
)


def _consumer_engine_selection(sel: Any) -> Any:
    return (
        {k: v for k, v in sel.items() if k in _ENGINE_SELECTION_KEEP}
        if isinstance(sel, dict)
        else None
    )


# Consumer agent projection — allowlist. model/provider dropped.
_AGENT_KEEP = frozenset(
    {
        "id",
        "name",
        "display_name",
        "description",
        "capabilities",
        "skill_count",
        "is_default",
        "scope",
    }
)


# Consumer agent-definition projection — allowlist (ADR-0067). The stored row
# carries provider/routing hints (``model_preference``, ``voice``) and internal
# columns; those are structurally absent here so a definition response can never
# disclose the underlying provider/model/endpoint. A field not listed is dropped.
_DEFINITION_KEEP = frozenset(
    {
        "id",
        "tenant_id",
        "name",
        "version",
        "description",
        "capabilities",
        "reasoning_strategy",
        "token_budget",
        "cost_budget_cents",
        "latency_budget_ms",
        "memory_recall_kinds",
        "memory_recall_limit",
        "active",
        "created_at",
        "updated_at",
        "created_by_user_id",  # attribution — a bare user id, not infra
    }
)


def consumer_status(health: dict) -> dict:
    """Map the honest connector status to a product status with no infra detail."""
    status = _STATUS_TO_PRODUCT.get(health.get("status", ""), "unavailable")
    return {
        "status": status,
        # A product capability, safe to expose; not infra:
        "resume_supported": bool(health.get("resume_supported", False)),
    }


def _project(obj: Any, keep: frozenset) -> Any:
    if not isinstance(obj, dict):
        return obj
    return {k: v for k, v in obj.items() if k in keep}


# Consumer artifact projection — allowlist. Drops the engine-internal
# ``download_ref`` (an ``/api/runtime/v1/...`` path = internal topology) and the
# raw ``run_id``; the product downloads via the gateway path instead.
_ARTIFACT_KEEP = frozenset({"id", "name", "kind", "size", "created_at"})


def _consumer_artifact(a: Any) -> Any:
    return {k: v for k, v in a.items() if k in _ARTIFACT_KEEP} if isinstance(a, dict) else a


def consumer_run(run: dict) -> dict:
    out: dict[Any, Any] = _project(run, _RUN_KEEP)
    if isinstance(out.get("artifacts"), list):
        out["artifacts"] = [_consumer_artifact(a) for a in out["artifacts"]]
    if "engine_selection" in out:
        projected = _consumer_engine_selection(out["engine_selection"])
        if projected:
            out["engine_selection"] = projected
        else:
            out.pop("engine_selection", None)
    return out


def consumer_runs(payload: dict) -> dict:
    runs = payload.get("runs") or []
    return {
        "runs": [consumer_run(r) for r in runs],
        "total": payload.get("total", len(runs)),
        "limit": payload.get("limit"),
        "offset": payload.get("offset"),
    }


def consumer_agent(agent: dict) -> dict:
    return cast("dict[Any, Any]", _project(agent, _AGENT_KEEP))


def consumer_agents(payload: dict) -> dict:
    agents = payload.get("agents") or []
    return {"agents": [consumer_agent(a) for a in agents]}


def consumer_definition(definition: dict) -> dict:
    """Project a stored agent definition to its consumer-safe shape (ADR-0067).

    Drops provider/routing hints (``model_preference``, ``voice``) and any other
    non-allowlisted column so the definition surface stays model-agnostic.
    """
    return cast("dict[Any, Any]", _project(definition, _DEFINITION_KEEP))


def consumer_definitions(definitions: list[dict]) -> dict:
    return {"definitions": [consumer_definition(d) for d in definitions]}


def consumer_event(event: dict) -> dict:
    """Consumer-safe event: kind + timestamp, and ONLY a plain-string payload.

    Raw event payloads are internal task dumps ({tenant, workspace_path,
    provider_override, model_override, branch_name, worker_pid, ...}) — a dict
    payload is dropped entirely so none of that can reach the user. A plain
    string payload (user-facing agent text) is kept as-is.
    """
    p = event.get("payload")
    return {
        "kind": event.get("kind"),
        "created_at": event.get("created_at"),
        "payload": p if isinstance(p, str) else "",
    }


def consumer_events(payload: dict) -> dict:
    events = payload.get("events") or []
    return {
        "events": [consumer_event(e) for e in events],
        "cursor": payload.get("cursor"),
        "terminal": payload.get("terminal"),
        "status": payload.get("status"),  # run status (queued/running/completed) — safe
    }
