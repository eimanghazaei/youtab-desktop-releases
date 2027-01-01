"""Public HTTP surface for the Agent Runtime product (``/v1/agents``).

AR-PROD-01: the gateway is the control plane; the Youtab Agent Runtime engine
owns execution. Discovery, runs, events, logs, artifacts, cancel, and retry are
**delegated to the engine** through :mod:`app.agents.engine_delegate` (which wraps
:class:`AgentRuntimeConnector`) — fail-closed, with no silent in-gateway fallback
(the in-gateway ``runtime.py`` executor is a dev/test adapter only, gated by
:mod:`app.agents.dev_echo_policy`). The gateway still owns product auth,
tenant/user isolation, entitlement, idempotency, audit, and the Agent Workspace
Session<->run association around that delegation.

Preserved control-plane capabilities that are NOT execution: ``POST /register``
(the gateway's own versioned agent-definition store) and
``POST /goal-runs/{id}/cancel`` (the durable goal store) remain first-class here.
"""

from __future__ import annotations

import os
from typing import Any, cast

from app.agents import consumer_view, definitions_service, engine_delegate
from app.agents.goal_store import GoalStoreRefused, request_cancel
from app.agents.registry import register_agent
from app.agents.session_run_store import session_is_owned
from app.auth.dependencies import get_current_user, require_role
from fastapi import APIRouter, Depends, HTTPException, Request, Response

router = APIRouter(prefix="/v1/agents", tags=["agents"])


def _tenant_for(user: dict) -> str:
    return cast(str, user["tenant_id"])


# ---------------------------------------------------------------------------
# Connector status / capabilities
# ---------------------------------------------------------------------------


@router.get("/health")
async def agent_health(user=Depends(get_current_user)) -> dict[str, Any]:
    """Consumer-safe product status: online / connecting / unavailable / not_configured.

    Deliberately carries NO engine/provider/model/version/topology detail
    (Owner disclosure correction). Authenticated (401 without a session), so it
    also confirms the product auth path. Privileged infra detail lives at
    ``/v1/agents/diagnostics``.
    """
    return consumer_view.consumer_status(await engine_delegate.runtime_health(user))


@router.get("/runtime/health")
async def runtime_health(user=Depends(get_current_user)) -> dict[str, Any]:
    """Alias of /health — consumer-safe product status only (no infra detail)."""
    return consumer_view.consumer_status(await engine_delegate.runtime_health(user))


@router.get("/diagnostics")
async def runtime_diagnostics(user=Depends(require_role("super_admin"))) -> dict[str, Any]:
    """PrivilegedRuntimeDiagnostics — full honest runtime status incl. engine +
    contract version. Requires a dedicated server-side privilege; NOT part of the
    ordinary Agent Runtime UI. Never contains credentials."""
    return await engine_delegate.runtime_health(user)


@router.get("/capabilities")
async def capabilities(user=Depends(require_role("super_admin"))) -> dict[str, Any]:
    """Privileged: raw engine capabilities (engine/contract version, backends).
    Not consumer-facing — the product derives user-visible capability from the
    consumer projections instead."""
    return await engine_delegate.capabilities(user)


# ---------------------------------------------------------------------------
# Agent discovery (engine-backed)
# ---------------------------------------------------------------------------


@router.get("/registry")
async def registry(user=Depends(get_current_user)) -> dict[str, Any]:
    """List the runtime agents available to the caller's tenant (consumer view).

    Provider/model are stripped (Owner disclosure correction); the product stays
    model-agnostic internally. Fail-closed if the engine is unavailable."""
    return consumer_view.consumer_agents(await engine_delegate.list_agents(user))


@router.post("/register")
async def register(
    payload: dict[str, Any], user=Depends(require_role("super_admin"))
) -> dict[str, Any]:
    """Register/version an agent definition in the gateway's own store.

    Preserved control-plane capability (not execution). Distinct from engine
    agent discovery above.
    """
    required = ("name", "description", "system_prompt", "capabilities")
    for k in required:
        if k not in payload:
            raise HTTPException(status_code=400, detail=f"missing field: {k}")
    tenant_id = _tenant_for(user)
    try:
        return register_agent(
            tenant_id=tenant_id,
            name=payload["name"],
            description=payload["description"],
            system_prompt=payload["system_prompt"],
            capabilities=list(payload.get("capabilities") or []),
            tool_acl=(None if payload.get("tool_acl") is None else list(payload["tool_acl"])),
            reasoning_strategy=payload.get("reasoning_strategy") or "echo",
            token_budget=int(payload.get("token_budget") or 8000),
            cost_budget_cents=int(payload.get("cost_budget_cents") or 100),
            latency_budget_ms=int(payload.get("latency_budget_ms") or 60_000),
            memory_recall_kinds=list(payload.get("memory_recall_kinds") or []) or None,
            memory_recall_limit=int(payload.get("memory_recall_limit") or 8),
        )
    except definitions_service.DefinitionVersionConflictError:
        # A concurrent create for the same (tenant, name) won the single active
        # slot (uq_agent_definitions_active_name). Deterministic 409, never a 500
        # — mirrors the Definitions CRUD create route.
        raise HTTPException(status_code=409, detail="definition_version_conflict") from None


# ---------------------------------------------------------------------------
# Runs (engine-backed) — create / list / detail / events / logs / artifacts
# ---------------------------------------------------------------------------


@router.post("/run")
async def create_run(
    payload: dict[str, Any], request: Request, user=Depends(get_current_user)
) -> dict[str, Any]:
    """Create + dispatch a real run on the engine. Signed + idempotent + audited.

    An optional ``session_id`` files the run under one of the caller's own
    Agent Workspace Sessions (422 if it is not owned); the gateway records the
    Session<->run link so the Session lists this run after a reload/reopen.
    """
    agent = str(payload.get("agent") or "").strip()
    task = str(payload.get("task") or "").strip()
    if not agent or not task:
        raise HTTPException(
            status_code=422,
            detail={
                "error": {
                    "code": "invalid_request",
                    "message": "both 'agent' and 'task' are required",
                }
            },
        )
    session_id = str(payload.get("session_id") or "").strip() or None
    if session_id is not None and not session_is_owned(
        tenant_id=user["tenant_id"], user_id=user["user_id"], session_id=session_id
    ):
        raise HTTPException(
            status_code=422,
            detail={"error": {"code": "invalid_request", "message": "unknown session"}},
        )
    idem = request.headers.get("Idempotency-Key") or request.headers.get("idempotency-key")
    run = await engine_delegate.create_run(
        user,
        agent=agent,
        task=task,
        idempotency_key=idem,
        goal_mode=bool(payload.get("goal_mode", False)),
        # Deterministic is a NON-PRODUCTION developer/integration control. A
        # consumer request (no dev header) never routes to deterministic, and it
        # is refused outright in production — the request runs the real model.
        deterministic=bool(payload.get("deterministic", False)) and _deterministic_allowed(request),
        skills=_parse_skills(payload.get("skills")),
        attachments=_parse_attachments(payload.get("attachments")),
        session_id=session_id,
        # The product-engine selection: "auto", a profile id ("amour.v03"), or a
        # branded label. Absent -> the run takes the engine default (unchanged).
        engine=(str(payload.get("engine")).strip() if payload.get("engine") is not None else None),
    )
    return consumer_view.consumer_run(run)


def _parse_attachments(raw: Any) -> list[str] | None:
    """Normalise a client-supplied attachment list (file ids from /v1/files)."""
    from app.agents.attachments import MAX_ATTACHMENTS_PER_RUN

    if raw is None:
        return None
    if not isinstance(raw, list):
        raise HTTPException(
            status_code=422,
            detail={
                "error": {
                    "code": "invalid_request",
                    "message": "'attachments' must be a list of file ids",
                }
            },
        )
    ids = [str(x).strip() for x in raw if str(x).strip()]
    if len(ids) > MAX_ATTACHMENTS_PER_RUN:
        raise HTTPException(
            status_code=422,
            detail={
                "error": {
                    "code": "too_many_attachments",
                    "message": (
                        f"At most {MAX_ATTACHMENTS_PER_RUN} attachments may be supplied in one run."
                    ),
                }
            },
        )
    return ids or None


def _deterministic_allowed(request: Request) -> bool:
    """Deterministic integration mode is dev-only and explicitly opted into.

    Never honoured in production; otherwise only when the caller sends the
    explicit developer header. The consumer UI does not expose or send this.
    """
    if os.getenv("APP_ENV", "").strip().lower() in {"prod", "production"}:
        return False
    return request.headers.get("X-Youtab-Dev-Deterministic", "").strip() == "1"


def _parse_skills(raw: Any) -> list[str] | None:
    """Normalise a client-supplied skill selection for a run.

    Accepts a list of skill-name strings (e.g. from the composer's ``/`` skill
    palette). Returns a bounded list of non-empty names, or ``None`` when absent.
    """
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise HTTPException(
            status_code=422,
            detail={
                "error": {
                    "code": "invalid_request",
                    "message": "'skills' must be a list of skill names",
                }
            },
        )
    names = [str(s).strip() for s in raw if str(s).strip()]
    return names[:32] or None


# Product run-status vocabulary the Runs surface may filter by. The gateway
# validates the filter here — default-deny — so an unknown value is refused at
# the control plane rather than forwarded to the engine.
_RUN_STATUS_FILTERS = frozenset(
    {"queued", "running", "blocked", "completed", "cancelled", "failed", "expired"}
)


@router.get("/runs")
async def list_runs(
    user=Depends(get_current_user),
    limit: int = 25,
    offset: int = 0,
    status: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """List the caller's own runs (engine-backed, tenant+user scoped).

    ``session_id`` scopes the list to one owned Agent Workspace Session — this is
    how a reopened Session shows the runs started inside it. Otherwise pagination
    is clamped and an unknown ``status`` filter is refused (422).
    """
    session_id = (session_id or "").strip() or None
    if session_id is not None:
        if not session_is_owned(
            tenant_id=user["tenant_id"], user_id=user["user_id"], session_id=session_id
        ):
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "not_found", "message": "unknown session"}},
            )
        runs = await engine_delegate.list_session_runs(user, session_id, limit=limit)
        return consumer_view.consumer_runs(runs)

    limit = max(1, min(int(limit), 100))
    offset = max(0, int(offset))
    status = (status or "").strip() or None
    if status is not None and status not in _RUN_STATUS_FILTERS:
        raise HTTPException(
            status_code=422,
            detail={
                "error": {
                    "code": "invalid_request",
                    "message": f"unknown status filter: {status!r}",
                }
            },
        )
    runs = await engine_delegate.list_runs(user, limit=limit, offset=offset, status=status)
    return consumer_view.consumer_runs(runs)


@router.get("/runs/{run_id}")
async def get_run(run_id: str, user=Depends(get_current_user)) -> dict[str, Any]:
    """Run detail (consumer view) — provider/model/usage/versions stripped."""
    return consumer_view.consumer_run(await engine_delegate.get_run(user, run_id))


# ---------------------------------------------------------------------------
# Engine selection — the product-engine catalogue (Auto / Eco / Amour / …).
#
# Reuse of the canonical selection authority (Owner §2): the engine (the
# execution authority) states availability; the gateway projects it into a
# provider-free consumer catalogue and layers on Auto and the Owner's ladder.
# No provider/model/endpoint ever crosses to the browser.
# ---------------------------------------------------------------------------


@router.get("/engines")
async def list_engines(user=Depends(get_current_user)) -> dict[str, Any]:
    """The product-engine selector catalogue: Auto plus the available engines.

    Dynamic and provider-free — engines and availability come from the engine's
    own catalogue; the order is the Owner's routing ladder. Disabling an engine
    in the authoritative catalogue changes availability here with no frontend or
    application-code change.
    """
    from app.agents import engine_catalog

    rows = await engine_delegate.engine_catalog_rows(user)
    return engine_catalog.engine_catalog(rows)


@router.get("/engines/health")
async def engines_health(user=Depends(get_current_user)) -> dict[str, Any]:
    """Per-engine availability for the selector — booleans only, no diagnostics."""
    from app.agents import engine_catalog

    rows = await engine_delegate.engine_catalog_rows(user)
    return engine_catalog.engine_health(rows)


@router.get("/runs/{run_id}/events")
async def get_run_events(
    run_id: str, user=Depends(get_current_user), after: int = 0, limit: int = 500
) -> dict[str, Any]:
    """Live event stream (consumer view). Raw internal event payloads (which carry
    tenant/workspace/provider/model internals) are dropped — only kind, timestamp,
    and any plain-string agent text are surfaced."""
    events = await engine_delegate.get_events(user, run_id, after=after, limit=limit)
    return consumer_view.consumer_events(events)


@router.get("/runs/{run_id}/logs")
async def get_run_logs(
    run_id: str, user=Depends(require_role("super_admin")), tail_bytes: int = 65536
) -> dict[str, Any]:
    """PRIVILEGED. Raw engine logs carry provider/model/API-key hints and internal
    paths, so they are diagnostics-only (dedicated server-side privilege), never
    part of the ordinary consumer surface. Ordinary users see the consumer-safe
    event stream + result instead."""
    return await engine_delegate.get_logs(user, run_id, tail_bytes=tail_bytes)


@router.get("/runs/{run_id}/artifacts")
async def get_run_artifacts(run_id: str, user=Depends(get_current_user)) -> dict[str, Any]:
    return await engine_delegate.get_artifacts(user, run_id)


@router.get("/runs/{run_id}/artifacts/{artifact_id}")
async def download_run_artifact(
    run_id: str, artifact_id: str, user=Depends(get_current_user)
) -> Response:
    """Stream one artifact's bytes to the authenticated, run-owning caller."""
    data, content_type, filename = await engine_delegate.get_artifact_content(
        user, run_id, artifact_id
    )
    return Response(
        content=data,
        media_type=content_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post("/runs/{run_id}/cancel")
async def cancel_run(run_id: str, user=Depends(get_current_user)) -> dict[str, Any]:
    # Consumer-projected: the raw engine response carries tenant_id and other
    # internals that must never reach an ordinary user.
    return consumer_view.consumer_run(await engine_delegate.cancel_run(user, run_id))


@router.post("/runs/{run_id}/retry")
async def retry_run(run_id: str, user=Depends(get_current_user)) -> dict[str, Any]:
    return consumer_view.consumer_run(await engine_delegate.retry_run(user, run_id))


# ---------------------------------------------------------------------------
# Tools / skills / sandboxes (engine-backed)
# ---------------------------------------------------------------------------


@router.get("/tools")
async def tools(user=Depends(get_current_user)) -> dict[str, Any]:
    return await engine_delegate.list_tools(user)


@router.get("/skills")
async def skills(user=Depends(get_current_user)) -> dict[str, Any]:
    return await engine_delegate.list_skills(user)


@router.get("/sandboxes")
async def sandboxes(user=Depends(get_current_user)) -> dict[str, Any]:
    return await engine_delegate.list_sandboxes(user)


# ---------------------------------------------------------------------------
# Preserved: durable goal store cancel (in-gateway control-plane capability)
# ---------------------------------------------------------------------------


@router.post("/goal-runs/{run_id}/cancel")
async def cancel_goal_run(run_id: str, user=Depends(get_current_user)) -> dict[str, str]:
    """Revoke the authenticated principal's durable goal execution (goal store)."""
    try:
        status = request_cancel(
            run_id=run_id,
            tenant_id=user["tenant_id"],
            user_id=user["user_id"],
            requested_by_user_id=user["user_id"],
        )
    except GoalStoreRefused:
        raise HTTPException(status_code=404, detail="run_not_found") from None
    return {"run_id": run_id, "status": status}
