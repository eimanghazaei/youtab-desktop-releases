"""Engine-delegating handlers for /v1/agents (AR-PROD-01, Milestone 2).

The youtab-ai-os gateway is the product **control plane**; the Youtab Agent
Runtime engine owns **execution**. These handlers enforce the control-plane
concerns — product authentication (the caller already passed ``get_current_user``),
tenant/user isolation, entitlement, idempotency, and audit events — then delegate
the actual run to the engine through :class:`AgentRuntimeConnector`.

Fail-closed, by design (Owner architecture correction): when the engine is not
configured, unavailable, or version-incompatible, the product returns an honest
``NOT_CONFIGURED`` / ``RUNTIME_UNAVAILABLE`` / ``VERSION_MISMATCH`` state. It NEVER
silently executes through the old in-gateway echo runtime. The echo runtime is a
non-production test adapter only (see ``dev_echo_policy``); it is never reached by
automatic fallback.

The engine is the source of truth for run data (status, events, result, logs,
artifacts, history); the gateway keeps the audit trail and the idempotency map.
Stable public error contract: every failure surfaces as
``{"error": {"code": "<STABLE_CODE>", "message": "..."}}`` with a mapped HTTP status.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from app.agents import idempotency
from app.agents.runtime_connector import (
    AgentRuntimeConnector,
    AgentRuntimeError,
    get_runtime_connector,
)
from app.logging.audit import write_audit_log
from fastapi import HTTPException

_log = logging.getLogger("app.agents.engine_delegate")
_ATTACHMENT_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="agent-attachments")
_ATTACHMENT_SLOTS = threading.BoundedSemaphore(8)


async def _resolve_attachments_bounded(
    resolver: Callable[..., tuple[str, list[dict]]], **kwargs: Any
) -> tuple[str, list[dict]]:
    """Keep attachment work off the shared executor with bounded admission."""
    if not _ATTACHMENT_SLOTS.acquire(blocking=False):
        raise HTTPException(
            status_code=503,
            detail={
                "error": {
                    "code": "ATTACHMENT_CAPACITY_BUSY",
                    "message": "Attachment processing is busy. Retry shortly.",
                }
            },
        )
    try:
        future = _ATTACHMENT_POOL.submit(resolver, **kwargs)
    except BaseException:
        _ATTACHMENT_SLOTS.release()
        raise
    # Release only when the underlying worker stops, even if the HTTP request
    # is cancelled while MinerU is still finishing its bounded call.
    future.add_done_callback(lambda _: _ATTACHMENT_SLOTS.release())
    wrapped = asyncio.wrap_future(future)
    try:
        return await asyncio.shield(wrapped)
    except asyncio.CancelledError:
        # The caller may release its idempotency reservation on cancellation.
        # First wait for this worker to stop so a retry cannot overlap its OCR.
        while not wrapped.done():
            try:
                await asyncio.shield(wrapped)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        raise


def _managed_scope(user: dict):
    """Select a single active business workspace and re-authorize every call."""
    from sqlalchemy import select
    from app.auth.dependencies import require_active_account_session
    from app.db.database import SessionLocal
    from app.office.authorization import resolve_business_read_scope
    from app.office.errors import WorkspaceAccessDeniedError
    from app.office.models import WorkspaceMembershipRecord as Member, WorkspaceRecord as Space

    with SessionLocal() as db:
        require_active_account_session(db, user=user)
        locator = user.get("workspace_id")
        if not locator:
            ids = db.scalars(select(Space.id).join(
                Member, (Member.workspace_id == Space.id) & (Member.tenant_id == Space.tenant_id)
            ).where(
                Space.tenant_id == user["tenant_id"], Space.organization_id == user["tenant_id"],
                Space.state == "active", Space.business_read_enabled.is_(True),
                Member.user_id == user["user_id"], Member.state == "active",
            ).limit(2)).all()
            if len(ids) != 1:
                raise HTTPException(403, detail="managed_workspace_required")
            locator = ids[0]
        try:
            scope = resolve_business_read_scope(
                db, principal_user_id=user["user_id"], workspace_locator=locator,
            )
        except WorkspaceAccessDeniedError:
            raise HTTPException(403, detail="managed_workspace_denied") from None
        if scope.tenant_id != user["tenant_id"] or scope.workspace_id != locator:
            raise HTTPException(403, detail="managed_workspace_mismatch")
        return scope


def _identity(user: dict) -> dict[str, Any]:
    """Gateway-verified identity forwarded to the engine (never browser-supplied)."""
    from app.agents.runtime_connector import managed_transport_enabled
    return {
        "tenant_id": user["tenant_id"],
        "user_id": user["user_id"],
        "roles": [user["role"]] if user.get("role") else [],
        "correlation_id": None,
        **({"scope": _managed_scope(user)} if managed_transport_enabled() else {}),
    }


def _require_connector() -> AgentRuntimeConnector:
    conn = get_runtime_connector()
    if conn is None:
        # Fail closed — never fall back to an in-gateway executor.
        raise HTTPException(
            status_code=503,
            detail={
                "error": {
                    "code": "NOT_CONFIGURED",
                    "message": "The Agent Runtime engine is not configured for this deployment.",
                }
            },
        )
    return conn


def _public_error(err: AgentRuntimeError) -> HTTPException:
    """Translate a connector error into the stable public error contract."""
    return HTTPException(
        status_code=err.http_status,
        detail={"error": {"code": err.code, "message": err.message}},
    )


def _audit(event: str, user: dict, details: dict) -> None:
    """Best-effort control-plane audit event (never breaks a real run)."""
    try:
        write_audit_log(
            event,
            user.get("user_id", ""),
            {"tenant_id": user.get("tenant_id"), **details},
        )
    except Exception as exc:
        _log.warning("agent audit write failed for %s: %s", event, exc)


# ---------------------------------------------------------------------------
# Read handlers
# ---------------------------------------------------------------------------


async def runtime_health(user: dict) -> dict:
    """Honest connector status — never raises; reports the real state.

    Statuses: CONNECTED / NOT_CONFIGURED / RUNTIME_UNAVAILABLE / VERSION_MISMATCH.
    """
    conn = get_runtime_connector()
    if conn is None:
        return {"status": "NOT_CONFIGURED", "engine_version": None, "contract_version": None}
    ident = _identity(user)
    try:
        caps = await conn.handshake(
            **{key: value for key, value in ident.items() if key != "correlation_id"}
        )
        return {
            "status": "CONNECTED",
            "engine_version": caps.get("engine_version"),
            "contract_version": caps.get("contract_version"),
            "resume_supported": bool(caps.get("resume_supported", False)),
            "logs_supported": bool(caps.get("logs_supported", False)),
            "supported": caps.get("supported", []),
            "sandbox_backends": caps.get("sandbox_backends", []),
        }
    except AgentRuntimeError as err:
        if err.code == "runtime_incompatible":
            return {
                "status": "VERSION_MISMATCH",
                "detail": err.message,
                "engine_version": None,
                "contract_version": None,
            }
        return {
            "status": "RUNTIME_UNAVAILABLE",
            "detail": err.code,
            "engine_version": None,
            "contract_version": None,
        }


async def capabilities(user: dict) -> dict:
    conn = _require_connector()
    ident = _identity(user)
    try:
        return await conn.handshake(
            **{key: value for key, value in ident.items() if key != "correlation_id"}
        )
    except AgentRuntimeError as err:
        raise _public_error(err) from err


async def list_agents(user: dict) -> dict:
    conn = _require_connector()
    try:
        return await conn.list_agents(**_identity(user))
    except AgentRuntimeError as err:
        raise _public_error(err) from err


async def engine_catalog_rows(user: dict) -> list[dict]:
    """The engine's branded product-engine catalogue rows, or [] when unavailable.

    The engine owns availability (it holds the provider bindings/credentials), so
    this is the authoritative source for which product engine can serve a run.
    Returns an empty list — an honest "nothing offerable" — when the engine is
    not configured or unreachable, never a fabricated catalogue.
    """
    conn = get_runtime_connector()
    if conn is None:
        return []
    try:
        data = await conn.list_engine_catalog(**_identity(user))
    except AgentRuntimeError:
        return []
    rows = data.get("engines") if isinstance(data, dict) else None
    return rows if isinstance(rows, list) else []


async def list_runs(
    user: dict, *, limit: int = 25, offset: int = 0, status: str | None = None
) -> dict:
    conn = _require_connector()
    try:
        return await conn.list_runs(**_identity(user), limit=limit, offset=offset, status=status)
    except AgentRuntimeError as err:
        raise _public_error(err) from err


async def get_run(user: dict, run_id: str) -> dict:
    conn = _require_connector()
    try:
        return await conn.get_run(run_id, **_identity(user))
    except AgentRuntimeError as err:
        raise _public_error(err) from err


async def list_session_runs(user: dict, session_id: str, *, limit: int = 50) -> dict:
    """The runs started inside one Session, newest first (engine-backed).

    Resolves the gateway's owner-scoped Session<->run mapping, then fetches each
    run's current state from the engine. Only an authoritative not-found or
    tombstone is omitted. Auth, timeout, compatibility and availability errors
    abort the response through the normal public error contract: returning the
    rows fetched before such an error would be an incomplete fake success.
    """
    from app.agents.session_run_store import run_ids_for_session

    conn = _require_connector()
    ids = run_ids_for_session(
        tenant_id=user["tenant_id"], user_id=user["user_id"], session_id=session_id
    )[: max(1, min(int(limit), 200))]
    runs: list[dict] = []
    for rid in ids:
        try:
            run = await conn.get_run(rid, **_identity(user))
        except AgentRuntimeError as err:
            if err.code in {"run_not_found", "run_tombstoned"}:
                continue
            raise _public_error(err) from err
        if str(run.get("status") or "").lower() == "tombstoned":
            continue
        runs.append(run)
    return {"runs": runs, "total": len(runs)}


async def get_events(user: dict, run_id: str, *, after: int = 0, limit: int = 500) -> dict:
    conn = _require_connector()
    try:
        return await conn.get_events(run_id, **_identity(user), after=after, limit=limit)
    except AgentRuntimeError as err:
        raise _public_error(err) from err


async def get_logs(user: dict, run_id: str, *, tail_bytes: int = 65536) -> dict:
    conn = _require_connector()
    try:
        return await conn.get_logs(run_id, **_identity(user), tail_bytes=tail_bytes)
    except AgentRuntimeError as err:
        raise _public_error(err) from err


async def get_artifacts(user: dict, run_id: str) -> dict:
    conn = _require_connector()
    try:
        return await conn.get_artifacts(run_id, **_identity(user))
    except AgentRuntimeError as err:
        raise _public_error(err) from err


async def get_artifact_content(user: dict, run_id: str, artifact_id: str):
    """Return (data, content_type, filename) for one artifact, or raise public error."""
    conn = _require_connector()
    try:
        return await conn.get_artifact_content(run_id, artifact_id, **_identity(user))
    except AgentRuntimeError as err:
        raise _public_error(err) from err


async def list_tools(user: dict) -> dict:
    conn = _require_connector()
    try:
        return await conn.list_tools(**_identity(user))
    except AgentRuntimeError as err:
        raise _public_error(err) from err


async def list_skills(user: dict) -> dict:
    conn = _require_connector()
    try:
        return await conn.list_skills(**_identity(user))
    except AgentRuntimeError as err:
        raise _public_error(err) from err


async def list_sandboxes(user: dict) -> dict:
    conn = _require_connector()
    try:
        return await conn.list_sandboxes(**_identity(user))
    except AgentRuntimeError as err:
        raise _public_error(err) from err


# ---------------------------------------------------------------------------
# Mutation handlers (control-plane: entitlement + idempotency + audit)
# ---------------------------------------------------------------------------


def _check_run_entitlement(user: dict) -> None:
    """Control-plane entitlement gate for running an agent.

    ``get_current_user`` already proved the caller is authenticated, active, and
    unlocked, and carries a tenant. Suspended/less-privileged roles can be
    refused here as the product grows entitlements; this is the single seam for
    that policy so it is never scattered across handlers.
    """
    role = (user.get("role") or "").lower()
    if role in {"suspended", "disabled", "revoked"}:
        raise HTTPException(
            status_code=403,
            detail={
                "error": {
                    "code": "ENTITLEMENT_DENIED",
                    "message": "This account is not entitled to run agents.",
                }
            },
        )


def _attachments_have_image(attachment_meta: list[dict]) -> bool:
    """True when any resolved attachment is an image — routes to a vision engine.

    Best-effort from the attachment metadata; unknown types are treated as
    non-image (text), which is the safe default for M1's text composer.
    """
    for meta in attachment_meta or []:
        blob = f"{meta.get('content_type', '')} {meta.get('kind', '')}".lower()
        if "image" in blob:
            return True
    return False


# An idempotent replay returns the run that ALREADY exists instead of creating
# one. A caller that cannot tell the difference will treat an adopted run as its
# own — and a streaming caller that cancels on exit would then cancel a run
# another, still-active turn is depending on. The marker is private and is
# dropped by ``consumer_run``'s allowlist before any API response, so it is
# visible to in-process callers only.
IDEMPOTENT_REPLAY_KEY = "_youtab_idempotent_replay"


def _mark_idempotent_replay(run: dict) -> dict:
    if isinstance(run, dict):
        run[IDEMPOTENT_REPLAY_KEY] = True
    return run


async def create_run(
    user: dict,
    *,
    agent: str,
    task: str,
    idempotency_key: str | None = None,
    goal_mode: bool = False,
    deterministic: bool = False,
    skills: list[str] | None = None,
    attachments: list[str] | None = None,
    session_id: str | None = None,
    engine: str | None = None,
    max_runtime_seconds: int | None = None,
) -> dict:
    conn = _require_connector()
    _check_run_entitlement(user)
    tenant_id = user["tenant_id"]
    from app.agents.runtime_connector import managed_transport_enabled
    original_scope = _managed_scope(user) if managed_transport_enabled() else None
    if original_scope is not None:
        if skills or deterministic or goal_mode:
            raise HTTPException(422, detail="managed_read_scope_required")
        engine = engine or "auto"
    if original_scope is not None:
        from app.auth.tokens import MANAGED_READ_OPERATIONS
        from app.youtab_chat.schemas import StructuredBusinessRead, is_public_price_objective

        if is_public_price_objective(task):
            if attachments or engine != "eco.v01":
                raise HTTPException(422, detail="public_web_requires_isolated_local_run")
        else:
            read = StructuredBusinessRead.from_text(task)
            if (read is None or read.operation_id not in MANAGED_READ_OPERATIONS
                    or read.workspace_id != original_scope.workspace_id or attachments):
                raise HTTPException(422, detail="managed_financial_read_required")
    requested_task = task

    # Idempotency (control-plane map) must precede attachment resolution: a
    # replay returns the prior run without repeating network-bound OCR. The
    # engine ALSO dedups on the same key if a new request reaches it.
    if idempotency_key:
        principal_idempotency_key = idempotency.principal_key(
            tenant_id=tenant_id, user_id=user["user_id"], key=idempotency_key
        )
        request_digest = idempotency.request_digest(
            agent=agent,
            task=requested_task,
            session_id=session_id,
            attachments=attachments,
            engine=engine,
            goal_mode=goal_mode,
            deterministic=deterministic,
            skills=skills,
        )
        try:
            lookup = idempotency.lookup_request(
                tenant_id=tenant_id,
                user_id=user["user_id"],
                key=idempotency_key,
                digest=request_digest,
            )
        except Exception as exc:
            _log.warning("idempotency lookup failed: %s", exc)
            raise HTTPException(
                status_code=503,
                detail={
                    "error": {
                        "code": "IDEMPOTENCY_STATE_UNKNOWN",
                        "message": "The prior execution state could not be determined safely.",
                    }
                },
            ) from exc
        if lookup.status is idempotency.LookupStatus.MATCH:
            assert lookup.run_id is not None
            try:
                return _mark_idempotent_replay(await conn.get_run(lookup.run_id, **_identity(user)))
            except AgentRuntimeError as err:
                raise HTTPException(
                    status_code=503,
                    detail={
                        "error": {
                            "code": "IDEMPOTENCY_REPLAY_UNKNOWN",
                            "message": "The original run exists, but its current state is unavailable.",
                        }
                    },
                ) from err
        if lookup.status is idempotency.LookupStatus.MISMATCH:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": {
                        "code": "IDEMPOTENCY_REQUEST_MISMATCH",
                        "message": "This Idempotency-Key is bound to a different request.",
                    }
                },
            )
        if lookup.status in {
            idempotency.LookupStatus.UNKNOWN_LEGACY,
            idempotency.LookupStatus.EXPIRED,
        }:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": {
                        "code": "IDEMPOTENCY_STATE_UNRECONCILED",
                        "message": "This Idempotency-Key cannot be safely reused yet.",
                    }
                },
            )
    else:
        principal_idempotency_key = None
        request_digest = None

    reservation_token: str | None = None
    if idempotency_key:
        assert request_digest is not None
        try:
            reservation = idempotency.reserve_request(
                tenant_id=tenant_id,
                user_id=user["user_id"],
                key=idempotency_key,
                digest=request_digest,
            )
        except Exception as exc:
            _log.warning("idempotency reservation failed: %s", exc)
            raise HTTPException(
                status_code=503,
                detail={
                    "error": {
                        "code": "IDEMPOTENCY_RESERVATION_UNKNOWN",
                        "message": "Execution authority could not be reserved safely.",
                    }
                },
            ) from exc
        if reservation.status is idempotency.LookupStatus.MATCH:
            assert reservation.run_id is not None
            try:
                return _mark_idempotent_replay(
                    await conn.get_run(reservation.run_id, **_identity(user))
                )
            except AgentRuntimeError as err:
                raise HTTPException(
                    status_code=503,
                    detail={
                        "error": {
                            "code": "IDEMPOTENCY_REPLAY_UNKNOWN",
                            "message": "The original run exists, but its current state is unavailable.",
                        }
                    },
                ) from err
        if reservation.status is idempotency.LookupStatus.MISMATCH:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": {
                        "code": "IDEMPOTENCY_REQUEST_MISMATCH",
                        "message": "This Idempotency-Key is bound to a different request.",
                    }
                },
            )
        if reservation.status is idempotency.LookupStatus.PENDING:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": {
                        "code": "IDEMPOTENCY_REQUEST_PENDING",
                        "message": "This request has durable pending execution state.",
                        "effect_state": "pending_reconciliation",
                    }
                },
            )
        if reservation.status is not idempotency.LookupStatus.RESERVED:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": {
                        "code": "IDEMPOTENCY_STATE_UNRECONCILED",
                        "message": "This Idempotency-Key cannot be executed safely.",
                    }
                },
            )
        assert reservation.reservation_token is not None
        reservation_token = reservation.reservation_token

    try:
        # Attachments become REAL agent input: the authorized files' extracted content
        # is injected into the task the engine (and thus the agent) receives. Only the
        # caller's own files are used (A01); internal paths are never surfaced.
        attachment_meta: list[dict] = []
        if attachments:
            try:
                from app.agents.attachments import (
                    AttachmentResolutionError,
                    resolve_attachment_context,
                )

                # Resolution does blocking network I/O (MinerU OCR for images /
                # scanned PDFs), so run it off the event loop; otherwise one slow
                # attachment set would stall the worker for every tenant.
                suffix, attachment_meta = await _resolve_attachments_bounded(
                    resolve_attachment_context,
                    tenant_id=tenant_id,
                    user_id=user["user_id"],
                    file_ids=attachments,
                )
                if suffix:
                    task = task + suffix
            except AttachmentResolutionError as exc:
                raise HTTPException(
                    status_code=exc.http_status,
                    detail={"error": {"code": exc.code, "message": exc.message}},
                ) from exc
            except HTTPException:
                raise
            except Exception as exc:
                _log.warning("attachment resolution unexpectedly failed: %s", exc)
                raise HTTPException(
                    status_code=503,
                    detail={
                        "error": {
                            "code": "ATTACHMENT_RESOLUTION_UNAVAILABLE",
                            "message": "Requested attachment evidence could not be resolved.",
                        }
                    },
                ) from exc

        # Resolve the PRODUCT ENGINE selection server-side (Owner §2). A selection is
        # resolved only when the client sent an ``engine`` field (Auto or a pinned
        # engine); absent, the run takes the engine's own default and the working
        # default path is unchanged. The gateway forwards a resolved profile id — a
        # provider-free product identity — never a raw provider/model.
        resolved = None
        forward_engine: str | None = None
        # For Auto: the ordered (label, engine_id) rungs the catalogue reports
        # available. Catalogue availability is only a reachability/credential
        # probe, so a rung can still be rejected at create-run (e.g. ECO with no
        # model tag); the dispatch loop below walks these in order instead of
        # failing the whole Auto run. Empty for a manual pin or an absent engine.
        auto_candidates: list[tuple[str, str]] = []
        # The full Auto ladder's PRIMARY rung (ECO), used to mark fallback truthfully:
        # a served rung is a fallback iff it is not this primary — measured against
        # the whole ladder, never the filtered available candidates (a lone Amour
        # is still a fallback when ECO is simply unavailable).
        auto_primary_label: str | None = None
        if engine is not None:
            from app.agents import engine_selection

            rows = await engine_catalog_rows(user)
            # Fixed agent Auto chain: ECO first, then Amour (Owner decision).
            # Derived by role from the catalogue — Alpha and any other profile
            # are never in the automatic fallback chain.
            auto_ladder = engine_selection.agent_auto_ladder(rows)
            try:
                resolved = engine_selection.resolve_engine_selection(
                    requested_engine=engine,
                    engines=rows,
                    ladder=auto_ladder,
                    prompt=task,
                    has_image=_attachments_have_image(attachment_meta),
                )
            except engine_selection.EngineSelectionError as err:
                raise HTTPException(
                    status_code=422,
                    detail={"error": {"code": "invalid_request", "message": str(err)}},
                ) from err
            if not resolved.available:
                # FAIL CLOSED (Owner §1 correction). Whether the client pinned an
                # engine or asked for Auto, if the authoritative catalogue offers no
                # eligible+available engine we refuse the run honestly. We never take
                # an unspecified engine default and never answer a pinned selection
                # from a different engine under the chosen label.
                if resolved.selection_mode == "manual":
                    message = f"The selected engine ({resolved.selected_engine}) is unavailable."
                else:
                    message = "No eligible engine is currently available to serve this request."
                _audit(
                    "agent_run_engine_unavailable",
                    user,
                    {"engine": resolved.selected_engine, "mode": resolved.selection_mode},
                )
                raise HTTPException(
                    status_code=409,
                    detail={"error": {"code": "engine_unavailable", "message": message}},
                )
            forward_engine = resolved.engine_id
            if resolved.selection_mode == engine_selection.SELECTION_AUTO:
                auto_candidates = engine_selection.agent_auto_candidates(rows)
                auto_primary_label = auto_ladder[0] if auto_ladder else None
                if not auto_candidates:
                    # The resolver marked a rung available but it (and every
                    # available rung) carries no usable engine_id, so there is
                    # nothing to dispatch. FAIL CLOSED here — inside the
                    # reservation-release wrapper — rather than letting the
                    # dispatch fall to a single attempt with engine=None, which
                    # would run the engine's hidden default under an id-less
                    # label. (The nothing-available case is the 409 above; this
                    # is the available-but-id-less case.)
                    _audit(
                        "agent_run_engine_unavailable",
                        user,
                        {"engine": resolved.selected_engine, "mode": "auto"},
                    )
                    raise HTTPException(
                        status_code=409,
                        detail={
                            "error": {
                                "code": "engine_unavailable",
                                "message": (
                                    "No eligible engine is currently available to serve this request."
                                ),
                            }
                        },
                    )

    except BaseException:
        # No runtime call was attempted: the reservation can be retried safely.
        if reservation_token is not None:
            assert idempotency_key is not None and request_digest is not None
            try:
                idempotency.release_request(
                    tenant_id=tenant_id,
                    user_id=user["user_id"],
                    key=idempotency_key,
                    digest=request_digest,
                    reservation_token=reservation_token,
                )
            except Exception as exc:
                _log.warning("idempotency pre-dispatch release failed: %s", exc)
        raise

    from app.agents import engine_selection as _es

    # Ordered dispatch plan. A manual pin or an absent engine is exactly one
    # attempt. Auto with available rungs tries each in order (ECO, then Amour):
    # the catalogue only probes reachability/credentials, so a rung can still be
    # rejected at create-run for an engine-SELECTION reason (its model tag is
    # unset, it is unknown, or it is unbound — never the task). We then walk to
    # the next rung instead of failing the whole Auto run. This preserves the
    # Owner's ECO-first ladder without hard-coding any single engine: whichever
    # rung the deployment can actually serve wins, and OCR/attachment context
    # (already injected into ``task`` above) rides whichever engine runs.
    if auto_candidates:
        # fallback_used is measured against the FULL ladder's primary (ECO), not
        # this rung's position in the filtered candidate list: a lone Amour (ECO
        # unavailable) is still a fallback, and must not claim to be ECO primary.
        dispatch_plan: list[tuple[str | None, _es.ResolvedEngineSelection | None]] = [
            (
                eid,
                _es.resolved_for_auto_rung(
                    label=lbl, engine_id=eid, fallback_used=(lbl != auto_primary_label)
                ),
            )
            for lbl, eid in auto_candidates
        ]
    else:
        dispatch_plan = [(forward_engine, resolved)]

    run = None
    for _i, (_cand_engine, _cand_resolved) in enumerate(dispatch_plan):
        # A rung rejected for its selection never created a task at the engine
        # (the engine validates the branded selection before create_task), so a
        # per-attempt idempotency key on the fall-through cannot double-create;
        # the first attempt keeps the caller's exact key so the common
        # success-on-first-rung path is unchanged.
        _attempt_key = (
            principal_idempotency_key
            if (_i == 0 or not principal_idempotency_key)
            else f"{principal_idempotency_key}.auto{_i}"
        )
        try:
            identity = _identity(user)
            if identity.get("scope") != original_scope:
                raise HTTPException(403, detail="managed_workspace_changed")
            handoff = {}
            if original_scope is not None:
                from app.youtab_chat.deps import ConversationRepoFactory

                thread = await ConversationRepoFactory().create_thread(
                    tenant_id=tenant_id, owner_user_id=user["user_id"],
                    title="Simorgh financial review", thread_id=None,
                )
                handoff = {"account_session_id": user["session_id"], "account_thread_id": thread.thread_id}
            run = await conn.create_run(
                **identity,
                **handoff,
                agent=agent,
                task=task,
                idempotency_key=_attempt_key,
                goal_mode=goal_mode,
                deterministic=deterministic,
                skills=skills,
                engine=_cand_engine,
                # The run's own ceiling. Without it the engine leaves
                # max_runtime_seconds as None and enforce_max_runtime() has
                # nothing to enforce, so a run can execute indefinitely and the
                # only brake is the caller cancelling it.
                max_runtime_seconds=max_runtime_seconds,
            )
            resolved = _cand_resolved  # the rung that actually served the run
            break
        except AgentRuntimeError as err:
            if err.code == "engine_selection_unavailable" and _i + 1 < len(dispatch_plan):
                _audit(
                    "agent_run_engine_rung_skipped",
                    user,
                    {"agent": agent, "engine": _cand_engine, "code": err.code},
                )
                continue
            _audit("agent_run_rejected", user, {"agent": agent, "code": err.code})
            raise _public_error(err) from err
    assert run is not None

    run_id_value = run.get("run_id")
    if not isinstance(run_id_value, str) or not run_id_value.strip():
        # A 2xx transport response is not proof that the runtime supplied the
        # durable identity required for reconciliation. The effect may have
        # been accepted, so preserve any reservation as PENDING and report an
        # explicit ambiguous outcome instead of fabricating creation success.
        raise HTTPException(
            status_code=502,
            detail={
                "error": {
                    "code": "RUNTIME_CONTRACT_INVALID",
                    "message": "Runtime accepted the request but returned no valid run identity.",
                    "effect_state": "partial_unknown",
                    "reconciliation_state": (
                        "pending_idempotency_reservation"
                        if reservation_token is not None
                        else "runtime_state_unknown"
                    ),
                }
            },
        )
    run_id = run_id_value.strip()
    run["run_id"] = run_id
    if resolved is not None:
        # Attach the gateway's resolved decision to the create response so the UI
        # shows the selected engine + fallback immediately; run detail on reopen
        # comes from the engine's own recorded selection.
        from app.agents.engine_selection import consumer_engine_selection

        run["engine_selection"] = consumer_engine_selection(resolved)
        # §2.6: the routing reason is recorded internally (audit), not shown.
        _audit(
            "agent_run_engine_selected",
            user,
            {
                "run_id": run_id,
                "engine": resolved.selected_engine,
                "mode": resolved.selection_mode,
                "routing_reason": resolved.routing_reason,
                "fallback_used": resolved.fallback_used,
            },
        )
    if idempotency_key and run_id:
        assert request_digest is not None
        assert reservation_token is not None
        try:
            durable = idempotency.finalize_request(
                tenant_id=tenant_id,
                user_id=user["user_id"],
                key=idempotency_key,
                digest=request_digest,
                reservation_token=reservation_token,
                run_id=run_id,
            )
        except Exception as exc:
            _log.warning("idempotency record failed: %s", exc)
            raise HTTPException(
                status_code=503,
                detail={
                    "error": {
                        "code": "IDEMPOTENCY_COMMIT_UNKNOWN",
                        "message": "Run created; durable idempotency state is not confirmed.",
                        "effect_state": "partial_unknown",
                        "run_id": run_id,
                    }
                },
            ) from exc
        if durable.status is not idempotency.LookupStatus.MATCH or durable.run_id != run_id:
            # Two callers may both pass the initial lookup before either engine
            # effect completes.  The durable row decides the canonical replay,
            # but this request also created a real second run.  Never hide that
            # ambiguous effect behind a fabricated idempotent success.
            raise HTTPException(
                status_code=409,
                detail={
                    "error": {
                        "code": "IDEMPOTENCY_RACE_CONFLICT",
                        "message": "A concurrent request established a different canonical run.",
                        "effect_state": "partial_unknown",
                        "run_id": run_id,
                    }
                },
            )
    # Link the engine run to the Agent Workspace Session it was started in, so
    # the Session can list its runs after a reload/reopen. The session was already
    # validated as owned by the caller in the route; recording is authoritative.
    if session_id and run_id:
        from app.agents.session_run_store import link_run

        link_run(tenant_id=tenant_id, user_id=user["user_id"], session_id=session_id, run_id=run_id)
    _audit(
        "agent_run_created",
        user,
        {
            "agent": agent,
            "run_id": run_id,
            "attachments": [a["file_id"] for a in attachment_meta],
        },
    )
    return run


async def cancel_run(user: dict, run_id: str) -> dict:
    conn = _require_connector()
    try:
        result = await conn.cancel_run(run_id, **_identity(user))
    except AgentRuntimeError as err:
        raise _public_error(err) from err
    _audit("agent_run_cancelled", user, {"run_id": run_id})
    return result


async def retry_run(user: dict, run_id: str) -> dict:
    conn = _require_connector()
    _check_run_entitlement(user)
    try:
        result = await conn.retry_run(run_id, **_identity(user))
    except AgentRuntimeError as err:
        raise _public_error(err) from err
    _audit("agent_run_retried", user, {"run_id": run_id, "new_run_id": result.get("run_id")})
    return result
