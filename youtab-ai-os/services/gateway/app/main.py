import asyncio
import logging
import os
import secrets
from typing import cast

from app.admin.engines_routes import (
    brain_router as engines_brain_router,
)
from app.admin.engines_routes import (
    cognition_router as engines_cognition_router,
)
from app.admin.engines_routes import (
    profiles_router as engines_profiles_router,
)
from app.admin.engines_routes import (
    public_router as engines_public_router,
)
from app.admin.engines_routes import (
    router as engines_router,
)
from app.admin.engines_routes import (
    routing_router as engines_routing_router,
)
from app.admin.engines_routes import (
    selection_router as engines_selection_router,
)
from app.admin.engines_routes import (
    superadmin_engines_router,
)
from app.admin.routes import router as admin_router
from app.agent_call_wallet.routes import owner_router as agent_call_owner_router
from app.agent_call_wallet.routes import router as agent_call_wallet_router
from app.agent_call_wallet.tariff import TariffNotConfigured
from app.agents.definition_routes import router as agent_definitions_router
from app.agents.project_routes import router as projects_router
from app.agents.routes import router as agents_router
from app.agents.session_routes import router as sessions_router
from app.apikeys.dependencies import require_api_key
from app.apikeys.permissions import require_scope
from app.apikeys.routes import router as apikey_router
from app.auth.dependencies import get_current_user, require_role
from app.auth.routes import router as auth_router
from app.billing.routes import router as billing_router
from app.core.memory import MemoryEngine
from app.core.problems import http_exception_handler as problem_http_handler
from app.core.problems import raise_problem

# WP-06/youtab_chat table registration: these model modules are otherwise
# imported only via routers mounted *after* the create_all block below, so
# without these side-effect imports their tables are absent from
# ``Base.metadata`` at create-time and silently skipped (mirrors the
# ``mfa_recovery_models`` import above). Harmless in production, which owns
# schema via Alembic and never calls create_all.
from app.db import cognitive_models as _cognitive_models  # noqa: F401
from app.db.database import SessionLocal, engine
from app.db.mfa_recovery_models import MfaRecoveryRequest  # noqa: F401
from app.db.models import Base
from app.email.routes import router as email_router
from app.files.routes import router as files_router
from app.i18n.routes import router as i18n_router
from app.inference.routes import router as inference_router
from app.inference.usage_gate import governed_chat
from app.learning.routes import router as learning_router
from app.learning_authority.resource_security import LearningRequestBodyLimitMiddleware
from app.learning_authority.routes import router as learning_authority_router
from app.logging.audit import write_audit_log
from app.memory.http_authority import require_private_memory_workspace_http
from app.memory.resource_security import MemoryRequestBodyLimitMiddleware
from app.memory.routes import router as memory_router
from app.model_registry.routes import router as model_registry_router
from app.monitoring.metrics import metrics_response
from app.monitoring.middleware import MetricsMiddleware
from app.observability.logger import write_log
from app.observability.tracing_middleware import RequestTracingMiddleware
from app.office.enums import WorkspaceCapability
from app.office.routes import router as office_router
from app.orgs.routes import router as orgs_router
from app.provider_orchestrator.routes import router as provider_orchestrator_router
from app.rag.ingest import ingest_document
from app.releases.routes import router as releases_router
from app.security.effect_kill_switch import EffectKillSwitchRefused
from app.security.kill_switch_middleware import KillSwitchMiddleware
from app.security.middleware import SecurityHeadersMiddleware
from app.security.rate_limit_middleware import RateLimitMiddleware
from app.streaming.routes import router as streaming_router
from app.subscriptions.worker import process_renewals
from app.support.routes import owner_router as owner_support_router
from app.support.routes import router as support_router
from app.training.routes import router as training_router
from app.usage.contracts import UsageRefused
from app.youtab_chat.usage_gate import raise_usage_problem
from app.usage.payment_routes import router as simorgh_payment_router
from app.usage.routes import router as usage_router
from app.userpanel.routes import router as user_router
from app.voice.memory_grant_routes import router as voice_memory_grant_router
from app.voice.routes import router as voice_router
from app.voice.webhooks import router as voice_webhooks_router
from app.workers.call_scheduler import process_calls
from app.youtab_chat import orm as _youtab_chat_orm  # noqa: F401
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ExceptionHandler

# Schema is owned by Alembic (see ``services/gateway/alembic``). Calling
# ``Base.metadata.create_all`` at boot races migrations: SQLAlchemy creates
# the new tables it sees in ORM models, then Alembic crashes on
# ``CREATE TABLE`` because the table already exists, rolling back the rest
# of the migration transaction (including legitimate ALTER TABLE ADD
# COLUMN statements). Leaving the call in only for the dev/CI case where
# Alembic might be skipped — guarded by env so production never races.
if os.getenv("AUTO_CREATE_TABLES", "").lower() in {"1", "true", "yes"}:
    # The two side-effect imports above were this call's registration list —
    # partial by construction, and the eighth copy of a fact that now has one
    # home. An unscoped create_all creates exactly what has been imported, so
    # it goes through the canonical manifest like every other bootstrap. The
    # import is local because this branch never runs in production, and
    # nothing outside it should pay for importing every model module.
    from app.db.model_registry import register_all_models

    register_all_models()
    Base.metadata.create_all(bind=engine)


def _dev_enable_youtab_chat_flag() -> None:
    """DEV/CI ONLY: opt the platform tenant into ``youtab_chat_enabled`` so the
    canonical chat path is exercisable locally. Gated by AUTO_CREATE_TABLES, so
    production is untouched — there the flag stays off-by-default and is opted
    in per-tenant via the admin API. Idempotent.
    """
    if os.getenv("AUTO_CREATE_TABLES", "").lower() not in {"1", "true", "yes"}:
        return
    from app.db.cognitive_models import CognitiveLayerFlag
    from app.db.user_models import PLATFORM_TENANT_ID
    from sqlalchemy.orm import Session

    with Session(engine) as _db:
        row = (
            _db.query(CognitiveLayerFlag)
            .filter(
                CognitiveLayerFlag.tenant_id == PLATFORM_TENANT_ID,
                CognitiveLayerFlag.flag_name == "youtab_chat_enabled",
            )
            .first()
        )
        if row is None:
            _db.add(
                CognitiveLayerFlag(
                    tenant_id=PLATFORM_TENANT_ID,
                    flag_name="youtab_chat_enabled",
                    enabled=True,
                )
            )
            _db.commit()
        elif not row.enabled:
            row.enabled = True
            _db.commit()


log = logging.getLogger(__name__)

app = FastAPI(title="Youtab AI Gateway", version="3.3.0")


@app.on_event("startup")
async def startup_event():
    # First, before anything else runs or a single request is answered: this
    # process is about to serve call requests, so it is the one that has to
    # have a real telephony provider. Raising here fails the container's
    # health check, which the deploy turns into a rollback.
    #
    # Deliberately here and not in `assert_production_safe`, which every
    # process loading settings triggers — the Alembic runner included. It was
    # there for one deploy, and that deploy died in RUN_MIGRATIONS on
    # `alembic current`: a read-only command that failed merely by importing
    # `env.py`. The gate belongs to whoever places calls.
    from app.core.settings import get_settings

    get_settings().assert_can_serve_calls_safely()

    # Phase 5.0: ensure the platform super_admin exists in the DB before
    # any login attempt arrives. Idempotent; rotates the password if
    # ADMIN_PASSWORD env has changed since the last boot.
    from app.auth.bootstrap import ensure_bootstrap_admin

    ensure_bootstrap_admin()
    _dev_enable_youtab_chat_flag()
    from app.agents.goal_store import validate_continuation_signing_config
    from app.agents.orchestration import build_goal_continuation_worker

    # This key protects durable authority envelopes across process replacement.
    # Validate before constructing or starting the autonomous consumer; JWT
    # configuration is intentionally unrelated and is never a fallback.
    validate_continuation_signing_config()
    # SCALE-02 (BN-04/BN-09): supervised launch — a crashed loop is restarted
    # (bounded, via run_supervised) and /ready sees a live-or-died task through
    # the supervisor's liveness. Behind GATEWAY_WORKER_SUPERVISION_ENABLED
    # (default off): the `else` branches below launch each loop exactly as
    # before, unsupervised, so an unset/false flag is fully behaviour-preserving.
    from app.runtime.worker_supervisor import (
        get_worker_supervisor,
        run_supervised,
        worker_supervision_enabled,
    )

    _supervision_enabled = worker_supervision_enabled()
    if _supervision_enabled:
        _supervisor = get_worker_supervisor(app)
        app.state.supervised_call_scheduler_task = asyncio.create_task(
            run_supervised(_supervisor, "call_scheduler", process_calls),
            name="supervisor-call_scheduler",
        )
        app.state.supervised_subscription_renewal_task = asyncio.create_task(
            run_supervised(_supervisor, "subscription_renewal", process_renewals),
            name="supervisor-subscription_renewal",
        )
    else:
        app.state.call_scheduler_task = asyncio.create_task(process_calls())
        app.state.subscription_renewal_task = asyncio.create_task(process_renewals())
    goal_continuation_worker = build_goal_continuation_worker()
    app.state.goal_continuation_worker = goal_continuation_worker
    if _supervision_enabled:
        _supervisor = get_worker_supervisor(app)
        app.state.supervised_agent_goal_continuation_task = asyncio.create_task(
            run_supervised(
                _supervisor, "agent_goal_continuation", goal_continuation_worker.run_forever
            ),
            name="supervisor-agent_goal_continuation",
        )
    else:
        app.state.goal_continuation_task = asyncio.create_task(
            goal_continuation_worker.run_forever(),
            name="agent-goal-continuation-worker",
        )
    from app.memory.outbox_worker import (
        build_memory_outbox_worker,
        memory_outbox_worker_enabled,
    )

    if memory_outbox_worker_enabled():
        memory_outbox_worker = build_memory_outbox_worker()
        memory_outbox_worker.start()
        app.state.memory_outbox_worker = memory_outbox_worker

    if engine.dialect.name == "postgresql":
        from app.youtab_chat.explanation_queue import queue_for

        queue_for(app)  # Resume even when the first client only polls an existing run.


@app.on_event("shutdown")
async def shutdown_event():
    from app.runtime.worker_supervisor import worker_supervision_enabled

    explanations = getattr(app.state, "explanation_queue", None)
    if explanations is not None:
        await explanations.close()
        del app.state.explanation_queue

    goal_worker = getattr(app.state, "goal_continuation_worker", None)
    if goal_worker is not None:
        goal_worker.stop()

    if worker_supervision_enabled():
        # Supervised launch (SCALE-02): cancelling the OUTER run_supervised
        # task cascades cancellation into whichever inner loop task is
        # currently live — see run_supervised's CancelledError handling — so
        # shutdown never abandons or duplicates in-flight work, even if a
        # crash/restart is mid-flight when shutdown begins.
        for attr in (
            "supervised_call_scheduler_task",
            "supervised_subscription_renewal_task",
            "supervised_agent_goal_continuation_task",
        ):
            task = getattr(app.state, attr, None)
            if task is None:
                continue
            try:
                await asyncio.wait_for(task, timeout=3)
            except TimeoutError:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            except asyncio.CancelledError:
                pass
            except Exception:
                # run_supervised already logged the terminal crash; shutdown
                # must still proceed to the remaining loops and the outbox.
                log.exception("supervised task %r raised while stopping", attr)
    else:
        goal_task = getattr(app.state, "goal_continuation_task", None)
        if goal_task is not None:
            try:
                await asyncio.wait_for(goal_task, timeout=3)
            except TimeoutError:
                goal_task.cancel()
                await asyncio.gather(goal_task, return_exceptions=True)
    memory_outbox_worker = getattr(app.state, "memory_outbox_worker", None)
    if memory_outbox_worker is None:
        return
    from app.memory.limits import MAX_MEMORY_OUTBOX_PROVIDER_SECONDS

    stopped = memory_outbox_worker.stop(timeout=MAX_MEMORY_OUTBOX_PROVIDER_SECONDS + 2)
    if not stopped:
        log.error("Memory outbox worker did not stop before its provider deadline")


app.add_middleware(MetricsMiddleware)


@app.get("/metrics")
async def metrics(request: Request):
    # OWASP A05 — defence in depth alongside the `location = /metrics { deny
    # all; }` rule in infrastructure/nginx/nginx.conf. The edge rule is the
    # primary control; this covers the case where the gateway is fronted by a
    # proxy that lacks it. Opt-in: when METRICS_TOKEN is unset the endpoint
    # behaves exactly as before, so Prometheus keeps scraping
    # gateway-api:8000 over the internal network with no config change.
    expected = os.getenv("METRICS_TOKEN", "").strip()
    if expected:
        presented = request.headers.get("authorization", "")
        scheme, _, credential = presented.partition(" ")
        if scheme.lower() != "bearer" or not secrets.compare_digest(credential, expected):
            raise HTTPException(status_code=401, detail="unauthorized")

    data, content_type = metrics_response()

    return Response(content=data, media_type=content_type)


# Phase B.3.c.3-cors-fix (revert): the FastAPI CORSMiddleware set here
# and the Cloudflare Transform Rule at the edge ended up double-adding
# Access-Control-Allow-* headers, and browsers reject responses with
# duplicate ACAO. Cloudflare handles CORS on production, so the origin
# stays silent on it. The X-Step-Up-Token that CF's list is missing is
# handled by a body-field fallback in
# app.auth.step_up_dep.require_step_up until CF is updated (task #28).
# For direct-origin testing / a future CF-less deployment, this is
# where CORSMiddleware would be re-registered.
#
# Dev-only, CF-less direct-origin CORS for the Agent Workspace preview. Never
# engaged in production (Cloudflare owns CORS there): it requires an explicit
# non-production APP_ENV *and* an explicit CORS_ALLOWED_ORIGINS allowlist, so a
# production process — which sets neither to these values — never adds ACAO here
# and cannot double-add with the edge.
_cors_env = os.environ.get("APP_ENV", "").lower()
_cors_origins = [
    o.strip() for o in os.environ.get("CORS_ALLOWED_ORIGINS", "").split(",") if o.strip()
]
if _cors_origins and _cors_env not in ("prod", "production"):
    from fastapi.middleware.cors import CORSMiddleware

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(RequestTracingMiddleware)
app.add_middleware(MemoryRequestBodyLimitMiddleware)
app.add_middleware(LearningRequestBodyLimitMiddleware)
# Starlette inserts each newly registered middleware at the front of its
# outer-to-inner stack. Register rate limiting after Learning buffering so a
# slow client spends its caller bucket before it can occupy a body-read slot.
app.add_middleware(RateLimitMiddleware)
# Kill switch — global read-only mode. Registered AFTER rate limit so
# blocked responses are still counted against rate quotas (defence in
# depth). See app/security/kill_switch_middleware.py for the allow-list
# and cache TTL semantics.
app.add_middleware(KillSwitchMiddleware)

log = logging.getLogger(__name__)

# RFC 7807 problem+json on every HTTPException raised by FastAPI/Starlette.
# Per ADR 0004 — uniform error shape across every native client SDK.
app.add_exception_handler(StarletteHTTPException, cast(ExceptionHandler, problem_http_handler))


@app.exception_handler(EffectKillSwitchRefused)
async def effect_kill_switch_refused_handler(request, exc):
    """Expose emergency authority denial honestly without leaking DB errors."""
    del request
    log.warning("communication effect refused: %s", exc.reason)
    return JSONResponse(
        status_code=503,
        content={
            "type": "https://docs.youtab.io/errors/effect-execution/refused",
            "title": "Service Unavailable",
            "status": 503,
            "detail": "effect_execution_refused",
            "code": exc.reason,
        },
        media_type="application/problem+json",
    )


# No tariff means no price, and no price means the product does not sell.
#
# `active_tariff` used to invent one — a FALLBACK constant in the source — so a
# deployment with an empty pricing table quietly billed at 25 c/min with a 30%
# commission, figures nobody had chosen. It now refuses, and this is the single
# place that refusal becomes an answer: registered on the app rather than
# repeated at each of the eight call sites, so a route added later cannot
# forget it and return a 500 instead.
#
# 503, not 500: nothing is broken, a value is missing, and the Owner can supply
# it from the panel. The message says which panel.
@app.exception_handler(TariffNotConfigured)
async def tariff_not_configured_handler(request, exc):
    log.error("agent call tariff is not usable: %s", exc)
    return JSONResponse(
        status_code=503,
        content={
            "detail": "Agent Call pricing is not configured.",
            "type_slug": "agent-call/tariff/not-configured",
            "reason": str(exc),
        },
    )


app.include_router(auth_router, prefix="/v1/auth", tags=["auth"])

app.include_router(admin_router)
# Phase 5.0: admin user CRUD (super_admin / tenant_admin gated).
from app.admin.cognitive_flags_routes import router as cognitive_flags_router  # noqa: E402
from app.admin.users_routes import router as admin_users_router  # noqa: E402

app.include_router(admin_users_router)
# Super-admin engine management (capabilities 1-6): per-engine toggle, the three
# distinct delete paths, admission-gated add, generic API connector, brand-linted
# introduction, and the Brain identity. Additive — no existing router changed.
# (Routers imported at module top; registered here to preserve mount order.)
app.include_router(engines_router)
app.include_router(engines_brain_router)
app.include_router(engines_public_router)
# Owner-only: engine activation, tier bindings, engine inventory and naming, and
# the routing order. Mounted under /v1/superadmin/ because the prefix is a
# promise about who may call.
app.include_router(superadmin_engines_router)
app.include_router(engines_profiles_router)
app.include_router(engines_routing_router)
# Owner mandate §7: the cognition policy — the platform's reasoning default and
# what a caller may select. Same guard as the routing order, because it is the
# same kind of decision: a setting that moves what every request does.
app.include_router(engines_cognition_router)
# Which Engine serves each non-chat cognitive purpose. The routing router above
# orders the chat ladder and says nothing about these four.
app.include_router(engines_selection_router)
# Phase 5: customer-owned phone numbers via Twilio Verify (SMS OTP).
from app.voice.verify_routes import router as voice_verify_router  # noqa: E402

app.include_router(voice_verify_router)
# Phase 5.B: self-managed email verification via direct@youtab.io.
from app.email_verify.routes import router as email_verify_router  # noqa: E402

app.include_router(email_verify_router)
# Phase 5.C: intelligent regional routing (auto channel pick + matrix reads).
from app.voice.verification.routes import router as verification_router  # noqa: E402

app.include_router(verification_router)
# Phase 5.D: TOTP MFA + recovery + email-driven password reset.
from app.auth.mfa_routes import mfa_router, reset_router  # noqa: E402
from app.auth.oauth_routes import native_router  # noqa: E402
from app.auth.oauth_routes import router as oauth_router  # noqa: E402  # Phase B.1 — OAuth Google
from app.auth.register_routes import router as signup_router  # noqa: E402  # Phase B.2
from app.auth.step_up_routes import router as step_up_router  # noqa: E402  # Phase B.3.a

# Phase 5.F.1.4.c Commit 3a — WebAuthn ceremony routes (dormant; admin
# PATCH enforcement for users.webauthn_policy lands in Commit 3b).
from app.auth.webauthn_routes import webauthn_router  # noqa: E402
from app.waitlist.routes import router as waitlist_router  # noqa: E402  # Coming Soon

app.include_router(mfa_router)
app.include_router(reset_router)
app.include_router(oauth_router)  # Phase B.1 — OAuth Google login/register
app.include_router(native_router)
app.include_router(signup_router)  # Phase B.2
app.include_router(waitlist_router)  # Coming Soon phase — /v1/waitlist/status
app.include_router(step_up_router)  # Phase B.3.a — step-up MFA

# Owner-tier surfaces (super_admin only) — kept in the app.superadmin
# package so the surface is easy to audit.
from app.commerce.public_routes import router as storefront_router  # noqa: E402
from app.commerce.routes import router as commerce_router  # noqa: E402
from app.plans_public_routes import router as plans_public_router  # noqa: E402
from app.subscriptions.routes import router as subscriptions_router  # noqa: E402
from app.superadmin.access_routes import router as access_control_router  # noqa: E402
from app.superadmin.audit_log_routes import router as audit_log_router  # noqa: E402
from app.superadmin.board_routes import router as board_report_router  # noqa: E402
from app.superadmin.control_plane_routes import router as control_plane_router  # noqa: E402
from app.superadmin.email_log_routes import router as email_log_router  # noqa: E402
from app.superadmin.insights_routes import router as insights_router  # noqa: E402
from app.superadmin.kill_switch_routes import router as kill_switch_router  # noqa: E402
from app.superadmin.monitoring_routes import router as monitoring_router  # noqa: E402
from app.superadmin.pricing_routes import router as pricing_router  # noqa: E402
from app.superadmin.session_routes import router as superadmin_session_router  # noqa: E402
from app.superadmin.usage_pricing_routes import router as usage_pricing_router  # noqa: E402

app.include_router(kill_switch_router)
app.include_router(insights_router)
app.include_router(monitoring_router)
app.include_router(superadmin_session_router)
app.include_router(pricing_router)
app.include_router(usage_pricing_router)
app.include_router(commerce_router)
app.include_router(storefront_router)
app.include_router(audit_log_router)
app.include_router(board_report_router)
app.include_router(access_control_router)
app.include_router(control_plane_router)
app.include_router(email_log_router)
app.include_router(plans_public_router)
app.include_router(subscriptions_router)
app.include_router(webauthn_router)
app.include_router(cognitive_flags_router)
# Phase 7.U Layer 1 — youtab_chat module portable chat endpoint.
from app.youtab_chat.endpoint import router as youtab_chat_router  # noqa: E402

app.include_router(youtab_chat_router)
app.include_router(office_router)
# Phase 5.F: super_admin-only safety-controls API (safety_strict + jurisdiction_override).
from app.admin.safety_controls.routes import router as admin_safety_router  # noqa: E402

app.include_router(admin_safety_router)
app.include_router(user_router)
app.include_router(billing_router)
app.include_router(usage_router)
app.include_router(simorgh_payment_router)
app.include_router(email_router)
app.include_router(training_router)
app.include_router(model_registry_router)
app.include_router(inference_router)
app.include_router(provider_orchestrator_router)
app.include_router(streaming_router)
app.include_router(releases_router)
app.include_router(apikey_router)
app.include_router(support_router)
app.include_router(owner_support_router)
app.include_router(orgs_router)
app.include_router(files_router)
app.include_router(learning_router)
app.include_router(learning_authority_router)
app.include_router(voice_router)
app.include_router(voice_memory_grant_router)
app.include_router(voice_webhooks_router)
app.include_router(agent_call_wallet_router)
app.include_router(agent_call_owner_router)
app.include_router(memory_router)
app.include_router(agents_router)
app.include_router(projects_router)
app.include_router(sessions_router)
app.include_router(agent_definitions_router)
# The public Agent identity contract: `GET /v1/agents`. Additive, and mounted
# beside the existing agents router rather than inside it, because the two
# answer different questions -- that one serves the internal agent surface,
# this one is the single roster Chat, the Agents app and Agent Call all read so
# they cannot disagree about which agents exist or what they are called.
from app.agents.public_identity_routes import (  # noqa: E402
    router as agents_public_identity_router,
)

app.include_router(agents_public_identity_router)
app.include_router(i18n_router)

# No fabricated default. `/health` reporting `provider: youtab` is how the
# in-process stub stayed invisible for months: the field looked like a product
# name and was actually the name of a code path that performed no inference.
# Unset and empty now both report "", which reads as what it is — nothing
# configured — rather than as a working provider. Routing does not read this;
# see app.core.engine_selection and app.core.router.
AI_PROVIDER = (os.getenv("AI_PROVIDER") or "").strip()

memory = MemoryEngine()


class ChatRequest(BaseModel):
    message: str


@app.get("/health")
async def health():
    # This endpoint is internet-facing for liveness checks; backend selection
    # is operational configuration and does not belong in its public contract.
    from app.memory.outbox_worker import memory_outbox_worker_enabled

    if memory_outbox_worker_enabled():
        worker = getattr(app.state, "memory_outbox_worker", None)
        snapshot = worker.snapshot() if worker is not None else None
        if (
            snapshot is None
            or not snapshot.running
            or snapshot.cycles == 0
            or snapshot.unresolved_failures > 0
            or snapshot.last_error is not None
        ):
            # No provider/error detail on the public endpoint. The non-200 is
            # the deployment/readiness truth signal; durable rows remain the
            # operator's detailed evidence.
            return JSONResponse(
                status_code=503,
                content={"status": "unavailable", "version": "3.3.0"},
            )
    return {"status": "ok", "version": "3.3.0"}


@app.get("/ready")
async def ready():
    # SCALE-02 deep readiness (distinct from the shallow /health liveness):
    # DB connectivity + background dependency health. PII-free payload; 503
    # when not ready so orchestration pulls a broken process from rotation.
    from app.runtime.readiness import evaluate_readiness_bounded

    # The probes are synchronous and blocking (a DB ``SELECT 1``, etc.). They run
    # on readiness.py's DEDICATED, bounded thread pool — never the shared default
    # executor — so concurrent /ready polling against a slow dependency cannot
    # stall the event loop or starve unrelated offloaded work; a timeout yields a
    # not-ready verdict rather than pinning a thread.
    report = await evaluate_readiness_bounded(app)
    payload = report.as_dict()
    if not report.ready:
        return JSONResponse(status_code=503, content=payload)
    return payload


@app.get("/v1/providers")
async def providers(user=Depends(require_role("super_admin"))):
    # The configured substrate is operator inventory, not a public catalogue.
    from app.engine_registry import get_engine_registry

    return {
        "default": AI_PROVIDER,
        "available": get_engine_registry().legacy_public_providers(),
    }


@app.get("/v1/memory/{user_id}")
async def get_memory(user_id: str, user=Depends(get_current_user)):
    if user_id != user["user_id"]:
        raise HTTPException(status_code=403, detail="cross_user_memory_forbidden")
    workspace = require_private_memory_workspace_http(
        principal_user_id=user["user_id"],
        required_capabilities={WorkspaceCapability.READ_CONTENT},
    )
    return await memory.retrieve_context(
        user["tenant_id"],
        user["user_id"],
        workspace=workspace,
    )


@app.post("/v1/rag/ingest")
async def rag_ingest(req: ChatRequest, user=Depends(get_current_user)):
    workspace = require_private_memory_workspace_http(
        principal_user_id=user["user_id"],
        required_capabilities={WorkspaceCapability.WRITE_CONTENT},
    )
    result = await ingest_document(
        user["tenant_id"],
        user["user_id"],
        req.message,
        workspace=workspace,
    )

    return result  # noqa: RET504


@app.post("/v1/chat")
async def chat(req: ChatRequest, api_key=Depends(require_api_key)):
    require_scope(api_key, "chat:write")

    workspace = require_private_memory_workspace_http(
        principal_user_id=api_key.user_id,
        required_capabilities={WorkspaceCapability.WRITE_CONTENT},
    )

    try:
        result = await governed_chat(
            tenant_id=api_key.org_id,
            user_id=api_key.user_id,
            message=req.message,
            session_factory=SessionLocal,
        )
    except UsageRefused as refused:
        raise_usage_problem(refused)

    memory_result = await memory.store_interaction(
        tenant_id=api_key.org_id,
        user_id=api_key.user_id,
        message=req.message,
        response=result.get("message", ""),
        workspace=workspace,
    )

    write_audit_log(
        event_type="chat_request",
        user_id=api_key.user_id,
        details={"message_recorded": False},
    )

    # SCALE-01 (BN-08): no raw user_id in the operational file log — the line is
    # already correlatable via the opaque request_id stamped by write_log. The
    # separate write_audit_log above intentionally retains user_id for the
    # compliance/audit trail and must not be changed here.
    write_log(
        level="INFO",
        event="chat_completion",
        details={"message_recorded": False},
    )

    return {
        **result,
        "memory": memory_result,
    }
