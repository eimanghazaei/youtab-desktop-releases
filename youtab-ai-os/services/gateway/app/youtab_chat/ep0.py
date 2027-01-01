"""WP-08 literal EP0: one native Engine stream and no cognitive/context hops.

This module is deliberately separate from the legacy turn pipeline.  A call
that enters :func:`serve_ep0` cannot reach Brain, Memory, RAG, Agents,
TaskContract, effects, approvals, attachment resolution, semantic rewriting or
conversation persistence because none of those modules are imported here.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime

from app.cognitive.feature_flags import is_flag_enabled
from app.cognitive.model_router.errors import CognitiveModelRouterError
from app.cognitive.protocols.errors import NotImplementedYet
from app.commerce.canonical import PRODUCT_ID
from app.core.brand_lint import GENERIC_USER_FACING_ERROR
from app.core.problems import raise_problem
from app.db.database import SessionLocal
from app.entitlements.contracts import ProfileMetering
from app.usage.binding import resolve_authority
from app.usage.contracts import Workload
from app.usage.reservation import authorized_binding
from app.usage.windows import active_concurrency
from fastapi.responses import StreamingResponse

from . import runtime_availability
from .capability_routing import (
    EngineTemporarilyUnavailable,
    identity_is_local_runtime,
    resolve_admitted_engine,
    sovereignty_class_for_identity,
)
from .code_first import match_calculation, requests_explicit_calculation
from .context_budget import estimate_text_tokens
from .errors import (
    map_executor_missing_to_problem,
    map_not_implemented_yet_to_problem,
    map_router_error_to_problem,
)
from .executors.protocol import ExecutionRequest, ExecutorRuntimeError, UsageSnapshot
from .executors.registry import ExecutorNotRegistered
from .routing import build_routing_context
from .schemas import ChatMessageIn, ChatMessageOut
from .usage_gate import engine_id_for_identity, profile_id_for_engine

log = logging.getLogger(__name__)

EP0_FLAG_NAME = "youtab_chat_ep0_enabled"
EP0_MAX_INPUT_TOKENS = 4_096
EP0_MAX_OUTPUT_TOKENS = 2_048
_WORKER_COUNT_ENV = "EP0_GATEWAY_WORKERS"
_GENERATION_COUNT_ENV = "EP0_MAX_LIVE_GATEWAY_GENERATIONS"
_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def ep0_flag_enabled(tenant_id: str) -> bool:
    """Fail closed on a missing, unknown or unreadable rollout flag."""

    try:
        return is_flag_enabled(tenant_id, EP0_FLAG_NAME)
    except Exception:
        log.exception("ep0 outcome=flag_read_failed")
        return False


def payload_is_ep0_eligible(payload: ChatMessageIn) -> bool:
    """Only a bounded, text-only, zero-context request is EP0 material."""

    return (
        bool(payload.content and payload.content.strip())
        and not payload.files
        and estimate_text_tokens(payload.content or "") <= EP0_MAX_INPUT_TOKENS
        and not requests_explicit_calculation(payload.content)
        and match_calculation(payload.content) is None
    )


def read_only_quota_admitted(
    *,
    tenant_id: str,
    user_id: str,
    provider: str,
    variant: str,
    local_engine: bool,
    session_factory=None,
) -> bool:
    """Prove zero-write EP0 cannot consume a governed allowance.

    Metered Engines and profiles with request windows require durable usage
    accounting and are refused.  The positive case is a bound local Engine
    whose published profile is EXEMPT and has no rolling request limit.
    Concurrency headroom covers both gateway generations that can coexist while
    nginx drains a deployment, multiplied by the declared local runtime cap.
    The session executes SELECTs only and is closed without commit/rollback.
    """

    del user_id
    if not local_engine:
        return False
    engine_id = engine_id_for_identity(provider, variant)
    profile_id = profile_id_for_engine(engine_id) if engine_id else None
    if not engine_id or not profile_id:
        return False

    db = (session_factory or SessionLocal)()
    try:
        authority = resolve_authority(
            db,
            billing_account_id=tenant_id,
            product_id=PRODUCT_ID,
            now=datetime.now(UTC),
        )
        entitlements = authority.entitlements
        if not entitlements.allows_workload(Workload.CHAT):
            return False
        if not entitlements.allows_profile(profile_id, Workload.CHAT):
            return False
        if engine_id not in authorized_binding(profile_id)[1]:
            return False
        if entitlements.metering_for(profile_id, Workload.CHAT) is not ProfileMetering.EXEMPT:
            return False
        if entitlements.request_limits_for(profile_id, Workload.CHAT):
            return False
        concurrency = entitlements.concurrency_for(Workload.CHAT)
        if concurrency is None:
            return False
        existing = active_concurrency(
            db,
            billing_account_id=tenant_id,
            product_id=PRODUCT_ID,
            workload=Workload.CHAT.value,
        )
        topology = _declared_topology_bound()
        if topology is None:
            return False
        workers, generations = topology
        headroom = workers * generations * runtime_availability.local_runtime_max_concurrency()
        return existing + headroom <= concurrency.max_active_requests
    except Exception:
        log.exception("ep0 outcome=read_only_quota_preflight_failed")
        return False
    finally:
        db.close()


def _declared_topology_bound() -> tuple[int, int] | None:
    """Return the explicit one-worker/two-generation deployment bound."""

    try:
        workers = int(os.environ[_WORKER_COUNT_ENV])
        generations = int(os.environ[_GENERATION_COUNT_ENV])
    except (KeyError, TypeError, ValueError):
        return None
    if workers != 1 or generations != 2:
        return None
    return workers, generations


class _LocalSlotClaim:
    """Exactly-once release guard transferred from route setup to stream."""

    __slots__ = ("_released",)

    def __init__(self) -> None:
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        runtime_availability.leave_local_turn()


async def serve_ep0(
    *,
    payload: ChatMessageIn,
    tenant_id: str,
    user: dict,
    selector,
    executor_resolver,
) -> StreamingResponse | None:
    """Authorize, claim a bounded local slot, then stream one Engine call."""

    try:
        decision = selector.select(build_routing_context(user=user, request=payload))
    except CognitiveModelRouterError as exc:
        map_router_error_to_problem(exc)

    local_available = await asyncio.to_thread(runtime_availability.local_runtime_available)
    try:
        admitted = resolve_admitted_engine(
            prompt=payload.content,
            has_image=False,
            has_document=False,
            has_archive=False,
            requested_tier=None,
            local_available=local_available,
        )
    except EngineTemporarilyUnavailable:
        raise_problem(
            status=503,
            type_slug="youtab_chat/engine-temporarily-unavailable",
            detail=GENERIC_USER_FACING_ERROR,
        )

    if admitted is not None:
        sovereignty = sovereignty_class_for_identity(admitted)
        if sovereignty is None:
            raise_problem(
                status=503,
                type_slug="youtab_chat/engine-ineligible",
                detail=GENERIC_USER_FACING_ERROR,
            )
        decision = decision.model_copy(
            update={
                "model_identity": admitted,
                "provider": admitted.provider,
                "sovereignty_class": sovereignty,
                **({} if identity_is_local_runtime(admitted) else {"runtime": None}),
            }
        )
    elif not local_available and identity_is_local_runtime(decision.model_identity):
        raise_problem(
            status=503,
            type_slug="youtab_chat/engine-temporarily-unavailable",
            detail=GENERIC_USER_FACING_ERROR,
        )

    # Quota admission must happen before resolver/invocation and may not write.
    # Metered or otherwise unprovable profiles fall through to the legacy
    # reservation lifecycle; the exempt-local case continues here.
    if not read_only_quota_admitted(
        tenant_id=tenant_id,
        user_id=user["user_id"],
        provider=decision.model_identity.provider,
        variant=decision.model_identity.variant,
        local_engine=identity_is_local_runtime(decision.model_identity),
    ):
        return None

    # Claim atomically BEFORE executor resolution and response construction.
    # Saturation therefore falls through to legacy without an empty HTTP 200.
    if not runtime_availability.try_enter_local_turn():
        return None
    slot_claim = _LocalSlotClaim()

    try:
        executor = executor_resolver(decision.model_identity)
    except ExecutorNotRegistered as exc:
        slot_claim.release()
        map_executor_missing_to_problem(exc)
    except NotImplementedYet as exc:
        slot_claim.release()
        map_not_implemented_yet_to_problem(exc)
    except BaseException:
        slot_claim.release()
        raise

    usage = UsageSnapshot()
    message = ChatMessageOut(
        id=f"ep0-{uuid.uuid4().hex}",
        thread_id="ep0",
        sequence=1,
        role="user",
        content=payload.content,
        files=[],
        model_provider=None,
        model_name=None,
        model_sovereignty_class=None,
        content_erased=False,
    )
    request = ExecutionRequest(
        model_identity=decision.model_identity,
        messages=[message],
        reasoning_effort="none",
        max_tokens=EP0_MAX_OUTPUT_TOKENS,
        usage=usage,
    )

    try:
        return StreamingResponse(
            _ep0_stream(executor=executor, request=request, slot_claim=slot_claim),
            media_type="text/event-stream",
            headers=_SSE_HEADERS,
        )
    except BaseException:
        slot_claim.release()
        raise


class _ClaimedStream:
    """Async iterator that releases even when closed before first iteration."""

    def __init__(self, *, executor, request: ExecutionRequest, slot_claim: _LocalSlotClaim) -> None:
        self._slot_claim = slot_claim
        self._inner = _ep0_frames(executor=executor, request=request, slot_claim=slot_claim)

    def __aiter__(self):
        return self

    async def __anext__(self) -> bytes:
        try:
            return await anext(self._inner)
        except StopAsyncIteration:
            self._slot_claim.release()
            raise

    async def aclose(self) -> None:
        try:
            await self._inner.aclose()
        finally:
            self._slot_claim.release()


def _ep0_stream(*, executor, request: ExecutionRequest, slot_claim: _LocalSlotClaim):
    return _ClaimedStream(executor=executor, request=request, slot_claim=slot_claim)


async def _ep0_frames(
    *,
    executor,
    request: ExecutionRequest,
    slot_claim: _LocalSlotClaim,
) -> AsyncGenerator[bytes, None]:
    """Pass native frames through with no durable or synchronous side effect."""

    invocation_count = 0
    try:
        invocation_count += 1
        async for frame in executor.stream(request):
            yield f"data: {frame.model_dump_json()}\n\n".encode()
            if frame.done:
                break
    except ExecutorRuntimeError:
        # Provider details and payload are not reflected or logged here.
        error = {
            "event_type": "error",
            "schema_version": "1.0",
            "type_slug": "youtab_chat/executor-runtime-error",
            "detail": GENERIC_USER_FACING_ERROR,
        }
        yield f"event: error\ndata: {json.dumps(error)}\n\n".encode()
    finally:
        slot_claim.release()
        if invocation_count != 1:
            raise RuntimeError("EP0 must invoke exactly one Engine")
