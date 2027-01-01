"""One executor-call lifecycle after caller-specific Engine admission.

The chat endpoint owns its selector, Brain turn, and durable messages. A public
inference caller owns its exact-model authorization. Both hand an already
selected Engine to this kernel for the same reserve, execute, ledger, and
settle sequence. No tool proposal is executed here.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import suppress
from typing import Any

from app.cognitive.model_router.models import ModelIdentity
from app.engine_registry import get_engine_registry
from app.monitoring.metrics import record_llm_turn
from app.usage.contracts import UsageRefusalCode, UsageRefused
from app.usage.reservation import release as release_reservation

from . import runtime_availability
from .capability_routing import identity_is_local_runtime
from .context_budget import (
    estimate_messages_tokens,
    estimate_text_tokens,
    estimate_tool_definition_tokens,
)
from .executors.protocol import (
    ExecutionRequest,
    ExecutionResult,
    ExecutorProtocol,
    ResponseFormat,
    TokenFrame,
    ToolChoice,
    ToolDefinition,
    UsageSnapshot,
)
from .model_registry import to_branded_name
from .repositories.engine_calls import record_engine_call
from .schemas import ChatMessageOut, ImageContentPart, ReasoningEffort
from .usage_gate import (
    active_context_tokens_for,
    engine_id_for_identity,
    estimate_turn_usage,
    new_idempotency_key,
    profile_id_for_engine,
    reserve_turn,
    settle_turn,
    snapshot_to_provider_usage,
)

log = logging.getLogger(__name__)


def record_call_in_ledger(
    *,
    request: ExecutionRequest,
    usage: UsageSnapshot | None,
    accumulated_content: list[str],
    tenant_id: str,
    thread_id: str | None,
    actor_user_id: str,
    model_identity: ModelIdentity,
    outcome: str,
    http_status: int | None,
    failure_kind: str | None,
    session_factory: Callable[..., Any],
) -> None:
    """Write one existing telemetry row, estimating only missing provider usage."""
    snapshot = usage if usage is not None else UsageSnapshot()
    if not snapshot.reported:
        snapshot.record_estimate(
            prompt_tokens=estimate_messages_tokens(request.messages)
            + estimate_tool_definition_tokens(
                [tool.model_dump(exclude_none=True) for tool in request.tools]
            ),
            completion_tokens=estimate_text_tokens("".join(accumulated_content)),
        )

    try:
        branded = to_branded_name(model_identity.provider, model_identity.variant)
    except Exception:  # pragma: no cover - branding must not break accounting
        branded = None

    log.warning(
        "engine_call outcome=%s provider=%s model=%s tier=%s prompt_tokens=%d "
        "completion_tokens=%d reasoning_tokens=%d cached_prompt_tokens=%d "
        "tokens_reported=%s",
        outcome,
        model_identity.provider,
        model_identity.variant,
        branded,
        snapshot.prompt_tokens,
        snapshot.completion_tokens,
        snapshot.reasoning_tokens,
        snapshot.cached_prompt_tokens,
        snapshot.reported,
    )
    record_engine_call(
        session_factory,
        tenant_id=tenant_id,
        thread_id=thread_id,
        actor_user_id=actor_user_id,
        engine_provider=model_identity.provider,
        engine_model=model_identity.variant,
        branded_tier=branded,
        outcome=outcome,
        prompt_tokens=snapshot.prompt_tokens,
        completion_tokens=snapshot.completion_tokens,
        reasoning_tokens=snapshot.reasoning_tokens,
        cached_prompt_tokens=snapshot.cached_prompt_tokens,
        tokens_reported=snapshot.reported,
        http_status=http_status,
        failure_kind=failure_kind,
        reasoning_effort=request.reasoning_effort,
    )


class GovernedExecution:
    """Prepared, exactly-once accounting for one already-admitted Engine call.

    Prepare before response headers so a quota refusal remains an HTTP error.
    Call ``finish`` synchronously from the consumer's finalizer, including
    stream cancellation. It records the call before settling the reservation.
    """

    def __init__(
        self,
        *,
        executor: ExecutorProtocol,
        request: ExecutionRequest,
        session_factory: Callable[..., Any],
        tenant_id: str,
        actor_user_id: str,
        thread_id: str | None,
        usage_engine_id: str | None,
        reservation_id: str | None,
    ) -> None:
        self.executor = executor
        self.request = request
        self.session_factory = session_factory
        self.tenant_id = tenant_id
        self.actor_user_id = actor_user_id
        self.thread_id = thread_id
        self.usage_engine_id = usage_engine_id
        self.reservation_id = reservation_id
        self.usage = request.usage
        self._local_slot_held = False
        self._sent = False
        self._finished = False

    @classmethod
    def prepare(
        cls,
        *,
        executor: ExecutorProtocol,
        model_identity: ModelIdentity,
        messages: Sequence[ChatMessageOut],
        tenant_id: str,
        actor_user_id: str,
        thread_id: str | None,
        session_factory: Callable[..., Any],
        reasoning_effort: ReasoningEffort | Callable[[], ReasoningEffort] = "none",
        tools: Sequence[ToolDefinition] = (),
        tool_choice: ToolChoice | None = None,
        parallel_tool_calls: bool | None = None,
        response_format: ResponseFormat | None = None,
        require_stream_capability: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        explanation_run_id: str | None = None,
    ) -> GovernedExecution:
        """Reserve through the existing usage gate and build its executor request.

        Model selection and authorization are deliberately caller-owned. Chat
        retains its permitted local fallback; a public caller must enforce its
        exact requested Engine and activation evidence before calling here.
        """
        requires_tools = bool(tools) or any(
            message.tool_calls or message.role == "tool" for message in messages
        )
        needs_structured = response_format is not None and response_format.type != "text"
        needs_image = any(m.image_urls or any(isinstance(p, ImageContentPart) for p in m.content_parts)
                          for m in messages)
        if requires_tools or require_stream_capability or needs_structured or needs_image:
            engine = get_engine_registry().engine_for(
                model_identity.provider, model_identity.variant
            )
            if requires_tools and not engine.capabilities.tool_calling:
                raise ValueError("selected Engine cannot preserve tool-call proposals")
            if require_stream_capability and not engine.capabilities.semantic_streaming:
                raise ValueError("selected Engine cannot stream")
            if needs_structured and not engine.capabilities.structured_output:
                raise ValueError("selected Engine cannot preserve structured output")
            if needs_image and "image" not in engine.capabilities.modalities:
                raise ValueError("selected Engine cannot preserve images")

        usage_engine_id = engine_id_for_identity(model_identity.provider, model_identity.variant)
        profile_id = profile_id_for_engine(usage_engine_id) if usage_engine_id else None
        if not usage_engine_id or not profile_id:
            log.error("usage_gate outcome=mapping_failed")
            raise UsageRefused(UsageRefusalCode.GOVERNANCE_UNAVAILABLE, "Unmetered Engine")
        estimated_input = estimate_messages_tokens(messages) + estimate_tool_definition_tokens(
            [tool.model_dump(exclude_none=True) for tool in tools]
        )
        reservation = reserve_turn(
            session_factory,
            billing_account_id=tenant_id,
            principal_user_id=actor_user_id,
            profile_id=profile_id,
            engine_id=usage_engine_id,
            estimated_usage=estimate_turn_usage(estimated_input),
            idempotency_key=(f"explanation_{explanation_run_id}" if explanation_run_id else new_idempotency_key()),
        )
        if explanation_run_id and reservation.replayed:
            raise UsageRefused(UsageRefusalCode.IDEMPOTENCY_CONFLICT, "Explanation already reserved")
        reservation_id = reservation.reservation_id

        try:
            usage = UsageSnapshot()
            request_fields: dict[str, Any] = {
                "model_identity": model_identity,
                "messages": list(messages),
                "tools": list(tools),
                "reasoning_effort": (
                    reasoning_effort() if callable(reasoning_effort) else reasoning_effort
                ),
                "active_context_tokens": active_context_tokens_for(
                    session_factory, billing_account_id=tenant_id
                ),
                "usage": usage,
            }
            if tool_choice is not None:
                request_fields["tool_choice"] = tool_choice
            if parallel_tool_calls is not None:
                request_fields["parallel_tool_calls"] = parallel_tool_calls
            if response_format is not None:
                request_fields["response_format"] = response_format
            if temperature is not None:
                request_fields["temperature"] = temperature
            if max_tokens is not None:
                request_fields["max_tokens"] = max_tokens
            request = ExecutionRequest(**request_fields)
        except Exception:
            # Reservation precedes request construction on the existing chat
            # path. Return an unused slot if validation fails before dispatch.
            if reservation_id is not None:
                db = None
                try:
                    db = session_factory()
                    release_reservation(
                        db,
                        reservation_id=reservation_id,
                        billing_account_id=tenant_id,
                        reason_code="request_validation_failed",
                    )
                    db.commit()
                except Exception:
                    if db is not None:
                        with suppress(Exception):
                            db.rollback()
                    log.exception("usage_gate outcome=pre_dispatch_release_failed")
                finally:
                    if db is not None:
                        with suppress(Exception):
                            db.close()
            raise
        return cls(
            executor=executor,
            request=request,
            session_factory=session_factory,
            tenant_id=tenant_id,
            actor_user_id=actor_user_id,
            thread_id=thread_id,
            usage_engine_id=usage_engine_id,
            reservation_id=reservation_id,
        )

    def _enter_local_slot(self) -> None:
        if not self._local_slot_held and identity_is_local_runtime(self.request.model_identity):
            runtime_availability.enter_local_turn()
            self._local_slot_held = True

    @property
    def sent(self) -> bool:
        return self._sent

    async def execute(self) -> ExecutionResult:
        self._enter_local_slot()
        self._sent = True
        return await self.executor.execute(self.request)

    async def stream(self) -> AsyncIterator[TokenFrame]:
        self._enter_local_slot()
        self._sent = True
        provider_frames = self.executor.stream(self.request)
        try:
            async for frame in provider_frames:
                yield frame
        finally:
            # Closing this outer generator must deactivate the provider stream
            # before the caller records and settles the governed attempt.
            close = getattr(provider_frames, "aclose", None)
            if close is not None:
                await close()

    def release_before_send(self, *, reason: str) -> None:
        """Return an unused hold without inventing model tokens or an Engine call."""
        if self._finished:
            return
        if self._sent:
            raise ValueError("cannot release a sent model call")
        self._finished = True
        if self.reservation_id is None:
            return
        db = None
        try:
            db = self.session_factory()
            release_reservation(
                db, reservation_id=self.reservation_id,
                billing_account_id=self.tenant_id, reason_code=reason,
            )
            db.commit()
        except Exception:
            if db is not None:
                with suppress(Exception):
                    db.rollback()
            log.exception("usage_gate outcome=pre_send_release_failed")
        finally:
            if db is not None:
                with suppress(Exception):
                    db.close()

    def finish(
        self,
        *,
        outcome: str,
        output_text: str,
        http_status: int | None = None,
        failure_kind: str | None = None,
        completed: bool = False,
        ttft_seconds: float | None = None,
        ledger_writer: Callable[..., None] | None = None,
        metrics_writer: Callable[..., None] | None = None,
        prepare_settlement: Callable | None = None,
    ) -> None:
        """Close a call once, including on cancellation and executor failure."""
        if self._finished:
            return
        self._finished = True
        identity = self.request.model_identity
        usage = self.usage if self.usage is not None else UsageSnapshot()

        try:
            if self._local_slot_held:
                runtime_availability.leave_local_turn()
                self._local_slot_held = False
            (ledger_writer or record_call_in_ledger)(
                request=self.request,
                usage=usage,
                accumulated_content=[output_text],
                tenant_id=self.tenant_id,
                thread_id=self.thread_id,
                actor_user_id=self.actor_user_id,
                model_identity=identity,
                outcome=outcome,
                http_status=http_status,
                failure_kind=failure_kind,
                session_factory=self.session_factory,
            )
            if completed:
                try:
                    (metrics_writer or record_llm_turn)(
                        provider=identity.provider,
                        model=identity.variant,
                        engine=self.usage_engine_id,
                        reported=usage.reported,
                        ttft_seconds=ttft_seconds,
                        completion_tokens=usage.completion_tokens,
                    )
                except Exception:  # pragma: no cover - telemetry is best-effort
                    log.debug("llm turn metric emission failed", exc_info=True)
        finally:
            if self.reservation_id and self.usage_engine_id:
                measured = snapshot_to_provider_usage(
                    prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens,
                    reasoning_tokens=usage.reasoning_tokens,
                    cached_prompt_tokens=usage.cached_prompt_tokens,
                    reported=usage.reported,
                )
                publish = None
                if prepare_settlement:
                    try:
                        publish = prepare_settlement(self.reservation_id, measured)
                    except Exception as exc:
                        # Even a failed optional receipt must not suppress billing.
                        log.warning("delivery checkpoint failed kind=%s", type(exc).__name__)
                settle_turn(
                    self.session_factory,
                    reservation_id=self.reservation_id,
                    billing_account_id=self.tenant_id,
                    engine_id=self.usage_engine_id,
                    **({"on_settled": publish} if publish else {}),
                    usage=measured,
                )


__all__ = ["GovernedExecution", "record_call_in_ledger"]
