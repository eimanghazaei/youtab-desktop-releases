"""Inference services using the existing governed execution authorities."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from functools import partial

from app.cognitive.model_router.models import ModelIdentity
from app.core.memory import MemoryEngine
from app.core.problems import raise_problem
from app.db.database import SessionLocal
from app.db.model_registry_models import ModelRecord, ModelVersion
from app.inference.schemas import ChatCompletionsRequest
from app.inference.usage_gate import governed_chat, inference_binding_for_engine
from app.office.scope import WorkspaceScope
from app.provider_orchestrator.service import select_provider
from app.youtab_chat.executors.protocol import (
    ExecutionResult,
    ExecutorProtocol,
    ExecutorRuntimeError,
    TokenFrame,
    UsageSnapshot,
)
from app.youtab_chat.governed_execution import GovernedExecution
from app.youtab_chat.schemas import ChatMessageOut

memory = MemoryEngine()


def get_production_model(org_id: str, product_id: str):
    db = SessionLocal()
    try:
        binding = (
            db.query(ModelRecord, ModelVersion)
            .join(ModelVersion, ModelVersion.model_id == ModelRecord.id)
            .filter(
                ModelRecord.org_id == org_id,
                ModelRecord.product_id == product_id,
                ModelRecord.active.is_(True),
                ModelVersion.is_production.is_(True),
            )
            .order_by(
                ModelVersion.created_at.desc(),
                ModelVersion.id.asc(),
                ModelRecord.id.asc(),
            )
            .first()
        )
        return binding if binding else (None, None)
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()


async def run_inference(
    req,
    *,
    tenant_id: str,
    user_id: str,
    memory_workspace: WorkspaceScope | None = None,
):
    model, version = get_production_model(org_id=tenant_id, product_id=req.product_id)

    selected_provider = select_provider(org_id=tenant_id, product_id=req.product_id)

    # The single governed chat path: reserve -> provider -> settle. A genuine
    # ceiling raises UsageRefused (the route returns a locked 429); a governance
    # outage fails open; an unmappable provider is refused (503).
    result = await governed_chat(
        tenant_id=tenant_id,
        user_id=user_id,
        message=req.message,
        session_factory=SessionLocal,
    )

    memory_result = await memory.store_interaction(
        tenant_id=tenant_id,
        user_id=user_id,
        message=req.message,
        response=result.get("message", ""),
        workspace=memory_workspace,
    )

    return {
        "ok": True,
        "provider": result.get("provider"),
        "selected_provider": selected_provider,
        "message": result.get("message"),
        "memory": memory_result,
        "model": {
            "available": model is not None and version is not None,
            "model_id": model.id if model else None,
            "model_name": model.name if model else None,
            "version_id": version.id if version else None,
            "version": version.version if version else None,
            "deployment_stage": version.deployment_stage if version else None,
            # Registry state and provider execution are not yet cryptographically
            # bound.  State that limitation instead of presenting a locator as
            # proof that this artifact executed.
            "execution_artifact_verified": False,
        },
    }


def _prepare_compatible_call(
    req: ChatCompletionsRequest,
    *,
    tenant_id: str,
    user_id: str,
    model_identity: ModelIdentity,
    executor: ExecutorProtocol,
    streaming: bool,
    messages: list[ChatMessageOut] | None = None,
    explanation_run_id: str | None = None,
) -> GovernedExecution:
    """Preflight the exact metered Engine, then use the shared call lifecycle."""
    # The route has already resolved the exact public Engine into this identity.
    # Check only the existing metering binding here; the kernel owns reservation.
    if inference_binding_for_engine(req.model) is None:
        raise_problem(
            status=503,
            type_slug="inference/provider-unmapped",
            detail="This inference Engine cannot be metered.",
        )
    try:
        return GovernedExecution.prepare(
            executor=executor,
            model_identity=model_identity,
            messages=messages if messages is not None else req.to_chat_messages(),
            tools=req.tools,
            tool_choice=req.tool_choice,
            parallel_tool_calls=req.parallel_tool_calls,
            response_format=req.response_format,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
            require_stream_capability=streaming,
            tenant_id=tenant_id,
            actor_user_id=user_id,
            thread_id=None,
            session_factory=SessionLocal,
            **({"explanation_run_id": explanation_run_id} if explanation_run_id else {}),
        )
    except ValueError:
        raise_problem(
            status=422,
            type_slug="inference/unsupported-capability",
            detail="The selected Engine cannot preserve the requested semantics.",
        )


async def execute_compatible_inference(
    req: ChatCompletionsRequest,
    *,
    tenant_id: str,
    user_id: str,
    model_identity: ModelIdentity,
    executor: ExecutorProtocol,
    messages: list[ChatMessageOut] | None = None,
    before_dispatch: Callable[[], None] | None = None,
    explanation_run_id: str | None = None,
    settle_explanation: Callable | None = None,
) -> tuple[ExecutionResult, UsageSnapshot]:
    """Execute one stateless request without adding another quota or tool path."""
    call = _prepare_compatible_call(
        req,
        tenant_id=tenant_id,
        user_id=user_id,
        model_identity=model_identity,
        executor=executor,
        streaming=False,
        messages=messages,
        explanation_run_id=explanation_run_id,
    )
    if before_dispatch is not None:
        try:
            before_dispatch()
        except BaseException:
            call.release_before_send(reason="dispatch_journal_failed")
            raise
    outcome = "cancelled"
    output_text = ""
    completed = False
    http_status = None
    failure_kind = None
    try:
        result = await call.execute()
        output_text = result.content + "".join(
            tool.function.arguments for tool in result.tool_calls
        )
        outcome = "answered" if result.content or result.tool_calls else "empty"
        if outcome == "empty":
            raise ExecutorRuntimeError(
                provider=model_identity.provider,
                variant=model_identity.variant,
                kind="empty_response",
            )
        completed = True
        return result, call.usage
    except ExecutorRuntimeError as exc:
        if outcome != "empty":
            outcome = "failed"
        http_status = exc.http_status
        failure_kind = exc.kind
        raise
    except Exception as exc:
        outcome = "failed"
        failure_kind = type(exc).__name__
        raise
    finally:
        callback = (partial(settle_explanation, result, call.usage)
                    if completed and explanation_run_id and settle_explanation else None)

        call.finish(
            outcome=outcome,
            output_text=output_text,
            completed=completed,
            http_status=http_status,
            failure_kind=failure_kind,
            **({"prepare_settlement": callback} if callback else {}),
        )


async def start_compatible_stream(
    req: ChatCompletionsRequest,
    *,
    tenant_id: str,
    user_id: str,
    model_identity: ModelIdentity,
    executor: ExecutorProtocol,
    messages: list[ChatMessageOut] | None = None,
) -> tuple[
    AsyncIterator[tuple[TokenFrame, UsageSnapshot]], UsageSnapshot, Callable[[], Awaitable[None]]
]:
    """Reserve before HTTP headers; settle when iteration ends or is cancelled."""
    call = _prepare_compatible_call(
        req,
        tenant_id=tenant_id,
        user_id=user_id,
        model_identity=model_identity,
        executor=executor,
        streaming=True,
        messages=messages,
    )

    async def frames() -> AsyncGenerator[tuple[TokenFrame, UsageSnapshot]]:
        outcome = "cancelled"
        output_parts: list[str] = []
        saw_proposal = False
        completed = False
        http_status = None
        failure_kind = None
        provider_frames = call.stream()
        try:
            async for frame in provider_frames:
                output_parts.append(frame.delta)
                for proposal in frame.tool_call_deltas:
                    saw_proposal = True
                    if proposal.function and proposal.function.arguments:
                        output_parts.append(proposal.function.arguments)
                if frame.done:
                    outcome = "answered" if any(output_parts) or saw_proposal else "empty"
                    if outcome == "empty":
                        raise ExecutorRuntimeError(
                            provider=model_identity.provider,
                            variant=model_identity.variant,
                            kind="empty_response",
                        )
                    completed = True
                yield frame, call.usage
            if not completed:
                outcome = "empty"
                failure_kind = "stream_ended_without_done"
        except ExecutorRuntimeError as exc:
            if outcome != "empty":
                outcome = "failed"
            http_status = exc.http_status
            failure_kind = exc.kind
            raise
        except Exception as exc:
            outcome = "failed"
            failure_kind = type(exc).__name__
            raise
        finally:
            try:
                await provider_frames.aclose()
            finally:
                call.finish(
                    outcome=outcome,
                    output_text="".join(output_parts),
                    completed=completed,
                    http_status=http_status,
                    failure_kind=failure_kind,
                )

    stream_frames = frames()

    async def close_stream() -> None:
        # StreamingResponse can be abandoned after reservation but before its
        # iterator starts, or while the provider iterator is suspended. Close
        # it first so settlement never precedes active provider deactivation.
        try:
            await stream_frames.aclose()
        finally:
            # For a never-started generator, its finally body never ran.
            # GovernedExecution.finish is idempotent on the started path.
            call.finish(
                outcome="cancelled",
                output_text="",
                completed=False,
                failure_kind="stream_not_started",
            )

    return stream_frames, call.usage, close_stream
