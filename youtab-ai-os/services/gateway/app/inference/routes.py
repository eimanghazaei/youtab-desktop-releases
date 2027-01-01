import asyncio
import json
from uuid import uuid4

from app.apikeys.dependencies import require_api_key
from app.apikeys.permissions import require_scope
from app.auth.dependencies import current_inference_principal, get_simorgh_principal
from app.cognitive.feature_flags import is_flag_enabled
from app.cognitive.model_router.models import ModelFamily, ModelIdentity
from app.core.problems import raise_problem
from app.engine_registry import DeploymentMode
from app.core.router import (
    CognitivePurpose,
    ProviderConfigurationError,
    assignable_engine_ids,
    require_inference_capable,
    resolve_assignable_engine,
    resolve_engine_id,
)
from app.inference.compat_wire import completion_response, stream_chunk, usage_chunk
from app.inference.schemas import ChatCompletionMessage, ChatCompletionsRequest, InferenceRequest
from app.inference.usage_gate import inference_binding_for_engine
from app.inference.service import (
    execute_compatible_inference,
    run_inference,
    start_compatible_stream,
)
from app.memory.http_authority import require_private_memory_workspace_http
from app.office.enums import WorkspaceCapability
from app.usage.contracts import UsageRefusalCode, UsageRefused
from app.youtab_chat.executors.protocol import ExecutorRuntimeError
from app.youtab_chat.executors.registry import ExecutorNotRegistered, lookup
from app.youtab_chat.explanation_queue import queue_for
from app.youtab_chat.usage_gate import raise_usage_problem
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.exc import SQLAlchemyError
from starlette.background import BackgroundTask
from typing import Literal

router = APIRouter(prefix="/v1", tags=["inference"])


class BusinessReadBody(BaseModel):
    """Request body for POST /v1/business-read — structured, no DSL string."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    workspace_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    tool_name: str = Field(min_length=3, max_length=64, pattern=r"^[a-z][a-z0-9._-]+$")
    source_id: str = Field(min_length=3, max_length=64, pattern=r"^[a-z][a-z0-9._-]+$")
    source_version: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    operation_id: str = Field(min_length=3, max_length=64, pattern=r"^[a-z][a-z0-9._-]+$")
    entity_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    language: Literal["en", "nl", "fa"] = "en"
    stream: bool = False


def _require_simorgh_enabled(tenant_id: str) -> None:
    try:
        enabled = is_flag_enabled(tenant_id, "simorgh_inference_enabled")
    except SQLAlchemyError:
        enabled = False
    if not enabled:
        raise_problem(status=503, type_slug="inference/simorgh-disabled", detail="The Simorgh profile is not enabled.")


def _admit_simorgh(tenant_id: str, *, needs_tools: bool = False, streaming: bool = False):
    """Admit model fallback through an already admitted physical Engine."""
    _require_simorgh_enabled(tenant_id)
    try:
        engine_id = resolve_engine_id(CognitivePurpose.INFERENCE)
    except ProviderConfigurationError:
        raise_problem(status=503, type_slug="inference/simorgh-engine-unavailable", detail="The Simorgh Engine assignment is unavailable.")
    engine, identity, executor = _admit_exact_engine_id(
        engine_id, needs_tools=needs_tools, streaming=streaming
    )
    if engine_id == "simorgh" or identity.variant.lower() == "simorgh":
        raise_problem(status=503, type_slug="inference/simorgh-recursive-engine", detail="A Brain profile cannot select itself as an Engine.")
    if engine.family == ModelFamily.ANTHROPIC.value:
        raise_problem(status=422, type_slug="inference/simorgh-wire-unsupported", detail="This profile requires a compatible inference executor.")
    return engine, identity, executor


@router.post("/inference/run")
async def inference_run(req: InferenceRequest, api_key=Depends(require_api_key)):
    require_scope(api_key, "chat:write")
    workspace = require_private_memory_workspace_http(
        principal_user_id=api_key.user_id,
        required_capabilities={WorkspaceCapability.WRITE_CONTENT},
    )

    try:
        return await run_inference(
            req,
            tenant_id=api_key.org_id,
            user_id=api_key.user_id,
            memory_workspace=workspace,
        )
    except UsageRefused as refused:
        raise_usage_problem(refused)


def _admit_exact_engine_id(
    engine_id: str, *, needs_tools: bool = False, streaming: bool = False
):
    """One exact Engine admission boundary shared by catalog and execution."""
    try:
        engine = resolve_assignable_engine(engine_id, purpose=CognitivePurpose.INFERENCE)
    except ProviderConfigurationError as error:
        # The activation journal itself being unavailable is an operational
        # failure. Unknown and non-admitted IDs share a non-disclosing 404.
        if error.reason == "activation_journal_unreadable":
            raise_problem(
                status=503,
                type_slug="inference/admission-unavailable",
                detail="Inference admission is unavailable.",
            )
        raise_problem(
            status=404,
            type_slug="inference/model-unavailable",
            detail="The requested inference model is unavailable.",
        )

    try:
        identity = ModelIdentity(
            provider=engine.provider_id,
            family=ModelFamily(engine.family),
            variant=engine.variant,
        )
        executor = lookup(identity)
        require_inference_capable(executor, purpose=CognitivePurpose.INFERENCE)
    except (ValueError, ExecutorNotRegistered, ProviderConfigurationError):
        raise_problem(
            status=503,
            type_slug="inference/executor-unavailable",
            detail="The selected inference executor is unavailable.",
        )

    if needs_tools and not engine.capabilities.tool_calling:
        raise_problem(
            status=422,
            type_slug="inference/tools-unsupported",
            detail="The selected inference model does not support tool proposals.",
        )
    if streaming and not engine.capabilities.semantic_streaming:
        raise_problem(
            status=422,
            type_slug="inference/stream-unsupported",
            detail="The selected inference model does not support streaming.",
        )
    return engine, identity, executor


def _admit_exact_engine(req: ChatCompletionsRequest):
    _, identity, executor = _admit_exact_engine_id(
        req.model,
        needs_tools=bool(req.tools) or any(
            message.role == "tool" or message.tool_calls for message in req.messages
        ),
        streaming=req.stream,
    )
    return identity, executor


def _cloud_explainer(engine) -> bool:
    return (
        engine.deployment_mode == DeploymentMode.CLOUD
        and engine.family != ModelFamily.ANTHROPIC.value
        and engine.variant.lower() != "simorgh"
        and inference_binding_for_engine(engine.engine_id) is not None
    )


def _admit_explainer(tenant_id: str, selection: str | None):
    if selection is None:
        # Preserve the policy-selected engine for existing non-Work clients.
        return _admit_simorgh(tenant_id)
    _require_simorgh_enabled(tenant_id)
    local = selection == "local"
    requested = "ollama.qwen3_5_9b" if local else selection
    engine, identity, executor = _admit_exact_engine_id(requested)
    eligible = (
        engine.deployment_mode == DeploymentMode.LOCAL and not engine.data_egress
        and engine.capabilities.structured_output
    ) if local else _cloud_explainer(engine)
    if engine.engine_id != requested or not eligible:
        raise HTTPException(422, detail="explanation_engine_unavailable")
    return engine, identity, executor


@router.get("/models")
def inference_models(
    principal: dict[str, str | None] = Depends(get_simorgh_principal),
    explanation_only: bool = False,
):
    """Exact Engine IDs this inference principal can submit on this wire."""
    if not principal.get("tenant_id") or not principal.get("user_id") or not principal.get("workspace_id"):
        raise_problem(
            status=401,
            type_slug="inference/principal-invalid",
            detail="The inference credential is invalid.",
        )
    if explanation_only:
        from app.inference.simorgh import organization_session, workspace_for

        if principal.get("customer_key_id") or not principal.get("session_id"):
            raise HTTPException(403, detail="inference_session_required")
        _require_simorgh_enabled(principal["tenant_id"])
        workspace_for(principal)
        if organization_session(principal):
            return JSONResponse({"object": "list", "purpose": "calculation_explanation", "data": []},
                                headers={"Cache-Control": "no-store"})
    if principal.get("customer_key_id"):
        candidates = []  # Customer keys cannot discover or invoke physical Engines.
    else:
        try:
            candidates = assignable_engine_ids(purpose=CognitivePurpose.INFERENCE)
        except ProviderConfigurationError:
            candidates = []  # Exact Code-First never consults the Engine journal.
    data = []
    for engine_id in candidates:
        try:
            engine, _, _ = _admit_exact_engine_id(engine_id)
        except HTTPException as error:
            if error.status_code in {404, 503}:
                continue  # An executor without the required wire cannot be advertised.
            raise
        if engine.family == ModelFamily.ANTHROPIC.value:
            continue  # This Runtime wire requires /v1/messages for Anthropic.
        if explanation_only and (engine.engine_id != engine_id or not _cloud_explainer(engine)):
            continue
        data.append({"id": engine_id, "object": "model"})
    if explanation_only:
        return JSONResponse({"object": "list", "purpose": "calculation_explanation", "data": data},
                            headers={"Cache-Control": "no-store"})
    try:
        _require_simorgh_enabled(principal["tenant_id"])
        from app.inference.simorgh import organization_session, workspace_for

        workspace_for(principal)
    except HTTPException as error:
        if principal.get("customer_key_id"):
            raise
        if error.status_code not in {401, 403, 503}:
            raise
    else:
        engine = None
        if not principal.get("customer_key_id") and not organization_session(principal):
            try:
                engine, _, _ = _admit_simorgh(principal["tenant_id"])
            except HTTPException as error:
                if error.status_code not in {404, 422, 503}:
                    raise
        data.append({"id": "simorgh", "object": "model", "owned_by": "youtab", "capabilities": {
            "external_tool_proposals": bool(engine and engine.capabilities.tool_calling),
            "streaming": bool(engine and engine.capabilities.semantic_streaming) or engine is None,
            "internal_managed_delegation": False,
            "code_first": "isolated_complete_arithmetic_requests",
            "model_fallback": engine is not None,
        }})
    return {"object": "list", "data": data}


def _explanation_owner(principal, workspace):
    return (
        principal["tenant_id"], principal["user_id"], principal["workspace_id"], principal["session_id"],
        workspace.membership_id, str(workspace.membership_generation),
        str(workspace.authorization_version), str(workspace.workspace_epoch),
    )


@router.get("/chat/completions/{run_id}/explanation")
@router.delete("/chat/completions/{run_id}/explanation")
async def calculation_explanation(
    run_id: str, request: Request,
    principal: dict[str, str | None] = Depends(get_simorgh_principal),
):
    """Only the live inference session that requested this explanation may inspect or cancel it."""
    from app.inference.simorgh import workspace_for

    if principal.get("customer_key_id") or not principal.get("session_id"):
        raise HTTPException(403, detail="inference_session_required")
    _require_simorgh_enabled(principal["tenant_id"])
    workspace = workspace_for(principal)
    queue = queue_for(request.app)
    job = queue.owned(run_id, _explanation_owner(principal, workspace))
    if job is None or not job.receipt:
        raise HTTPException(404, detail="explanation_not_found")
    if request.method == "DELETE":
        queue.cancel(job)
        await queue.wait(job)
    return JSONResponse(
        {"run_id": run_id, **job.receipt, **queue.status(job), "usage": job.usage},
        headers={"Cache-Control": "no-store"},
    )


@router.post("/chat/completions")
async def inference_chat_completions(
    req: ChatCompletionsRequest,
    principal: dict[str, str | None] = Depends(get_simorgh_principal),
    idempotency_key: str | None = Header(default=None),
    request: Request = None,
):
    """Stateless Runtime wire bridge over one existing admitted Engine."""
    tenant_id = principal["tenant_id"]
    user_id = principal["user_id"]
    if not tenant_id or not user_id:
        raise_problem(
            status=401,
            type_slug="inference/principal-invalid",
            detail="The inference credential is invalid.",
        )
    if req.explain_verified_calculation and not req.code_first_only and req.model != "simorgh":
        raise_problem(status=422, type_slug="inference/calculation-explanation-unavailable",
                      detail="Calculation explanation requires the Simorgh profile.")
    if req.model == "simorgh":
        if not principal.get("workspace_id") or (not principal.get("session_id") and not principal.get("customer_key_id")):
            raise_problem(status=401, type_slug="inference/principal-invalid", detail="The inference credential is invalid.")
        from app.inference.simorgh import (
            business_read_candidate, code_candidate, serve, serve_retail_business_read,
            organization_session, workspace_for,
        )

        _require_simorgh_enabled(tenant_id)
        from app.inference.simorgh import serve_signed_public_price
        from app.youtab_chat.schemas import is_public_price_objective

        if not req.code_first_only and not req.explain_verified_calculation and any(
            message.role == "user" and is_public_price_objective(message.content)
            for message in req.messages
        ):
            return await serve_signed_public_price(req, principal=principal, idempotency_key=idempotency_key)
        original_workspace = workspace_for(principal)
        candidate = code_candidate(req)
        if organization_session(principal):
            if candidate is None or req.tools or req.simorgh_export_formats:
                raise_problem(status=403, type_slug="inference/calculation-only",
                              detail="Shared sessions require an isolated calculation.")
            if req.explain_verified_calculation and not req.code_first_only:
                if req.explanation_engine_id not in (None, "local"):
                    raise_problem(status=403, type_slug="inference/local-explanation-required",
                                  detail="Shared calculations require a local explanation.")
                req = req.model_copy(update={"explanation_engine_id": "local"})
        # A request to explain a calculation must never turn an invalid
        # expression into a general model turn or a tool dispatch.
        if req.explain_verified_calculation and not req.code_first_only and candidate is None:
            raise_problem(status=422, type_slug="inference/calculation-explanation-unavailable",
                          detail="Cannot explain an invalid or unsupported calculation.")
        read_request = business_read_candidate(req) if principal.get("customer_key_id") else None
        if req.code_first_only and candidate is None and read_request is None:
            raise_problem(status=422, type_slug="inference/code-first-unavailable",
                          detail="This request is not an isolated complete Code-First task.")
        if principal.get("customer_key_id"):
            if principal.get("retail_billing_account_id") != tenant_id:
                raise_problem(status=403, type_slug="inference/retail-account-denied",
                              detail="Customer account binding is unavailable.")
            if idempotency_key is not None and (not (8 <= len(idempotency_key) <= 128) or not all(
                c.isascii() and (c.isalnum() or c in "_-") for c in idempotency_key
            )):
                raise_problem(status=400, type_slug="inference/idempotency-key-required",
                              detail="The supplied Idempotency-Key is invalid.")
            if read_request is not None:
                try:
                    return await serve_retail_business_read(
                        req, principal=principal, request=read_request,
                        idempotency_key=idempotency_key,
                    )
                except UsageRefused as refused:
                    status = {
                        UsageRefusalCode.RETAIL_CREDIT_INSUFFICIENT: 402,
                        UsageRefusalCode.IDEMPOTENCY_CONFLICT: 409,
                    }.get(refused.code, 503)
                    raise_problem(status=status, type_slug="inference/retail-refused",
                                  detail="The customer task could not be charged and completed.",
                                  limit_kind=refused.code.value)
        if candidate is None:
            engine, identity, executor = _admit_simorgh(
                tenant_id,
                needs_tools=bool(req.tools) or any(m.role == "tool" or m.tool_calls for m in req.messages),
                streaming=req.stream,
            )
        else:
            engine = identity = executor = None

        def admit_explanation_model():
            admitted, identity, executor = _admit_explainer(tenant_id, req.explanation_engine_id)
            return admitted.engine_id, identity, executor

        async def submit_explanation(view, result, source):
            from app.youtab_chat.verified_calculation_explanation import explain_verified_calculation

            def recheck():
                fresh = current_inference_principal(
                    user_id=user_id, tenant_id=tenant_id, session_id=principal["session_id"],
                    workspace_id=principal["workspace_id"], organization_id=principal.get("organization_id"),
                )
                if workspace_for(fresh) != original_workspace:
                    raise HTTPException(403, detail="workspace_authority_changed")

            async def generate():
                return await explain_verified_calculation(
                    view=view, result=result, source=source, tenant_id=tenant_id, user_id=user_id,
                    admit_model=admit_explanation_model,
                )

            queue = queue_for(request.app)
            job = await queue.submit(
                view.run_id, _explanation_owner(principal, original_workspace), generate, recheck,
                receipt={"result": result.content, "verification": view.verification,
                         "evidence_refs": list(view.evidence_refs)},
                durable=lambda: (view, result, source, req.explanation_engine_id,
                                  principal.get("organization_id"), None),
            )
            try:
                if not job.ready.done() and await request.is_disconnected():
                    queue.cancel(job)
            except asyncio.CancelledError:
                queue.cancel(job)
                raise
            return queue, job

        try:
            return await serve(
                req, principal=principal, engine=engine, identity=identity, executor=executor,
                idempotency_key=idempotency_key,
                submit_explanation=submit_explanation if (
                    req.explain_verified_calculation and not req.code_first_only
                    and candidate is not None and not principal.get("customer_key_id")
                ) else None,
            )
        except UsageRefused as refused:
            if principal.get("customer_key_id"):
                status = {
                    UsageRefusalCode.RETAIL_CREDIT_INSUFFICIENT: 402,
                    UsageRefusalCode.IDEMPOTENCY_CONFLICT: 409,
                    UsageRefusalCode.GOVERNANCE_UNAVAILABLE: 503,
                    UsageRefusalCode.ILLEGAL_TRANSITION: 503,
                }.get(refused.code, 429)
                raise_problem(status=status, type_slug="inference/retail-refused",
                              detail="The customer task could not be charged and completed.",
                              limit_kind=refused.code.value)
            raise_usage_problem(refused)
        except ExecutorRuntimeError:
            raise_problem(status=502, type_slug="inference/executor-error", detail="The inference provider could not complete this request.")
    if req.code_first_only:
        raise_problem(status=422, type_slug="inference/code-first-unavailable",
                      detail="Code-First is available only for the Simorgh profile.")
    if principal.get("customer_key_id"):
        raise_problem(status=404, type_slug="inference/model-unavailable",
                      detail="The requested inference model is unavailable.")
    model_identity, executor = _admit_exact_engine(req)
    completion_id = f"chatcmpl-{uuid4().hex}"

    try:
        if req.stream:
            frames, usage, close_stream = await start_compatible_stream(
                req,
                tenant_id=tenant_id,
                user_id=user_id,
                model_identity=model_identity,
                executor=executor,
            )

            async def events():
                first = True
                saw_terminal = False
                saw_output = False
                try:
                    async for frame, _ in frames:
                        saw_output = saw_output or bool(frame.delta or frame.tool_call_deltas)
                        if frame.done and not saw_output:
                            # An empty terminal frame is not a successful
                            # response, even if the executor said "stop".
                            continue
                        chunk = stream_chunk(
                            frame, model=req.model, completion_id=completion_id, first=first
                        )
                        first = False
                        saw_terminal = saw_terminal or frame.done
                        yield f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n"
                    if not saw_terminal:
                        # A truncated or empty provider stream cannot become a
                        # successful OpenAI completion merely because it ended.
                        return
                    if req.stream_options is not None and req.stream_options.include_usage:
                        final_usage = usage_chunk(
                            usage, model=req.model, completion_id=completion_id
                        )
                        if final_usage is not None:
                            yield f"data: {json.dumps(final_usage, separators=(',', ':'))}\n\n"
                    yield "data: [DONE]\n\n"
                finally:
                    # Close the provider iterator before the governed call is
                    # settled, including when a client disconnects mid-stream.
                    await close_stream()

            return StreamingResponse(
                events(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                background=BackgroundTask(close_stream),
            )

        result, usage = await execute_compatible_inference(
            req,
            tenant_id=tenant_id,
            user_id=user_id,
            model_identity=model_identity,
            executor=executor,
        )
        return completion_response(result, usage, model=req.model, completion_id=completion_id)
    except UsageRefused as refused:
        raise_usage_problem(refused)
    except ExecutorRuntimeError:
        raise_problem(
            status=502,
            type_slug="inference/executor-error",
            detail="The inference provider could not complete this request.",
        )


@router.post("/business-read")
async def inference_business_read(
    body: BusinessReadBody,
    principal: dict[str, str | None] = Depends(get_simorgh_principal),
    idempotency_key: str | None = Header(default=None),
):
    """Structured customer read — schema-first alternative to the regex DSL.

    Accepts ``StructuredBusinessRead`` fields as JSON instead of requiring
    the caller to construct the exact natural-language DSL string.  Auth,
    billing reserve/settle and proof verification are identical to the
    ``/v1/chat/completions`` business-read path; only the admission gate
    changes from regex to schema validation.
    """
    from app.inference.simorgh import serve_retail_business_read
    from app.youtab_chat.schemas import StructuredBusinessRead

    if not principal.get("customer_key_id"):
        raise_problem(status=403, type_slug="inference/customer-key-required",
                      detail="This endpoint requires a customer API key.")
    if not principal.get("workspace_id"):
        raise_problem(status=401, type_slug="inference/principal-invalid",
                      detail="The inference credential is invalid.")
    if principal.get("retail_billing_account_id") != principal.get("tenant_id"):
        raise_problem(status=403, type_slug="inference/retail-account-denied",
                      detail="Customer account binding is unavailable.")
    if idempotency_key is not None and (
        not (8 <= len(idempotency_key) <= 128)
        or not all(c.isascii() and (c.isalnum() or c in "_-") for c in idempotency_key)
    ):
        raise_problem(status=400, type_slug="inference/idempotency-key-required",
                      detail="The supplied Idempotency-Key is invalid.")
    _require_simorgh_enabled(principal["tenant_id"])

    read_request = StructuredBusinessRead(
        workspace_id=body.workspace_id,
        tool_name=body.tool_name,
        source_id=body.source_id,
        source_version=body.source_version,
        operation_id=body.operation_id,
        entity_id=body.entity_id,
        language=body.language,
    )
    req = ChatCompletionsRequest(
        model="simorgh",
        messages=[ChatCompletionMessage(role="user", content=read_request.exact_request_text())],
        stream=body.stream,
    )
    try:
        return await serve_retail_business_read(
            req, principal=principal, request=read_request,
            idempotency_key=idempotency_key,
        )
    except UsageRefused as refused:
        status_code = {
            UsageRefusalCode.RETAIL_CREDIT_INSUFFICIENT: 402,
            UsageRefusalCode.IDEMPOTENCY_CONFLICT: 409,
        }.get(refused.code, 503)
        raise_problem(status=status_code, type_slug="inference/retail-refused",
                      detail="The customer task could not be charged and completed.",
                      limit_kind=refused.code.value)
