"""Stateless native wire inside the existing Brain, never another agent loop."""

import asyncio
import json
import logging
import re
import time
from hashlib import sha256
from uuid import uuid4

from app.auth.dependencies import require_current_customer_key
from app.brain import BrainRequest, Principal, get_brain
from app.brain.chat_bridge import decision_for_chat, with_recalled_memory
from app.brain.contracts import FailureKind
from app.commerce.admin_service import PRODUCT_ID
from app.core.problems import raise_problem
from app.db.database import SessionLocal
from app.inference.compat_wire import completion_response, stream_chunk, usage_chunk
from app.inference.service import execute_compatible_inference, start_compatible_stream
from app.inference.simorgh_translation import arithmetic_translation_schema, is_arithmetic_proposal
from app.memory.http_authority import require_private_memory_workspace_http
from app.office.authorization import WorkspacePolicySnapshot, resolve_business_read_scope, resolve_workspace_scope
from app.office.enums import WorkspaceCapability, WorkspaceKind
from app.office.errors import WorkspaceAccessDeniedError
from app.usage.contracts import CODE_FIRST_ROUTE_ID, ProviderUsage, UsageRefusalCode, UsageRefused, UsageSource
from app.usage.reservation import fail, reserve, settle_retail_model_turn, settle_verified_code
from app.youtab_chat.capability_routing import sovereignty_class_for_identity
from app.youtab_chat.usage_gate import profile_id_for_engine
from app.youtab_chat.code_first import (
    calculate,
    calculation_provenance,
    isolated_user_history,
    requests_explicit_calculation,
)
from app.youtab_chat.executors.protocol import TokenFrame
from app.youtab_chat.personality.injector import prepend_system_directives
from app.youtab_chat.result_writer import ResultWritingOptions, write_result
from app.youtab_chat.verified_calculation_explanation import calculation_result_view
from fastapi.responses import StreamingResponse
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError
from starlette.background import BackgroundTask


def _metadata(turn, result):
    if not turn.is_durably_closed:
        raise_problem(
            status=503,
            type_slug="inference/evidence-unavailable",
            detail="The Brain outcome could not be recorded.",
        )
    return calculation_result_view(turn, result)


def organization_session(principal):
    return bool(principal.get("organization_id") and principal.get("session_id")
                and not principal.get("customer_key_id"))


def workspace_for(principal):
    """The same fresh native authority check for discovery and execution."""
    if not principal.get("session_id") and not principal.get("customer_key_id"):
        raise_problem(
            status=401,
            type_slug="inference/principal-invalid",
            detail="The inference credential is invalid.",
        )
    if principal.get("organization_id"):
        try:
            with SessionLocal() as db:
                if organization_session(principal):
                    # The calculation path never grants a customer key or a private memory scope.
                    from app.db.user_models import ROLE_OPERATOR, ROLE_TENANT_ADMIN, User

                    user = db.get(User, principal["user_id"])
                    if user is None or user.role not in (ROLE_OPERATOR, ROLE_TENANT_ADMIN):
                        raise WorkspaceAccessDeniedError("workspace_not_found")
                    workspace = resolve_business_read_scope(
                        db, principal_user_id=principal["user_id"], workspace_locator=principal["workspace_id"])
                else:
                    workspace = resolve_workspace_scope(
                        db, principal_user_id=principal["user_id"],
                        workspace_locator=principal["workspace_id"],
                        policy=WorkspacePolicySnapshot(frozenset(), frozenset(), frozenset()),
                    )
        except (WorkspaceAccessDeniedError, ValidationError):
            raise_problem(status=403, type_slug="inference/workspace-mismatch",
                          detail="The organization workspace is unavailable.")
        except SQLAlchemyError:
            raise_problem(status=503, type_slug="inference/workspace-unavailable",
                          detail="Workspace authority is unavailable.")
        if workspace.workspace_kind is not WorkspaceKind.ORGANIZATION:
            raise_problem(status=403, type_slug="inference/workspace-mismatch",
                          detail="The organization workspace is unavailable.")
    else:
        workspace = require_private_memory_workspace_http(
            principal_user_id=principal["user_id"],
            required_capabilities={WorkspaceCapability.READ_CONTENT, WorkspaceCapability.WRITE_CONTENT},
        )
    if (
        workspace.tenant_id != principal["tenant_id"]
        or workspace.workspace_id != principal["workspace_id"]
    ):
        raise_problem(
            status=403,
            type_slug="inference/workspace-mismatch",
            detail="This profile requires the authenticated workspace.",
        )
    return workspace


def code_candidate(req) -> str | None:
    """The same whole-request admission used before and inside the Brain turn."""
    history = req.to_chat_messages()
    if len(history) != 1 or not isolated_user_history(history, history[0].content or ""):
        return None
    if req.tool_choice not in (None, "auto", "none"):
        return None
    if req.response_format is not None and req.response_format.type != "text":
        return None
    answer = calculate(history[0].content)
    if answer is None and not req.tools and requests_explicit_calculation(history[0].content):
        raise_problem(
            status=422,
            type_slug="inference/code-first-unavailable",
            detail="The calculation is invalid or outside the supported Code-First grammar.",
        )
    if answer is not None and req.max_tokens is not None and len(answer) > req.max_tokens:
        return None
    return answer


def business_read_candidate(req):
    """Admit only the existing canonical single-read command on the standard wire."""
    from app.youtab_chat.schemas import StructuredBusinessRead

    history = req.to_chat_messages()
    if (len(history) != 1 or not isolated_user_history(history, history[0].content or "")
            or req.tools or req.tool_choice not in (None, "auto", "none")
            or req.response_format is not None and req.response_format.type != "text"):
        return None
    return StructuredBusinessRead.from_text(history[0].content)


def _lower_translated_calculation(req, *, turn, principal, content, has_tools=False):
    """Existing model -> source admission -> existing exact calculator/Brain.

    Preserve typed/native tool proposals and explicit response-format contracts.
    No model may replace the original utterance, history or authorization.
    """
    from app.youtab_chat.code_first import translated_calculation

    if not is_arithmetic_proposal(req, content, has_tools=has_tools):
        return content
    try:
        if (turn.request.has_attachments
                or not isolated_user_history(req.to_chat_messages(), turn.request.utterance)):
            raise ValueError("translation_context_not_isolated")
        if workspace_for(principal) != turn.request.memory_workspace:
            raise_problem(status=403, type_slug="inference/workspace-mismatch",
                          detail="Workspace authority changed before execution.")
        verified = translated_calculation(turn.request.utterance, content)
        if verified is None:
            return content
        turn.note_translated_code_verified(proposal=content, response=verified[1])
        return verified[1]
    except ValueError:
        raise_problem(status=422, type_slug="inference/translation-unavailable",
                      detail="The proposed calculation could not be independently aligned to the complete original request.")


async def serve_retail_business_read(req, *, principal, request, idempotency_key):
    """Reuse the canonical registered reader; publish only after earned settlement."""
    from app.youtab_chat.deps import ConversationRepoFactory, MessageRepoFactory
    from app.youtab_chat.endpoint import _sse_business_read_stream

    if not principal.get("organization_id") or request.workspace_id != principal["workspace_id"]:
        raise_problem(status=403, type_slug="inference/business-read-workspace-denied",
                      detail="The registered business workspace is unavailable.")
    # Preserve the authenticated utterance, including financial scope. A
    # canonical rendering is a clarification, never a substitute for intent.
    history = req.to_chat_messages()
    original = history[0].content if len(history) == 1 else None
    if (not original or not isolated_user_history(history, original)
            or not request.matches_original(original)):
        raise_problem(status=422, type_slug="inference/business-read-intent-mismatch",
                      detail="The complete original request does not match this registered read.")
    workspace = workspace_for(principal)
    thread = await ConversationRepoFactory().create_thread(
        tenant_id=principal["tenant_id"], owner_user_id=principal["user_id"],
        title="Simorgh business read", thread_id=None,
    )
    saved = await MessageRepoFactory().persist_user_message(
        tenant_id=principal["tenant_id"], thread_id=thread.thread_id,
        content=original, actor_user_id=principal["user_id"],
    )
    turn = get_brain().begin(BrainRequest(
        request_id=uuid4().hex,
        principal=Principal(tenant_id=principal["tenant_id"], user_id=principal["user_id"],
                            customer_key_id=principal["customer_key_id"], surface="inference"),
        utterance=original, thread_id=thread.thread_id,
        memory_workspace=workspace, memory_workspace_required=True,
    ))
    verified = {}
    async with turn.guarded_setup():
        await turn.prepare(history_message_count=0, recall_memory=False)
        reservation_id = _reserve_retail_code(turn, principal, idempotency_key)

        def settle(result, response):
            _settle_retail_code(turn, result, principal, reservation_id)
            verified.update(result=result, response=response)

        try:
            async for _ in _sse_business_read_stream(
                turn=turn, request=request, user=principal, exact=saved.sequence == 0,
                on_verified=settle,
            ):
                pass
        finally:
            if not verified:
                with SessionLocal() as db:
                    fail(db, reservation_id=reservation_id,
                         billing_account_id=principal["retail_billing_account_id"],
                         reason_code="business_read_not_proven")
                    db.commit()
    if not verified:
        raise_problem(status=503, type_slug="inference/business-read-not-proven",
                      detail="The customer read was not independently verified and charged.")
    response = verified["response"]
    proof = verified["result"].task_proof
    metadata = {
        "run_id": turn.brain_run_id, "verification": "verified",
        "capability": "business.read", "thread_id": thread.thread_id,
        "source_receipt_sha256": proof.primary_receipt_sha256,
        "readback_receipt_sha256": proof.readback_receipt_sha256,
        "report": write_result(
            request=turn.request, result=verified["result"], trace=turn.trace(),
            options=ResultWritingOptions(language=request.language,
                                         export_formats=tuple(req.simorgh_export_formats)),
        ).model_dump(mode="json"),
    }
    completion_id = f"chatcmpl-{uuid4().hex}"
    if not req.stream:
        return {
            "id": completion_id, "object": "chat.completion", "created": int(time.time()),
            "model": req.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": response},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "simorgh_result": metadata,
        }

    async def events():
        for offset in range(0, len(response), 4096):
            chunk = stream_chunk(TokenFrame(delta=response[offset:offset + 4096]),
                                 model=req.model, completion_id=completion_id,
                                 first=offset == 0)
            yield f"data: {json.dumps(chunk)}\n\n"
        chunk = stream_chunk(TokenFrame(done=True, finish_reason="stop"),
                             model=req.model, completion_id=completion_id,
                             first=not response)
        chunk["simorgh_result"] = metadata
        yield f"data: {json.dumps(chunk)}\n\n"
        if req.stream_options and req.stream_options.include_usage:
            yield f"data: {json.dumps({'id': completion_id, 'object': 'chat.completion.chunk', 'model': req.model, 'choices': [], 'usage': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


async def serve_signed_public_price(req, *, principal, idempotency_key):
    """Use the existing employee runs API from the installed Work compatibility surface."""

    from app.agents import engine_delegate
    from app.agents.runtime_connector import managed_transport_enabled
    from app.core.settings import get_settings
    from app.db.brain_models import BrainRun, BrainTraceEventRow
    from app.youtab_chat.schemas import PUBLIC_PRICE_OBJECTIVE, PUBLIC_PRICE_OPERATION
    from sqlalchemy import select

    configured_agent = get_settings().chat_delegation_agent.strip()
    if (not managed_transport_enabled() or not configured_agent or not principal.get("session_id")
            or principal.get("customer_key_id") or req.tools or req.code_first_only
            or req.simorgh_export_formats or req.tool_choice not in (None, "auto", "none")
            or req.response_format is not None or len(req.messages) != 1
            or req.messages[0].role != "user" or req.messages[0].content != PUBLIC_PRICE_OBJECTIVE):
        raise_problem(status=403, type_slug="inference/public-web-scope-denied",
                      detail="Public price lookup requires a single isolated authorized employee turn.")
    run = await engine_delegate.create_run(
        principal, agent=configured_agent, task=PUBLIC_PRICE_OBJECTIVE, engine="eco.v01",
        idempotency_key=idempotency_key, max_runtime_seconds=210,
    )
    run_id = run["run_id"]

    async def verified_answer():
        deadline = time.monotonic() + 210
        while time.monotonic() < deadline:
            current = await engine_delegate.get_run(principal, run_id)
            if current.get("status") == "completed":
                brain_id = current.get("verified_brain_run_id")
                value = current.get("result")
                if isinstance(brain_id, str) and isinstance(value, str):
                    with SessionLocal() as db:
                        brain = db.get(BrainRun, brain_id)
                        if (brain is not None and brain.outcome == "completed"
                                and (brain.tenant_id, brain.user_id) == (principal["tenant_id"], principal["user_id"])):
                            events = dict(db.execute(select(BrainTraceEventRow.step, BrainTraceEventRow.detail)
                                .where(BrainTraceEventRow.brain_run_id == brain_id,
                                       BrainTraceEventRow.step.in_(("business_read_verified", "run_closed")))).all())
                            proof = events.get("run_closed", {}).get("task_proof", {})
                            provenance = events.get("business_read_verified", {}).get("public_price_provenance")
                            if (proof.get("operation_id") == PUBLIC_PRICE_OPERATION
                                    and proof.get("workspace_id") == principal["workspace_id"]
                                    and proof.get("account_session_id") == principal["session_id"]
                                    and proof.get("request_sha256") == sha256(PUBLIC_PRICE_OBJECTIVE.encode()).hexdigest()
                                    and proof.get("response_sha256") == sha256(value.encode()).hexdigest()
                                    and isinstance(provenance, dict)):
                                row = json.loads(value)["rows"][0]
                                return json.dumps({**row, "observed_at_utc": provenance["source"]["fetched_at_utc"],
                                                   "independent_source_url": provenance["readback"]["source_url"],
                                                   "independent_observed_at_utc": provenance["readback"]["fetched_at_utc"],
                                                   "brain_run_id": brain_id}, ensure_ascii=False)
                break
            if current.get("status") in {"failed", "blocked", "cancelled", "abandoned"}:
                break
            await asyncio.sleep(1)
        return None

    completion_id = f"chatcmpl-{uuid4().hex}"
    if not req.stream:
        answer = await verified_answer()
        if answer is None:
            raise_problem(status=503, type_slug="inference/public-price-unverified",
                          detail="The signed public price run has no verified result.")
        return {"id": completion_id, "object": "chat.completion", "created": int(time.time()),
                "model": req.model, "choices": [{"index": 0, "message": {"role": "assistant", "content": answer},
                                                "finish_reason": "stop"}]}

    async def events():
        task = asyncio.create_task(verified_answer())
        try:
            while not task.done():
                done, _ = await asyncio.wait({task}, timeout=5)
                if not done:
                    yield ": waiting for verified agent result\n\n"
            answer = task.result()
            if answer is None:
                yield "data: " + json.dumps({"error": {"message": "Public price could not be independently verified.",
                                                         "code": "public_price_unverified"}}) + "\n\n"
                return
            yield "data: " + json.dumps(stream_chunk(TokenFrame(delta=answer), model=req.model,
                                                     completion_id=completion_id, first=True)) + "\n\n"
            yield "data: " + json.dumps(stream_chunk(TokenFrame(done=True, finish_reason="stop"), model=req.model,
                                                     completion_id=completion_id)) + "\n\n"
            yield "data: [DONE]\n\n"
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _reserve_retail_code(turn, principal, idempotency_key: str | None) -> str:
    # The key identity and account arrive only from the server's authenticated principal.
    key = f"{principal['customer_key_id']}:{idempotency_key or turn.request.request_id}"
    digest = sha256(key.encode()).hexdigest()
    try:
        with SessionLocal() as db:
            require_current_customer_key(db, principal)
            hold = reserve(
                db,
                billing_account_id=principal["retail_billing_account_id"],
                tenant_id=principal["tenant_id"],
                product_id=PRODUCT_ID,
                principal_user_id=principal["user_id"],
                profile_id=CODE_FIRST_ROUTE_ID,
                operation="chat",
                estimated_usage=ProviderUsage(),
                engine_id=CODE_FIRST_ROUTE_ID,
                idempotency_key=digest,
                correlation_id=turn.brain_run_id,
                retail_required=True,
                retail_code_only=True,
            )
            if hold.replayed:
                raise_problem(status=409, type_slug="inference/retail-replay",
                              detail="This task was already submitted.")
            db.commit()
            return hold.reservation_id
    except SQLAlchemyError:
        raise_problem(status=503, type_slug="inference/retail-ledger-unavailable",
                      detail="Customer billing is unavailable.")


def _settle_retail_code(turn, terminal, principal, reservation_id: str) -> None:
    try:
        with SessionLocal() as db:
            require_current_customer_key(db, principal)
            settle_verified_code(
                db,
                reservation_id=reservation_id,
                billing_account_id=principal["retail_billing_account_id"],
                request=turn.request,
                result=terminal,
            )
            db.commit()
    except SQLAlchemyError:
        raise_problem(status=503, type_slug="inference/retail-ledger-unavailable",
                      detail="Customer billing is unavailable.")


def _estimate_model_usage(req, messages) -> ProviderUsage:
    input_chars = sum(len(m.get("content") or "" if isinstance(m, dict) else m.content or "") for m in messages)
    output_est = req.max_tokens or 8192
    # When max_tokens is unset, allow the same budget for reasoning so that
    # reasoning-capable engines producing up to 2*8192 combined tokens do not
    # exceed the hold at settlement (settle_retail_model_turn checks
    # completion_tokens <= output_tokens + reasoning_tokens).
    # When max_tokens is explicit the provider counts reasoning within that cap.
    reasoning_est = 0 if req.max_tokens is not None else output_est
    return ProviderUsage(
        uncached_input_tokens=max(512, input_chars // 3),
        output_tokens=output_est,
        reasoning_tokens=reasoning_est,
        source=UsageSource.ESTIMATED,
    )



def _reserve_retail_model(turn, principal, idempotency_key: str | None, engine_id: str, estimated_usage: ProviderUsage) -> str:
    resolved_profile = profile_id_for_engine(engine_id)
    if resolved_profile is None:
        raise UsageRefused(
            UsageRefusalCode.GOVERNANCE_UNAVAILABLE,
            f"No billing profile found for engine {engine_id!r}",
            engine_id=engine_id,
        )
    key = f"{principal['customer_key_id']}:{idempotency_key or turn.request.request_id}"
    digest = sha256(key.encode()).hexdigest()
    try:
        with SessionLocal() as db:
            require_current_customer_key(db, principal)
            hold = reserve(
                db,
                billing_account_id=principal["retail_billing_account_id"],
                tenant_id=principal["tenant_id"],
                product_id=PRODUCT_ID,
                principal_user_id=principal["user_id"],
                profile_id=resolved_profile,
                operation="chat",
                estimated_usage=estimated_usage,
                engine_id=engine_id,
                idempotency_key=digest,
                correlation_id=turn.brain_run_id,
                retail_required=True,
                retail_code_only=False,
            )
            if hold.replayed:
                raise_problem(status=409, type_slug="inference/retail-replay",
                              detail="This task was already submitted.")
            db.commit()
            return hold.reservation_id
    except SQLAlchemyError:
        raise_problem(status=503, type_slug="inference/retail-ledger-unavailable",
                      detail="Customer billing is unavailable.")


def _settle_retail_model(turn, content: str, principal, reservation_id: str, estimated_usage: ProviderUsage) -> None:
    try:
        with SessionLocal() as db:
            require_current_customer_key(db, principal)
            settle_retail_model_turn(
                db,
                reservation_id=reservation_id,
                billing_account_id=principal["retail_billing_account_id"],
                request=turn.request,
                estimated_usage=estimated_usage,
                candidate_response=content,
            )
            db.commit()
    except SQLAlchemyError:
        raise_problem(status=503, type_slug="inference/retail-ledger-unavailable",
                      detail="Customer billing is unavailable.")


def _fail_retail_model(reservation_id: str, principal) -> None:
    try:
        with SessionLocal() as db:
            fail(
                db,
                reservation_id=reservation_id,
                billing_account_id=principal["retail_billing_account_id"],
            )
            db.commit()
    except Exception:
        pass


async def serve(
    req, *, principal, engine, identity, executor, idempotency_key: str | None = None,
    submit_explanation=None,
):
    """One Brain turn, existing governed call, original typed context and wire."""
    workspace = workspace_for(principal)
    if organization_session(principal) and (engine is not None or req.tools or code_candidate(req) is None):
        raise_problem(status=403, type_slug="inference/calculation-only",
                      detail="Shared sessions require an isolated calculation.")
    history = req.to_chat_messages()
    latest_user = next((m for m in reversed(history) if m.role == "user"), None)
    if latest_user is None:
        raise_problem(
            status=422,
            type_slug="inference/user-intent-required",
            detail="This Brain profile requires a user task in the supplied history.",
        )
    turn = get_brain().begin(
        BrainRequest(
            request_id=uuid4().hex,
            principal=Principal(
                tenant_id=principal["tenant_id"],
                user_id=principal["user_id"],
                session_id=principal.get("session_id"),
                customer_key_id=principal.get("customer_key_id"),
                surface="inference",
            ),
            utterance=latest_user.content or "",
            native_history=tuple(history),
            has_attachments=any(getattr(m, "content_parts", ()) or m.image_urls or m.files for m in history),
            memory_workspace=workspace,
            memory_workspace_required=True,
        )
    )
    completion_id = f"chatcmpl-{uuid4().hex}"
    async with turn.guarded_setup():
        code_answer = code_candidate(req) if isolated_user_history(history, turn.request.utterance) else None
        if code_answer is None and engine is None:
            raise_problem(
                status=503,
                type_slug="inference/simorgh-engine-unavailable",
                detail="The Simorgh Engine assignment is unavailable.",
            )
        await turn.prepare(
            history_message_count=len(history),
            recall_memory=code_answer is None and bool(turn.request.utterance.strip()),
        )
        if code_answer is not None:
            reservation_id = None
            if principal.get("customer_key_id"):
                if not principal.get("retail_billing_account_id"):
                    raise_problem(status=503, type_slug="inference/retail-context-unavailable",
                                  detail="Customer billing context is unavailable.")
                reservation_id = _reserve_retail_code(turn, principal, idempotency_key)
            turn.note_code_verified(capability=calculation_provenance(turn.request.utterance)[0], response=code_answer)
            terminal = await turn.complete(code_answer, persist_memory=False)
            if reservation_id is not None:
                _settle_retail_code(turn, terminal, principal, reservation_id)
            view = _metadata(turn, terminal)
            metadata = view.model_dump(mode="json")
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            job = None
            if submit_explanation is not None and not req.code_first_only:
                try:
                    queue, job = await submit_explanation(view, terminal, turn.request.utterance)
                    metadata.update(queue.status(job))
                    usage = job.usage
                except Exception as exc:
                    # A failed optional submission cannot invalidate a durable calculation.
                    logging.getLogger(__name__).warning("explanation submission failed kind=%s", type(exc).__name__)
                    metadata["explanation_status"] = "unavailable"
            if not req.stream:
                return {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": req.model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": code_answer},
                                 "finish_reason": "stop"}],
                    "usage": usage,
                    "simorgh_result": metadata,
                }

            async def code_events():
                try:
                    async for frame in code_frames():
                        yield frame
                except (GeneratorExit, asyncio.CancelledError):
                    if job is not None:
                        queue.cancel(job)
                    raise

            async def code_frames():
                chunk = stream_chunk(
                    TokenFrame(delta=code_answer, done=True, finish_reason="stop"),
                    model=req.model,
                    completion_id=completion_id,
                    first=True,
                )
                chunk["simorgh_result"] = metadata
                yield f"data: {json.dumps(chunk)}\n\n"
                if req.stream_options and req.stream_options.include_usage and usage is not None:
                    chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "model": req.model,
                        "choices": [],
                        "usage": usage,
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                code_events(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        # Preserve every caller directive/role/tool exchange and native part.
        # Memory remains evidence after the full platform/client directive prefix.
        messages = with_recalled_memory(prepend_system_directives(history), turn.recalled_block())
        sovereignty = sovereignty_class_for_identity(identity)
        if sovereignty is None:
            raise_problem(
                status=503,
                type_slug="inference/sovereignty-unavailable",
                detail="The Engine's authoritative sovereignty is unavailable.",
            )
        turn.decide(
            decision_for_chat(
                identity=identity, sovereignty_class=sovereignty.value, substituted=False
            )
        )
        physical_request = req.model_copy(update={"model": engine.engine_id})
        schema = arithmetic_translation_schema(
            req, engine=engine, history=history, utterance=turn.request.utterance,
        )
        if schema is not None:
            from app.youtab_chat.executors.protocol import JsonSchemaDefinition, JsonSchemaFormat

            physical_request = physical_request.model_copy(update={"response_format": JsonSchemaFormat(
                type="json_schema", json_schema=JsonSchemaDefinition(name="simorgh_arithmetic_translation", schema=schema),
            )})
        model_reservation_id = None
        model_estimated_usage = None
        if principal.get("customer_key_id"):
            if not principal.get("retail_billing_account_id"):
                raise_problem(status=503, type_slug="inference/retail-context-unavailable",
                              detail="Customer billing context is unavailable.")
            model_estimated_usage = _estimate_model_usage(req, messages)
            model_reservation_id = _reserve_retail_model(
                turn, principal, idempotency_key, engine.engine_id, model_estimated_usage
            )
        if not req.stream:
            try:
                result, usage = await execute_compatible_inference(
                    physical_request,
                    tenant_id=principal["tenant_id"],
                    user_id=principal["user_id"],
                    model_identity=identity,
                    executor=executor,
                    messages=messages,
                    before_dispatch=turn.note_engine_invoked,
                )
                if usage.reported and not usage.estimated:
                    turn.note_model_usage(engine_id=engine.engine_id, usage=usage)
                content = _lower_translated_calculation(
                    req, turn=turn, principal=principal, content=result.content,
                    has_tools=bool(result.tool_calls) or result.finish_reason != "stop",
                )
                result = result.model_copy(update={"content": content})
                terminal = await turn.complete(
                    result.content,
                    persist_memory=not result.tool_calls and result.finish_reason == "stop",
                )
            except UsageRefused as refused:
                if model_reservation_id is not None:
                    _fail_retail_model(model_reservation_id, principal)
                await turn.refuse(FailureKind.ENGINE_NOT_EXECUTABLE, refused.code.value)
                raise
            except Exception:
                if model_reservation_id is not None:
                    _fail_retail_model(model_reservation_id, principal)
                raise
            if model_reservation_id is not None:
                try:
                    _settle_retail_model(turn, result.content or "", principal,
                                         model_reservation_id, model_estimated_usage)
                except Exception:
                    _fail_retail_model(model_reservation_id, principal)
                    raise
            output = completion_response(
                result, usage, model=req.model, completion_id=completion_id
            )
            output["simorgh_result"] = _metadata(turn, terminal).model_dump(mode="json")
            return output

        try:
            frames, usage, close_provider = await start_compatible_stream(
                physical_request,
                tenant_id=principal["tenant_id"],
                user_id=principal["user_id"],
                model_identity=identity,
                executor=executor,
                messages=messages,
            )
        except UsageRefused as refused:
            if model_reservation_id is not None:
                _fail_retail_model(model_reservation_id, principal)
            await turn.refuse(FailureKind.ENGINE_NOT_EXECUTABLE, refused.code.value)
            raise
        except Exception:
            if model_reservation_id is not None:
                _fail_retail_model(model_reservation_id, principal)
            raise

        async def close_stream():
            try:
                await close_provider()
            finally:
                turn.close_if_open_sync()

        async def model_events():
            first = True
            parts = []
            proposals = False
            terminal_frame = None
            # Buffer non-terminal chunks until settlement when billing is active.
            # This prevents the client receiving content before the hold is confirmed.
            # Model text may contain a DSL proposal. Do not publish it until
            # source alignment, authorization, verification and closure succeed.
            buffered_chunks: list[str] | None = []
            try:
                turn.note_engine_invoked()
                async for frame, _ in frames:
                    parts.append(frame.delta)
                    proposals = proposals or bool(frame.tool_call_deltas)
                    if frame.done:
                        terminal_frame = frame
                        continue  # Settlement and Brain closure precede the terminal wire frame.
                    chunk_str = f"data: {json.dumps(stream_chunk(frame, model=req.model, completion_id=completion_id, first=first))}\n\n"
                    if buffered_chunks is not None:
                        buffered_chunks.append(chunk_str)
                    else:
                        yield chunk_str
                    first = False
                if terminal_frame is None:
                    raise RuntimeError("native_stream_without_terminal")
                if usage.reported and not usage.estimated:
                    turn.note_model_usage(engine_id=engine.engine_id, usage=usage)
                original_content = "".join(parts)
                content = _lower_translated_calculation(
                    req, turn=turn, principal=principal, content=original_content,
                    has_tools=proposals or terminal_frame.finish_reason != "stop",
                )
                if content != original_content:
                    parts = [content]
                    buffered_chunks = [f"data: {json.dumps(stream_chunk(TokenFrame(delta=content), model=req.model, completion_id=completion_id, first=True))}\n\n"]
                    terminal_frame = terminal_frame.model_copy(update={"delta": "", "tool_call_deltas": []})
                    first = False
                terminal = await turn.complete(
                    "".join(parts),
                    persist_memory=not proposals and terminal_frame.finish_reason == "stop",
                )
                if model_reservation_id is not None:
                    try:
                        _settle_retail_model(turn, "".join(parts), principal,
                                             model_reservation_id, model_estimated_usage)
                    except Exception:
                        _fail_retail_model(model_reservation_id, principal)
                        raise
                metadata = _metadata(turn, terminal).model_dump(mode="json")
                # Closure, verification and any settlement precede publication.
                for buffered in buffered_chunks:
                    yield buffered
                chunk = stream_chunk(
                    terminal_frame, model=req.model, completion_id=completion_id, first=first
                )
                chunk["simorgh_result"] = metadata
                yield f"data: {json.dumps(chunk)}\n\n"
                if req.stream_options and req.stream_options.include_usage:
                    chunk = usage_chunk(usage, model=req.model, completion_id=completion_id)
                    if chunk is not None:
                        yield f"data: {json.dumps(chunk)}\n\n"
                yield "data: [DONE]\n\n"
            except Exception as exc:
                if model_reservation_id is not None:
                    _fail_retail_model(model_reservation_id, principal)
                if not turn.is_durably_closed:
                    await turn.close_from_exception(exc)
                yield 'data: {"error":{"type":"api_error","code":"simorgh_incomplete","message":"The Brain could not complete this stream."}}\n\n'
            finally:
                await close_stream()

        return StreamingResponse(
            model_events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            background=BackgroundTask(close_stream),
        )
