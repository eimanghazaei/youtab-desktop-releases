"""Layer-1 chat endpoint — JWT-authenticated SSE dispatcher.

Per ROADMAP §13 Layer-1 build principle + PHASE_07_U_DESIGN §4.2 / §5 / §6
/ §7 (real Ollama streaming).

Sequence (7.U.5 durability lock):

1. **Flag gate** — short-circuit 503 if ``youtab_chat_enabled`` is OFF.
2. **Tenant accessor** — ``user["tenant_id"]`` via the locked dict
   convention from ``app/auth/dependencies.py:64-71``.
3. **History load** — injectable :func:`get_history_loader`.
4. **Personality injection** — :func:`prepend_system_directives` puts
   the three operator-locked baseline directives at position 0.
5. **Routing context** — :func:`build_routing_context` constructs the
   six-tuple :class:`RoutingContext`.
6. **Selector** — ``DefaultModelSelector.select(ctx)`` decides the model.
7. **Executor lookup** — resolves via the injectable
   :func:`get_executor_resolver`.
8. **Persist USER message** — operator-locked Q2(a) at 7.U.5 GO: the
   inbound user row is committed BEFORE the executor is invoked so
   the user's question survives executor failure, page close, browser
   crash. User data is structurally never coupled to AI success.
9. **Streaming** — return ``StreamingResponse`` wrapping the executor's
   async iterator. The SSE generator:
   - Accumulates ``frame.delta`` into a content buffer.
   - On ``TokenFrame.done == True`` → persists the assistant row via
     :meth:`MessageRepoFactory.persist_assistant_message` (Q3(a):
     §7.5 invariant — assistant row created only on done).
   - On mid-stream :class:`ExecutorRuntimeError` → emits the error
     SSE frame and does NOT persist the assistant row.

OWASP coverage (§13.1 + §13.3 attack-surface matrix + 7.U.5 additions):

* **A01 Broken access control.** Authenticated ``tenant_id`` and ``user_id``
  are passed from the JWT-derived user context, never accepted from payloads.
  Repositories enforce tenant plus thread-owner matching and return the same
  not-found shape for cross-tenant and cross-user probes.
* **A04 Race condition.** 7.U.4 row-lock on the parent thread.
* **A08 Partial-message integrity.** Assistant row created only on
  ``done=True``. Mid-stream failure leaves user row alone, no
  assistant orphan.
* **A09 Logging failures.** Error payloads carry only
  ``status``/``type_slug``/``detail`` + provider+variant+kind for
  in-stream errors. Accumulated content lives in process memory only;
  never logged.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
import uuid
from typing import Annotated
from collections.abc import AsyncIterator
from ipaddress import ip_address

from app.agents.chat_delegation import (
    ChatAgentDelegationExecutor,
    is_chat_delegation_available,
    make_delegation_proposal,
    proposal_idempotency_key,
    proposal_payload,
    verify_delegation_proposal,
)
from app.agents.tools.handlers.registered_read_transport import registered_https_reader
from app.agents.tools.models import ToolCall as AgentToolCall
from app.agents.tools.models import ToolOutcomeStatus
from app.agents.tools.registry import ToolHandlerRegistry, register_read_source
from app.auth.dependencies import get_current_user, require_active_account_session
from app.brain import get_brain
from app.brain.chat_bridge import (
    brain_request_for,
    decision_for_chat,
    with_recalled_memory,
)
from app.brain.contracts import FailureKind
from app.brain.engine_gateway import translate_executor_error
from app.brain.errors import EngineEmptyResponse
from app.brain.journal import BusinessReadArchive
from app.brain.runtime import BrainTurn
from app.cognitive.agents.executor import ToolExecutor
from app.cognitive.agents.models import ToolACL
from app.cognitive.agents.tool_registry import ReadSourceRefused, get_read_source_in_session, read_sources_share_credential
from app.cognitive.model_router.errors import CognitiveModelRouterError
from app.cognitive.model_router.models import SovereigntyClass
from app.cognitive.protocols.errors import NotImplementedYet
from app.cognitive.protocols.tenant_scope import TenantScope
from app.core.brand_lint import GENERIC_USER_FACING_ERROR, scrub_for_user_surface
from app.core.problems import raise_problem
from app.db.database import SessionLocal
from app.i18n.languages import LanguageNotSupported
from app.i18n.preferences import describe as describe_language
from app.i18n.preferences import validate_preference
from app.memory.workspace_authority import (
    MemoryWorkspaceAuthorityDeniedError,
    MemoryWorkspaceAuthorityUnavailableError,
    resolve_private_memory_workspace,
)
from app.monitoring.metrics import record_llm_turn
from app.office.authorization import resolve_business_read_scope
from app.office.enums import WorkspaceCapability
from app.office.errors import WorkspaceAccessDeniedError
from app.office.scope import WorkspaceScope
from app.usage.contracts import UsageRefused
from app.websearch.augment import (
    augment_messages_with_web_search,
    auto_web_search_enabled,
    is_web_search_available,
)
from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, status
from fastapi.responses import StreamingResponse

from . import runtime_availability
from .attachments import classify_attachment_kinds, resolve_message_attachments
from .business_read_postcondition import compare_business_read_postcondition
from .capability_routing import (
    EngineTemporarilyUnavailable,
    emit_routing_evidence,
    identity_is_local_runtime,
    is_heavy,
    needs_agent_delegation,
    needs_web_search,
    resolve_admitted_engine,
    selectable_tiers,
    sovereignty_class_for_identity,
)
from .code_first import calculate, calculation_provenance, match_calculation, requests_explicit_calculation
from .cognition_policy import load_policy as load_cognition_policy
from .deps import (
    ConversationRepoFactory,
    ExecutorResolver,
    HistoryLoader,
    MessageRepoFactory,
    get_conversation_repo_factory,
    get_executor_resolver,
    get_history_loader,
    get_message_repo_factory,
    get_model_selector,
)
from .ep0 import ep0_flag_enabled, payload_is_ep0_eligible, serve_ep0
from .errors import (
    map_executor_missing_to_problem,
    map_not_implemented_yet_to_problem,
    map_router_error_to_problem,
)
from .executors.protocol import ExecutorRuntimeError, JsonSchemaDefinition, JsonSchemaFormat, TokenFrame, ToolDefinition
from .executors.registry import ExecutorNotRegistered
from .explanation_queue import ExplanationQueue, queue_for
from .flag_gate import assert_youtab_chat_enabled
from .governed_execution import GovernedExecution
from .governed_execution import record_call_in_ledger as _record_call_in_ledger
from .language import resolve_turn_language
from .model_registry import to_branded_name
from .personality import prepend_system_directives, select_directives
from .repositories import (
    LifecycleTransitionError,
    StreamIntegrityError,
    SyncCursorAhead,
    ThreadNotFound,
    ThreadNotWritable,
    ThreadOwnershipRequired,
)
from .routing import build_routing_context
from .schemas import (
    ChatMessageIn,
    PdfPaymentTranslation,
    StructuredBusinessRead,
    ChatMessageOut,
    ChatThreadCreateIn,
    ChatThreadOut,
    ConversationLifecycleIn,
    ConversationSyncOut,
    ThreadLanguageIn,
)
from .usage_gate import active_context_tokens_for as active_context_tokens_for
from .usage_gate import engine_id_for_identity, raise_usage_problem
from .verified_calculation_explanation import (
    AdmitExplanationModel,
    calculation_result_view,
    explain_verified_calculation,
)


def _check_managed_read_scope(user, workspace):
    import time

    claims = user.get("managed_read")
    if claims and (
        claims["exp"] <= time.time()
        or (claims["tenant_id"], claims["workspace_id"], claims["generation"],
            claims["version"], claims["epoch"]) !=
           (workspace.tenant_id, workspace.workspace_id, workspace.membership_generation,
            workspace.authorization_version, workspace.workspace_epoch)
    ):
        raise HTTPException(403, detail="managed_read_authority_changed")


def get_chat_memory_workspace(user: dict = Depends(get_current_user)) -> WorkspaceScope | None:
    """Resolve Memory authority without making a Memory outage a Chat outage."""

    if user.get("managed_read"):
        return None
    try:
        return resolve_private_memory_workspace(
            principal_user_id=user["user_id"],
            required_capabilities={
                WorkspaceCapability.READ_CONTENT,
                WorkspaceCapability.WRITE_CONTENT,
            },
        )
    except MemoryWorkspaceAuthorityUnavailableError as exc:
        log.warning("chat memory workspace authority unavailable", exc_info=exc)
        return None
    except MemoryWorkspaceAuthorityDeniedError as exc:
        log.warning("chat memory workspace authority denied", exc_info=exc)
        return None


log = logging.getLogger(__name__)


router = APIRouter(prefix="/v1/youtab_chat", tags=["youtab_chat"])
"""Layer-1 router. Mounted in ``app/main.py`` via ``include_router``."""


def _decide_web_search(payload: ChatMessageIn) -> bool:
    """Whether THIS turn is web-backed. Pure function of payload + settings.

    The single web decision, shared by the outer handler's EP0 gate and the main
    turn's routing/augmentation so they cannot disagree. Explicit toggle wins;
    otherwise the conservative router heuristic, but ONLY where the operator
    opted the deployment into auto search — a privacy guardrail: a user's message
    is not sent to Brave on a keyword unless they toggled Web on or the operator
    enabled auto (see settings.web_search_auto_enabled). Returns False whenever
    web search is not configured, so an unconfigured deployment never searches.
    """
    if not is_web_search_available():
        return False
    if payload.web_search is None:
        return auto_web_search_enabled() and needs_web_search(payload.content)
    return bool(payload.web_search)


_DELEGATION_NONE = "none"
_DELEGATION_PROPOSE = "propose"
_DELEGATION_RUN = "run"


def _delegation_mode(
    payload: ChatMessageIn, *, tenant_id: str, user_id: str, thread_id: str
) -> str:
    """How the Agent Runtime participates in THIS turn.

    * ``none``    — answered by the normal chat engine.
    * ``propose`` — the router judges this a task for the Agent Runtime, but the
      user has not approved it yet: return a consent card and spend nothing.
    * ``run``     — the user approved THIS exact task, so delegate it.

    An Agent Runtime run costs minutes of real tool work against a live usage
    allowance, so it is never started on the router's judgement alone. The router
    proposes; the person decides.

    Pure function of payload + identity + settings, shared by the route's EP0
    gate and the pipeline's executor resolution so a prompt cannot delegate in
    one place and fall to EP0 in the other.

    Honours the per-turn web opt-out: ``web_search is False`` means "nothing
    leaves this turn", and the delegated runtime browses, so an explicit opt-out
    suppresses delegation entirely rather than disclosing the prompt to tools the
    user declined.
    """
    if payload.web_search is False:
        return _DELEGATION_NONE
    if not is_chat_delegation_available():
        return _DELEGATION_NONE
    approval = (payload.delegation_approval or "").strip()
    if approval:
        # A01/BOLA: the token must have been minted for THIS tenant, THIS user,
        # THIS thread and THIS exact task. Anything else — including another
        # user's perfectly valid token — verifies False and falls back to a
        # normal answer, so a failed redemption never reveals that the proposal
        # existed or belonged to someone else.
        if verify_delegation_proposal(
            approval,
            tenant_id=tenant_id,
            user_id=user_id,
            thread_id=thread_id,
            task=payload.content or "",
            # The attachment set is part of what was approved, so a token
            # redeemed with different files fails here rather than sending the
            # agent at a document the user never agreed to.
            file_ids=[ref.file_id for ref in payload.files],
        ):
            return _DELEGATION_RUN
        # Expired, forged, or minted for a different task/user/thread. Logged
        # without the token or the task so the operator sees the rate of failed
        # redemptions without the log becoming a credential store.
        log.warning("chat delegation approval rejected thread=%s", thread_id)
        return _DELEGATION_NONE
    return _DELEGATION_PROPOSE if needs_agent_delegation(payload.content) else _DELEGATION_NONE


@router.get("/engines")
async def list_selectable_engines(
    user: dict = Depends(get_current_user),
) -> dict:
    """Branded tiers this caller may select right now.

    Returns ONLY branded names — never a provider, model or engine id — so a
    client can offer a tier picker without the public contract ever becoming
    provider-shaped. The list contains an entry only when every one of the
    seven governance states holds for the backing engine, so it can never
    advertise a tier a message would then be refused for.

    Authenticated + flag-gated like every other Chat route.
    """
    assert_youtab_chat_enabled(user["tenant_id"])
    # Probed off the event loop: the readiness check is a blocking socket call
    # with a sub-second budget, and one slow listing must not stall the loop
    # for every other request in flight.
    local_available = await asyncio.to_thread(runtime_availability.local_runtime_available)
    return {
        "schema_version": "1.0",
        "tiers": selectable_tiers(local_available=local_available),
    }


@router.post("/threads", response_model=ChatThreadOut, status_code=status.HTTP_201_CREATED)
async def create_chat_thread(
    payload: ChatThreadCreateIn,
    user: dict = Depends(get_current_user),
    repo_factory: ConversationRepoFactory = Depends(get_conversation_repo_factory),
) -> ChatThreadOut:
    """Create an owner-bound thread in the existing canonical backend."""

    assert_youtab_chat_enabled(user["tenant_id"])
    return await repo_factory.create_thread(
        tenant_id=user["tenant_id"],
        owner_user_id=user["user_id"],
        title=payload.title,
        thread_id=None,
    )


@router.get("/threads", response_model=list[ChatThreadOut])
async def list_chat_threads(
    include_deleted: bool = Query(default=False),
    limit: int = Query(default=100, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    user: dict = Depends(get_current_user),
    repo_factory: ConversationRepoFactory = Depends(get_conversation_repo_factory),
) -> list[ChatThreadOut]:
    """Discover only the authenticated owner's canonical Chat threads."""
    assert_youtab_chat_enabled(user["tenant_id"])
    return await repo_factory.list_threads(
        tenant_id=user["tenant_id"],
        owner_user_id=user["user_id"],
        include_deleted=include_deleted,
        limit=limit,
        offset=offset,
    )


@router.post("/threads/resume", response_model=ChatThreadOut)
async def resume_chat_thread(
    payload: ChatThreadCreateIn,
    user: dict = Depends(get_current_user),
    repo_factory: ConversationRepoFactory = Depends(get_conversation_repo_factory),
) -> ChatThreadOut:
    """Retry-safe, multi-device resume-or-create for the owner's active Chat."""
    assert_youtab_chat_enabled(user["tenant_id"])
    return await repo_factory.resume_thread(
        tenant_id=user["tenant_id"],
        owner_user_id=user["user_id"],
        title=payload.title,
    )


@router.post("/threads/{thread_id}/lifecycle", response_model=ChatThreadOut)
async def post_conversation_lifecycle(
    payload: ConversationLifecycleIn,
    thread_id: str = Path(..., min_length=1, max_length=64),
    user: dict = Depends(get_current_user),
    repo_factory: ConversationRepoFactory = Depends(get_conversation_repo_factory),
) -> ChatThreadOut:
    """Archive, restore, or erase an authenticated user's own thread."""

    assert_youtab_chat_enabled(user["tenant_id"])
    try:
        return await repo_factory.apply_lifecycle(
            tenant_id=user["tenant_id"],
            owner_user_id=user["user_id"],
            thread_id=thread_id,
            action=payload.action,
            deletion_request_id=payload.deletion_request_id,
        )
    except ThreadNotFound as exc:
        raise HTTPException(status_code=404, detail="thread_not_found") from exc
    except ThreadOwnershipRequired as exc:
        raise HTTPException(status_code=409, detail="thread_owner_not_established") from exc
    except LifecycleTransitionError as exc:
        raise HTTPException(status_code=409, detail="invalid_lifecycle_transition") from exc


@router.put("/threads/{thread_id}/language")
async def put_thread_language(
    payload: ThreadLanguageIn,
    thread_id: str = Path(..., min_length=1, max_length=64),
    user: dict = Depends(get_current_user),
    repo_factory: ConversationRepoFactory = Depends(get_conversation_repo_factory),
) -> dict:
    """Pin this one thread to a language, or clear the pin.

    Rule 2 of the resolver: narrower than the profile preference, so a user who
    generally works in Persian can hold one thread in English without changing
    their profile. Clearing it (``null``) returns the thread to being followed
    rather than directed.
    """

    assert_youtab_chat_enabled(user["tenant_id"])
    try:
        canonical = validate_preference(payload.language)
    except LanguageNotSupported:
        raise_problem(
            status=422,
            type_slug="language-not-supported",
            detail=(
                f"{payload.language!r} is not a supported language. "
                "GET /v1/languages lists every accepted code."
            ),
        )

    try:
        stored = await repo_factory.write_thread_language(
            tenant_id=user["tenant_id"],
            owner_user_id=user["user_id"],
            thread_id=thread_id,
            language=canonical,
        )
    except ThreadNotFound as exc:
        raise HTTPException(status_code=404, detail="thread_not_found") from exc
    except ThreadOwnershipRequired as exc:
        raise HTTPException(status_code=409, detail="thread_owner_not_established") from exc

    return {
        "thread_id": thread_id,
        "language": stored,
        "preference": describe_language(stored),
        "is_explicit": stored is not None,
    }


@router.get("/threads/{thread_id}/sync", response_model=ConversationSyncOut)
async def get_conversation_sync(
    thread_id: str = Path(..., min_length=1, max_length=64),
    after_sequence: int = Query(default=-1, ge=-1),
    limit: int = Query(default=100, ge=1, le=200),
    user: dict = Depends(get_current_user),
    repo_factory: ConversationRepoFactory = Depends(get_conversation_repo_factory),
) -> ConversationSyncOut:
    """Return an owner-scoped contiguous message/lifecycle sync page."""

    assert_youtab_chat_enabled(user["tenant_id"])
    try:
        return await repo_factory.sync(
            tenant_id=user["tenant_id"],
            owner_user_id=user["user_id"],
            thread_id=thread_id,
            after_sequence=after_sequence,
            limit=limit,
        )
    except ThreadNotFound as exc:
        raise HTTPException(status_code=404, detail="thread_not_found") from exc
    except ThreadOwnershipRequired as exc:
        raise HTTPException(status_code=409, detail="thread_owner_not_established") from exc
    except SyncCursorAhead as exc:
        raise HTTPException(status_code=409, detail="sync_cursor_ahead") from exc
    except StreamIntegrityError as exc:
        raise HTTPException(status_code=500, detail="conversation_stream_corrupt") from exc


# Locked URL per operator H1 (2026-06-10):
#   POST /v1/youtab_chat/threads/{thread_id}/messages
@router.post("/threads/{thread_id}/messages")
async def post_chat_message(
    payload: ChatMessageIn,
    thread_id: str = Path(..., min_length=1, max_length=64),
    user: dict = Depends(get_current_user),
    memory_workspace: WorkspaceScope | None = Depends(get_chat_memory_workspace),
    history_loader: HistoryLoader = Depends(get_history_loader),
    selector=Depends(get_model_selector),
    executor_resolver: ExecutorResolver = Depends(get_executor_resolver),
    repo_factory: MessageRepoFactory = Depends(get_message_repo_factory),
    conversation_repo: ConversationRepoFactory = Depends(get_conversation_repo_factory),
    explain_calculation: Annotated[bool, Query(alias="explain_verified_calculation")] = False,
    request: Request = None,
) -> StreamingResponse:
    """Send a chat message; persist user row before stream; stream assistant
    response back as SSE; persist assistant row on done.

    The route body is a single linear pipeline so the OWASP audit
    (§13.1) is easy to verify against the source.
    """
    # ---- Step 1: flag gate ------------------------------------------------
    # Per §11.2 this runs BEFORE any persistence/dispatch work.
    assert_youtab_chat_enabled(user["tenant_id"])

    # ---- Step 2: tenant accessor (locked dict convention) ----------------
    tenant_id = user["tenant_id"]

    if payload.business_read is None:
        parsed_read = StructuredBusinessRead.from_text(payload.content)
        if parsed_read is not None:
            payload = payload.model_copy(update={"business_read": parsed_read})

    if payload.code_first_only and (
        not payload.business_read or StructuredBusinessRead.from_text(payload.content) != payload.business_read
        or payload.translate_pdf_payments or payload.work_engine_id is not None or payload.web_search is not False
        or payload.files or payload.tier or payload.delegation_approval or payload.reasoning_effort not in (None, "none")
    ):
        raise HTTPException(422, "exact_business_read_required")
    if payload.work_engine_id is not None:
        payload = payload.model_copy(update={"translate_pdf_payments": True})

    if payload.translate_pdf_payments and (
        payload.business_read is not None or not payload.content or payload.files
        or payload.tier is not None or payload.web_search is True
        or payload.delegation_approval or payload.reasoning_effort not in (None, "none")
        or payload.store_exports or payload.export_formats
        or user.get("customer_key_id") or user.get("managed_read")
        or not (intent := StructuredBusinessRead.contextual_intent(payload.content))
        or intent[1] != "finance.pdf-payments"
    ):
        raise_problem(status=422, type_slug="youtab_chat/pdf-translation-unsupported",
                      detail="One standalone PDF payment question without attachments is required.")

    managed_public_price = False
    if claims := user.get("managed_read"):
        from hashlib import sha256
        from app.auth.tokens import MANAGED_READ_OPERATIONS

        public_read = StructuredBusinessRead.signed_public_price(payload.content, claims["workspace_id"])
        managed_public_price = public_read is not None and payload.business_read is None
        read = public_read if managed_public_price else payload.business_read
        if (read is None or (not managed_public_price and read.operation_id not in MANAGED_READ_OPERATIONS)
                or read.workspace_id != claims["workspace_id"]
                or not read.matches_original(payload.content)
                or sha256(payload.content.encode()).hexdigest() != claims["request_sha256"]
                or payload.files or payload.store_exports or payload.export_formats
                or payload.tier is not None or payload.web_search is True
                or payload.delegation_approval or payload.reasoning_effort not in (None, "none")):
            raise HTTPException(403, detail="managed_read_scope_mismatch")
        try:
            with SessionLocal() as db:
                workspace = resolve_business_read_scope(
                    db, principal_user_id=user["user_id"], workspace_locator=read.workspace_id,
                )
                _check_managed_read_scope(user, workspace)
        except WorkspaceAccessDeniedError:
            raise HTTPException(403, detail="managed_read_authority_changed") from None
        memory_workspace = workspace
        payload = payload.model_copy(update={"web_search": False, "business_read": read})
    elif payload.code_first_only and payload.business_read is not None:
        # A newly provisioned employee also owns a private memory workspace.
        # Bind the turn to the authorized organization before opening the journal.
        # The read and archive still recheck the session, source and current scope.
        try:
            with SessionLocal() as db:
                workspace = resolve_business_read_scope(
                    db, principal_user_id=user["user_id"], workspace_locator=payload.business_read.workspace_id,
                )
                if workspace.tenant_id != tenant_id:
                    raise WorkspaceAccessDeniedError("workspace_not_found")
                memory_workspace = workspace
        except WorkspaceAccessDeniedError:
            raise HTTPException(403, detail="business_read_not_admitted") from None

    # Decide web search ONCE, up front, so it governs BOTH the EP0 fast path and
    # the main path: an EP0 turn returns before attachment/memory/web assembly, so
    # a forced (or operator-auto) web turn would otherwise be answered without the
    # fresh results it asked for.
    web_backed = _decide_web_search(payload)
    # And whether the turn is run by the Agent Runtime — decided up front for the
    # same reason: a short agentic prompt on an empty EP0 thread would otherwise
    # return a single-model EP0 answer instead of delegating (it delegates in
    # established threads), an inconsistency. A delegated turn is never EP0.
    delegated = (
        _delegation_mode(payload, tenant_id=tenant_id, user_id=user["user_id"], thread_id=thread_id)
        != _DELEGATION_NONE
    )

    # WP-08: decide before Brain, history, Memory, attachment resolution or
    # persistence.  OFF is an exact fall-through to the pre-WP-08 pipeline. A
    # web-backed or delegated turn is never EP0: EP0 is the zero-context single-
    # model fast path and would skip the search/agent the turn requires.
    if (
        payload.business_read is None
        and StructuredBusinessRead.contextual_intent(payload.content) is None
        and StructuredBusinessRead.inflation_scope_error(payload.content) is None
        and ep0_flag_enabled(tenant_id)
        and not payload.code_first_only and payload_is_ep0_eligible(payload)
        and not web_backed
        and not delegated
    ):
        try:
            ep0_eligible = await conversation_repo.ep0_thread_is_empty_and_owned(
                tenant_id=tenant_id,
                owner_user_id=user["user_id"],
                thread_id=thread_id,
            )
        except ThreadNotFound as exc:
            raise HTTPException(status_code=404, detail="thread_not_found") from exc
        except ThreadOwnershipRequired as exc:
            raise HTTPException(status_code=409, detail="thread_owner_not_established") from exc
        if ep0_eligible:
            ep0_response = await serve_ep0(
                payload=payload,
                tenant_id=tenant_id,
                user=user,
                selector=selector,
                executor_resolver=executor_resolver,
            )
            if ep0_response is not None:
                return ep0_response

    # ---- Step 3a: open the cognitive turn --------------------------------
    # Opened before the first step that can raise, so there is no window in
    # which an exception can end the request without a terminal Brain outcome.
    # `guarded_setup` closes the turn on any exception below and re-raises it
    # unchanged; it deliberately does NOT close on clean exit, because a clean
    # exit here means the stream is about to start and the turn is still live.
    brain = get_brain()
    turn: BrainTurn = brain.begin(
        brain_request_for(
            request_id=str(uuid.uuid4()),
            user=user,
            thread_id=thread_id,
            utterance=payload.content,
            language=None,
            requested_tier=payload.tier,
            has_attachments=bool(payload.files),
            memory_workspace=memory_workspace,
            memory_workspace_required=True,
        )
    )
    async with turn.guarded_setup():
        return await _serve_chat_turn(
            turn=turn,
            payload=payload,
            thread_id=thread_id,
            tenant_id=tenant_id,
            user=user,
            history_loader=history_loader,
            selector=selector,
            executor_resolver=executor_resolver,
            repo_factory=repo_factory,
            conversation_repo=conversation_repo,
            explain_calculation=explain_calculation,
            explanation_queue=queue_for(request.app) if explain_calculation and request else None,
            managed_public_price=managed_public_price,
        )


async def _serve_chat_turn(
    *,
    turn: BrainTurn,
    payload: ChatMessageIn,
    thread_id: str,
    tenant_id: str,
    user: dict,
    history_loader: HistoryLoader,
    selector,
    executor_resolver: ExecutorResolver,
    repo_factory: MessageRepoFactory,
    conversation_repo: ConversationRepoFactory,
    explain_calculation: bool = False,
    explanation_queue: ExplanationQueue | None = None,
    managed_public_price: bool = False,
) -> StreamingResponse:
    """The turn pipeline, unchanged and still linear for the OWASP audit.

    Split out of the route so the Brain guard can wrap it without indenting
    every step, and so the §13.1 walk-through still reads straight down.
    """

    # ---- Step 3: history load -------------------------------------------
    try:
        history: list[ChatMessageOut] = await history_loader(thread_id, tenant_id, user["user_id"])
    except ThreadNotFound as exc:
        raise HTTPException(status_code=404, detail="thread_not_found") from exc
    except ThreadOwnershipRequired as exc:
        raise HTTPException(status_code=409, detail="thread_owner_not_established") from exc

    if payload.translate_pdf_payments and history:
        await turn.prepare(history_message_count=len(history), recall_memory=False)
        await turn.refuse(FailureKind.REQUEST_REJECTED, "pdf_translation_requires_fresh_thread")
        raise_problem(status=422, type_slug="youtab_chat/pdf-translation-unsupported",
                      detail="PDF payment translation requires a fresh thread.")

    if payload.business_read is None and not payload.files:
        intent = StructuredBusinessRead.contextual_intent(payload.content)
        if intent and not history and payload.tier is None and payload.web_search in (None, False) and (
            not payload.delegation_approval and payload.reasoning_effort in (None, "none")
            and not payload.store_exports and not payload.export_formats
        ):
            from app.cognitive.agents.tool_registry import list_contextual_file_reads

            language, operation, constraints = intent
            with SessionLocal() as db:
                session_id = require_active_account_session(db, user=user)
                entries = list_contextual_file_reads(
                    db, tenant_id=tenant_id, user_id=user["user_id"], session_id=session_id,
                )
                candidates = [
                    StructuredBusinessRead(
                        workspace_id=source.workspace_id, tool_name=name, source_id=source.source_id,
                        source_version=source.version, operation_id=op, entity_id=entity, language=language,
                    )
                    for name, source, entity, op, query in entries
                    if op == operation and StructuredBusinessRead.matches_context_query(op, constraints, query)
                ]
            if len(candidates) == 1:
                return await _serve_business_read_turn(
                    turn=turn, payload=payload.model_copy(update={"business_read": candidates[0]}),
                    history=history, thread_id=thread_id, tenant_id=tenant_id,
                    user=user, repo_factory=repo_factory, resolved_context=True,
                    executor_resolver=executor_resolver,
                )
            detail = {
                "en": "Which registered file should I use? The request matches no unique authorized source.",
                "nl": "Welk geregistreerd bestand bedoel je? Er is geen unieke bevoegde bron.",
                "fa": "کدام فایل ثبت‌شده را استفاده کنم؟ منبع مجاز یکتایی برای این درخواست پیدا نشد.",
            }[language]
            await turn.prepare(history_message_count=0, recall_memory=False)
            await turn.refuse(FailureKind.REQUEST_REJECTED, "contextual-read-source-required")
            raise_problem(status=422, type_slug="youtab_chat/contextual-read-source-required", detail=detail)
        scope_error = StructuredBusinessRead.inflation_scope_error(payload.content)
        if scope_error is not None:
            code, detail = scope_error
            await turn.prepare(history_message_count=len(history), recall_memory=False)
            await turn.refuse(FailureKind.REQUEST_REJECTED, code)
            raise_problem(status=422, type_slug=f"youtab_chat/{code}", detail=detail)

    if payload.business_read is not None and (
        managed_public_price or not payload.content
        or StructuredBusinessRead.from_text(payload.content) == payload.business_read
        or history or payload.files or payload.tier is not None
        or payload.web_search not in (None, False)
        or payload.delegation_approval is not None
        or payload.reasoning_effort not in (None, "none")
    ):
        return await _serve_business_read_turn(
            turn=turn, payload=payload, history=history, thread_id=thread_id,
            tenant_id=tenant_id, user=user, repo_factory=repo_factory, resolved_context=managed_public_price,
        )

    # ---- Step 3b: resolve the language governing this turn ---------------
    # Self-contained pure requests need neither recalled context nor an Engine.
    # Explicit remote/tier/delegation/attachment preferences retain their path.
    code_match = None
    if not (history or payload.files or payload.tier or payload.business_read
            or payload.web_search is True
            or payload.delegation_approval or payload.reasoning_effort not in (None, "none")):
        code_match = match_calculation(payload.content)
        if code_match is None and requests_explicit_calculation(payload.content):
            raise_problem(
                status=422,
                type_slug="inference/code-first-unavailable",
                detail="The calculation is invalid or outside the supported Code-First grammar.",
            )
    if code_match is not None:
        try:
            await repo_factory.persist_user_message(
                tenant_id=tenant_id, thread_id=thread_id, content=payload.content,
                file_refs=payload.files, actor_user_id=user["user_id"],
            )
        except ThreadNotFound as exc:
            raise HTTPException(status_code=404, detail="thread_not_found") from exc
        except ThreadOwnershipRequired as exc:
            raise HTTPException(status_code=409, detail="thread_owner_not_established") from exc
        except ThreadNotWritable as exc:
            raise HTTPException(status_code=409, detail="thread_not_writable") from exc
        code_response = calculate(payload.content)
        if code_response is None:
            raise ArithmeticError("admitted calculation no longer matches")
        await turn.prepare(history_message_count=len(history), recall_memory=False)
        turn.note_code_verified(capability=calculation_provenance(payload.content)[0], response=code_response)

        def admit_explanation_model():
            identity = resolve_admitted_engine(prompt=None, has_image=False)
            if identity is None:
                return None
            engine_id = engine_id_for_identity(identity.provider, identity.variant)
            if engine_id is None:
                return None
            return engine_id, identity, executor_resolver(identity)

        def recheck_explanation():
            from .repositories import ThreadRepository

            assert_youtab_chat_enabled(tenant_id)
            with SessionLocal() as db:
                require_active_account_session(db, user=user)
                ThreadRepository(db).get_owned_thread_or_404(
                    tenant_id=tenant_id, owner_user_id=user["user_id"], thread_id=thread_id,
                )
            current = get_chat_memory_workspace(user)
            if current is None or current != turn.request.memory_workspace:
                raise HTTPException(403, detail="workspace_authority_changed")

        return StreamingResponse(
            _sse_code_stream(
                response=code_response, turn=turn, repo_factory=repo_factory,
                tenant_id=tenant_id, thread_id=thread_id, actor_user_id=user["user_id"],
                admit_explanation_model=admit_explanation_model if explain_calculation else None,
                queue=explanation_queue, recheck=recheck_explanation,
                account_session_id=user.get("session_id"),
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    # The platform decides, not the model. `D_LANGUAGE_MIRRORING` asks the
    # engine to infer the language, which is non-deterministic across engines
    # and cannot see a stored preference at all. Resolving here makes an
    # explicit user or thread choice actually enforceable, and makes the
    # decision observable via its source.
    #
    # The thread pin is a soft signal, so its lookup must never be able to fail
    # a turn. The repository already tolerates a missing or non-owned thread,
    # but the guard belongs at this call site too: an exhausted pool or a
    # replica hiccup raises before the repository's own handling is reached, and
    # answering in a slightly-wrong language beats a 500 for a preference read.
    try:
        thread_language = await conversation_repo.read_thread_language(
            tenant_id=tenant_id,
            owner_user_id=user["user_id"],
            thread_id=thread_id,
        )
    # Broad on purpose: degrade, never fail the turn.
    except Exception:
        log.warning(
            "thread language lookup failed; resolving without it",
            extra={"thread_id": thread_id},
            exc_info=True,
        )
        thread_language = None
    language_decision = resolve_turn_language(
        user_language=user.get("language"),
        thread_language=thread_language,
        message_text=payload.content,
        history=history,
    )

    # What the turn actually CARRIES, rather than merely whether it carries
    # anything. `has_image=bool(payload.files)` asserted that every attachment
    # is a picture, so a PDF or a spreadsheet was routed to a vision tier and
    # the engine that exists to read documents was never asked for. Off the
    # event loop: a small indexed read, but still blocking DB I/O on the
    # request path.
    has_image, has_document, has_archive = await asyncio.to_thread(
        classify_attachment_kinds,
        [ref.file_id for ref in payload.files],
        tenant_id=tenant_id,
        user_id=user["user_id"],
    )

    # The same web decision the EP0 gate made in the outer handler — recomputed
    # here (pure function of payload + settings) because this is a separate
    # function scope. It feeds BOTH routing below and the augmentation step, so
    # the tier and the search agree.
    web_backed = _decide_web_search(payload)

    # ---- Step 4: personality injection -----------------------------------
    # Only the directives this turn can actually use. The full baseline is
    # 5,587 characters and was sent on every request regardless of content, so
    # a four-character greeting carried roughly fourteen hundred times its own
    # size in instructions — measured, not estimated. The core set is a strict
    # prefix of the full set, so a provider-side prompt cache still covers both
    # shapes with one shared entry.
    turn_directives = select_directives(
        payload.content, heavy=is_heavy(payload.content) or has_document
    )
    enriched_history: list[ChatMessageOut] = prepend_system_directives(
        history, turn_directives, language=language_decision
    )

    # ---- Step 4b: recall BEFORE inference --------------------------------
    # ADR-0038: Simorgh owns context assembly and memory. Recall runs here —
    # after the personality policy exists and before any engine is chosen — so
    # what is recalled reaches the engine-visible context rather than being
    # returned beside the answer.
    #
    # Recall is best-effort by design: `prepare` degrades with a named reason
    # rather than raising, because losing the user's turn over a memory read
    # would recreate the coupling Q2(a) exists to prevent.
    turn.adopt_language(language_decision.code)
    directive_text = enriched_history[0].content if enriched_history else None
    await turn.prepare(
        directives=(directive_text,) if directive_text else (),
        history_message_count=len(history),
    )

    # ---- Step 5: build routing context (six-tuple) -----------------------
    routing_ctx = build_routing_context(user=user, request=payload)

    # ---- Step 6: call selector ------------------------------------------
    try:
        decision = selector.select(routing_ctx)
    except CognitiveModelRouterError as exc:
        map_router_error_to_problem(exc)

    # ---- Step 6b: capability constraint on the selection ----------------
    # The selector picks by routing policy; it does not know whether the
    # chosen engine can actually PERCEIVE what this turn carries. An image
    # sent to a text-only engine produced a correct-looking payload and a
    # useless answer in production. This records the capability-aware tier
    # for the turn so the decision is observable, and — once a capable
    # engine is admitted — selectable. Advisory today: it never overrides a
    # governed selection, because an unadmitted engine must never be reached
    # through this path.
    # A governed-admitted engine takes the turn when it fits; otherwise the
    # selector's decision stands and Ollama/Qwen keeps serving. Only engines
    # that satisfy ALL seven governance states are eligible here, so this
    # cannot widen access — it is what makes admission actually mean
    # something at request time.
    #
    # Runtime availability is resolved ONCE per turn and threaded through
    # every decision below, so the listing, the resolver and the evidence line
    # can never disagree about whether the local engine was up. Probed off the
    # event loop (blocking socket, sub-second budget), mirroring the
    # attachment-resolution pattern further down this handler.
    local_available = await asyncio.to_thread(runtime_availability.local_runtime_available)
    # A refusal is DECIDED here but RAISED after Step 8. Raising at this point
    # would return 503 before the user's question was committed, which couples
    # user data to engine availability — the exact opposite of the Q2(a)
    # invariant this handler is built around, and a regression against the
    # pre-gate behaviour where an unreachable runtime still persisted the row
    # and failed in-stream. The refusal itself is unchanged: same status, same
    # type_slug, same branded sentence.
    pending_refusal: tuple[str, str] | None = None
    try:
        if payload.tier:
            # Engine choice is the platform's, not the caller's. A client that
            # still sends a tier is answered normally and routed automatically;
            # the value is recorded so a stale front end is diagnosable rather
            # than silently believing it steered the request.
            #
            # This is the control that matters for cost. The picker used to list
            # admitted tiers in sorted order, which put the most expensive one
            # first, and a single click then pinned every later message in that
            # session to it. Removing the widget fixes the UI; ignoring the
            # field fixes the system.
            log.warning(
                "youtab_chat outcome=client_tier_ignored requested_tier=%r",
                payload.tier,
            )
        admitted_identity = resolve_admitted_engine(
            prompt=payload.content,
            has_image=has_image,
            has_document=has_document,
            has_archive=has_archive,
            web_backed=web_backed,
            requested_tier=None,
            local_available=local_available,
        )
    except EngineTemporarilyUnavailable as exc:
        # Explicit selection of a tier whose runtime is down. Answering from a
        # different engine would be a silent substitution under a name the
        # user deliberately chose, so this refuses instead. `exc.tier` is a
        # branded name by construction and is scrubbed again on the way out.
        log.warning(
            "youtab_chat outcome=explicit_tier_runtime_unavailable tier=%r",
            exc.tier,
        )
        admitted_identity = None
        pending_refusal = (
            "youtab_chat/engine-temporarily-unavailable",
            scrub_for_user_surface(
                f"{exc.tier} is temporarily unavailable. "
                "Please choose another engine tier, or try again later.",
                fallback=GENERIC_USER_FACING_ERROR,
            ),
        )

    # Whether the governed-admission gate replaced the selector's first choice.
    # Recorded on the Brain decision so a substitution is a named degradation
    # rather than something the user has to infer from the answer.
    engine_substituted = False

    if pending_refusal is None:
        if admitted_identity is not None:
            engine_substituted = admitted_identity != decision.model_identity
            # Identity and sovereignty are replaced together, from the same
            # admitted engine. Updating only the identity left the selector's
            # sovereignty class attached to a different engine — a cloud
            # engine journalled as `local` — and both fields are terminal on
            # `brain_run`, so that contradiction could never be corrected
            # afterwards. Everything downstream (routing evidence, the Brain
            # decision, the usage ledger, the executor request) reads this one
            # `decision`, so deriving both here is what keeps them agreeing.
            if engine_substituted:
                admitted_sovereignty = sovereignty_class_for_identity(admitted_identity)
                if admitted_sovereignty is None:
                    # The registry cannot classify the engine admission chose.
                    # Substituting anyway would serve the turn from one engine
                    # while permanently journalling another engine's sovereignty
                    # class, so the substitution is abandoned instead: the
                    # selector's decision is internally consistent, and
                    # `resolve_admitted_engine` already promises never to widen
                    # access. Refusing to substitute is the narrow direction.
                    log.error(
                        "youtab_chat outcome=admitted_engine_sovereignty_unresolved "
                        "substitution_abandoned=true provider=%s variant=%s",
                        admitted_identity.provider,
                        admitted_identity.variant,
                    )
                    engine_substituted = False
                else:
                    decision = decision.model_copy(
                        update={
                            "model_identity": admitted_identity,
                            "sovereignty_class": admitted_sovereignty,
                            # `provider` is a denormalised copy of
                            # `model_identity.provider`; leaving it behind would
                            # be the same class of half-update this block exists
                            # to fix. `runtime` is cleared for a non-local engine
                            # for the same reason — a LocalRuntime attached to a
                            # cloud engine is a contradiction, and inventing one
                            # for the reverse case would be worse than leaving it
                            # unset.
                            "provider": admitted_identity.provider,
                            **(
                                {}
                                if admitted_sovereignty is SovereigntyClass.LOCAL
                                else {"runtime": None}
                            ),
                        }
                    )
        elif not local_available and identity_is_local_runtime(decision.model_identity):
            # The selector's untouched decision is the local engine — it is the
            # first capability-matrix row, and `provider_health=()` means the
            # selector believes every provider is healthy. We have just proven
            # it is not, and no admitted engine could take the turn. Dispatching
            # here is the production failure this gate exists to stop.
            log.error(
                "youtab_chat outcome=local_runtime_down_no_admitted_substitute "
                "has_image=%s has_document=%s",
                has_image,
                has_document,
            )
            pending_refusal = (
                "youtab_chat/engine-temporarily-unavailable",
                GENERIC_USER_FACING_ERROR,
            )

    # Evidence and executor resolution describe a turn that is going to be
    # SERVED. A refused turn reaches neither: emitting routing evidence for an
    # engine we are declining would be misleading, and resolving an executor we
    # will never invoke could surface an unrelated 501 in place of this 503.
    #
    # How the Agent Runtime participates is decided once here, so Step 7's
    # executor choice and Step 8a's consent gate read the same answer.
    delegation_mode = (_DELEGATION_NONE if payload.business_read is not None else _delegation_mode(
        payload, tenant_id=tenant_id, user_id=user["user_id"], thread_id=thread_id
    ))
    if pending_refusal is None:
        emit_routing_evidence(
            decision=decision,
            prompt=payload.content,
            has_image=has_image,
            local_available=local_available,
            has_document=has_document,
            has_archive=has_archive,
            web_backed=web_backed,
        )

        # ---- Step 7: executor resolution --------------------------------
        # Chat -> Agent delegation (Phase 3): a heavy / multi-step / agentic turn
        # is RUN by the Agent Runtime (real tool loop, browsing, files) instead of
        # answered by a single LLM completion. This activates only when delegation
        # is enabled AND configured (fail-safe OFF) AND the router judges the turn
        # a task rather than a question. The delegating executor satisfies the same
        # ExecutorProtocol, so the usage reservation, SSE streaming and assistant
        # persistence below are reused unchanged — a delegated turn is reserved and
        # settled exactly like any other, so it cannot bypass usage limits.
        if delegation_mode == _DELEGATION_RUN:
            executor = ChatAgentDelegationExecutor(
                user=user,
                session_id=None,
                # Re-submitting the same approval (double click, retry, reload)
                # must return the run that already exists rather than start —
                # and bill — a second expensive one.
                idempotency_key=proposal_idempotency_key(
                    (payload.delegation_approval or "").strip()
                ),
            )
        else:
            try:
                executor = executor_resolver(decision.model_identity)
            except ExecutorNotRegistered as exc:
                map_executor_missing_to_problem(exc)
            except NotImplementedYet as exc:
                map_not_implemented_yet_to_problem(exc)

        # The engine that will actually serve the turn is now known and
        # resolvable, so the Brain records its decision. Recording earlier
        # would journal an engine that a 501 might still take away.
        turn.decide(
            decision_for_chat(
                identity=decision.model_identity,
                sovereignty_class=decision.sovereignty_class.value,
                substituted=engine_substituted,
            )
        )

    # ---- Step 8: persist USER message BEFORE executor invocation -------
    # Operator-locked Q2(a) (2026-06-10): user data is structurally never
    # coupled to AI success. User row commits here; mid-stream executor
    # failure or browser-close leaves the user's question intact.
    try:
        persisted_user_message = await repo_factory.persist_user_message(
            tenant_id=tenant_id,
            thread_id=thread_id,
            content=payload.content,
            file_refs=payload.files,
            actor_user_id=user["user_id"],
        )
    except ThreadNotFound as exc:
        raise HTTPException(status_code=404, detail="thread_not_found") from exc
    except ThreadOwnershipRequired as exc:
        raise HTTPException(status_code=409, detail="thread_owner_not_established") from exc
    except ThreadNotWritable as exc:
        raise HTTPException(status_code=409, detail="thread_not_writable") from exc

    # The user's question is now durable, so the refusal decided at Step 6b can
    # be delivered without taking their message down with it. No assistant row
    # is written: the §7.5 invariant is that an assistant row exists only after
    # a done=True frame, and no stream ever started.
    if pending_refusal is not None:
        type_slug, detail = pending_refusal
        # A refusal is a decision, not a fault: the turn closes as REFUSED so
        # the journal distinguishes "Simorgh declined to substitute an engine"
        # from "an engine broke". Both are 503 to the client; only one is an
        # incident.
        await turn.refuse(FailureKind.ENGINE_UNREACHABLE, type_slug)
        raise_problem(status=503, type_slug=type_slug, detail=detail)

    # Build the executor request shape with the PERSISTED user-row id.
    messages: list[ChatMessageOut] = [*enriched_history, persisted_user_message]
    # ADR-0038 §5: what Simorgh recalled becomes a message the engine reads.
    # It goes in before the context budgeter runs inside ExecutionRequest, so
    # recalled context competes for the window on the same terms as history
    # rather than being appended past the limit.
    messages = with_recalled_memory(messages, turn.recalled_block())
    proposal_tools = ()
    if payload.business_read is not None:
        if persisted_user_message.sequence != 0:
            await turn.refuse(FailureKind.TOOL_PROPOSAL_UNVERIFIED,
                              "business_read_request_not_fresh")
            raise_problem(status=409, type_slug="youtab_chat/business-read-not-fresh",
                          detail="business_read_request_not_fresh")
        try:
            with SessionLocal() as db:
                session_id = require_active_account_session(db, user=user)
                workspace = resolve_business_read_scope(
                    db, principal_user_id=user["user_id"],
                    workspace_locator=payload.business_read.workspace_id,
                )
                scope = TenantScope(
                    tenant_id=tenant_id, user_id=user["user_id"],
                    session_id=session_id, workspace=workspace,
                )
                source = get_read_source_in_session(
                    db, scope=scope, tool_name=payload.business_read.tool_name,
                    version=payload.business_read.source_version,
                )
                if source.source_id != payload.business_read.source_id:
                    raise ReadSourceRefused("read_source_identity_mismatch")
                proposal_tools = (ToolDefinition(function={
                    "name": "propose_business_read",
                    "description": (
                        "Propose one registered read only if it covers the entire user request. "
                        "For another question, filter, write, send, delete or uncertainty, "
                        "do not call this function; explain what needs clarification. "
                        "A proposal never executes or proves a task."
                    ),
                    "parameters": {
                        "type": "object", "additionalProperties": False,
                        "required": ["operation_id", "entity_id"],
                        "properties": {
                            "operation_id": {"type": "string", "enum": sorted(source.operations)},
                            "entity_id": {"type": ["string", "null"],
                                          "pattern": "^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$"},
                        },
                    },
                    "strict": True,
                }),)
        except (HTTPException, WorkspaceAccessDeniedError, ReadSourceRefused):
            await turn.refuse(FailureKind.TOOL_PROPOSAL_UNVERIFIED, "business_read_not_admitted")
            raise_problem(status=403, type_slug="youtab_chat/business-read-denied",
                          detail="business_read_not_admitted")
    sse_headers = {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }

    # ---- Step 8a: Agent Runtime consent gate -----------------------------
    # An Agent Runtime run is expensive — minutes of real tool work billed
    # against a live usage allowance — so it is never started on the router's
    # judgement alone. When the router reads this turn as a task for the Agent
    # Runtime and the user has not approved it, the turn stops here and returns a
    # consent card (Send / Cancel) instead.
    #
    # Placement is load-bearing in BOTH directions. It runs AFTER the durable
    # user row, so the question is saved and the thread stays coherent. It runs
    # BEFORE the web augmentation below and before Step 8b's reservation, so a
    # turn that only ASKS costs nothing at all: no usage reserved, no engine
    # called, and — the part that is easy to get wrong — no paid web search
    # spent. Offering the choice has to be free, or someone already at their
    # limit could never be shown the card, and every declined proposal would
    # still have billed a search.
    if delegation_mode == _DELEGATION_PROPOSE:
        task_text = payload.content or ""
        return StreamingResponse(
            _sse_delegation_proposal_stream(
                proposal=proposal_payload(
                    token=make_delegation_proposal(
                        tenant_id=tenant_id,
                        user_id=user["user_id"],
                        thread_id=thread_id,
                        task=task_text,
                        # The approval covers the WHOLE request, not just its
                        # text. Without the attachments in the signature, an
                        # approval granted for "summarise this" over one file
                        # could be redeemed with a different file attached, and
                        # the agent would act on something the user never saw.
                        file_ids=[ref.file_id for ref in payload.files],
                    ),
                    task=task_text,
                ),
                repo_factory=repo_factory,
                tenant_id=tenant_id,
                thread_id=thread_id,
                model_identity=decision.model_identity,
                sovereignty_class=decision.sovereignty_class.value,
                actor_user_id=user["user_id"],
                turn=turn,
            ),
            media_type="text/event-stream",
            headers=sse_headers,
        )

    # Resolve attached-file content INTO the prompt. The executor's prompt
    # builder only reads ``message.content``; without this step an uploaded
    # file_id is persisted but its bytes never reach the model. Runs off the
    # event loop (blocking file/DB read); tenant+owner scoped.
    #
    # Deliberately AFTER the consent gate: resolving attachments can call the
    # document-understanding service to OCR a scanned file, which costs real
    # time and capacity. A turn that only offers a choice must not pay for that
    # — the same reason the web search below sits here rather than above.
    messages = await asyncio.to_thread(
        resolve_message_attachments,
        messages,
        tenant_id=tenant_id,
        user_id=user["user_id"],
    )

    # Fresh-web augmentation (native, light path). Uses the SINGLE web decision
    # made before routing (web_backed), so the tier and the search agree. Runs
    # off the event loop (network I/O) and fails open — a search error leaves the
    # turn unchanged. Results are injected as a data-only, cited fence (untrusted
    # web content; indirect prompt-injection defense lives in the augmenter).
    #
    # Deliberately AFTER the consent gate: a proposal-only turn must not spend a
    # search, and an approved turn must be delegated with the task the user
    # approved rather than one already rewritten by injected search results.
    if web_backed:
        messages = await asyncio.to_thread(
            augment_messages_with_web_search,
            messages,
            query=payload.content or "",
        )

    # ---- Step 8b: shared governed executor call --------------------------
    # Reservation still happens after the durable user row and before the
    # streaming response headers. Chat selection and Brain remain above.
    try:
        governed_call = GovernedExecution.prepare(
            executor=executor,
            model_identity=decision.model_identity,
            messages=messages,
            tenant_id=tenant_id,
            actor_user_id=user["user_id"],
            thread_id=thread_id,
            session_factory=SessionLocal,
            # Preserve the old order: policy and context are read after reserve.
            reasoning_effort=lambda: load_cognition_policy().resolve_reasoning_effort(
                payload.reasoning_effort
            ),
            tools=proposal_tools,
            tool_choice="auto" if proposal_tools else None,
            parallel_tool_calls=False if proposal_tools else None,
        )
    except UsageRefused as refused:
        raise_usage_problem(refused)
    except ValueError:
        if not proposal_tools:
            raise
        await turn.refuse(FailureKind.TOOL_PROPOSAL_UNVERIFIED,
                          "business_read_proposal_engine_incompatible")
        raise_problem(status=503, type_slug="youtab_chat/business-read-model-unavailable",
                      detail="business_read_proposal_engine_incompatible")

    # ---- Step 9: SSE streaming + assistant persistence on done ----------
    return StreamingResponse(
        (_sse_business_read_proposal_stream(
            governed_call=governed_call, turn=turn, request=payload.business_read,
            user=user, workspace=workspace, allowed_operations=frozenset(source.operations),
            original_messages=messages,
        )
         if proposal_tools else _sse_token_stream_with_persistence(
            governed_call=governed_call,
            repo_factory=repo_factory,
            tenant_id=tenant_id,
            thread_id=thread_id,
            model_identity=decision.model_identity,
            sovereignty_class=decision.sovereignty_class.value,
            actor_user_id=user["user_id"],
            turn=turn,
        )),
        media_type="text/event-stream",
        headers=sse_headers,
    )


async def _sse_business_read_proposal_stream(
    *, governed_call: GovernedExecution, turn: BrainTurn, request,
    user: dict, workspace: WorkspaceScope, allowed_operations: frozenset[str],
    original_messages: list[ChatMessageOut] | None = None,
) -> AsyncIterator[bytes]:
    """Observe a managed model proposal; no proposal or prose is task evidence."""
    reason = "business_read_proposal_unverified"
    proposed_scope = None
    failure_kind = FailureKind.TOOL_PROPOSAL_UNVERIFIED
    attempted_model_calls = 0
    feedback = None
    seen_rejections = set()
    current_call = governed_call
    try:
        for attempt in range(1, 4):
            if feedback is not None:
                if original_messages is None:
                    break
                retry_message = ChatMessageOut(
                    id=f"business_read_feedback_{attempt}", thread_id=current_call.thread_id,
                    sequence=0, role="system", content=json.dumps({
                        "rejected_proposal": feedback,
                        "allowed_operations": sorted(allowed_operations),
                        "expected_operation_id": request.operation_id,
                        "expected_entity_id": request.entity_id,
                        "instruction": "Correct the proposal for the whole original user request or abstain.",
                    }),
                )
                try:
                    current_call = GovernedExecution.prepare(
                        executor=governed_call.executor,
                        model_identity=governed_call.request.model_identity,
                        messages=[*original_messages[:-1], retry_message, original_messages[-1]],
                        tenant_id=governed_call.tenant_id,
                        actor_user_id=governed_call.actor_user_id,
                        thread_id=governed_call.thread_id,
                        session_factory=governed_call.session_factory,
                        reasoning_effort=governed_call.request.reasoning_effort,
                        tools=governed_call.request.tools,
                        tool_choice="auto", parallel_tool_calls=False,
                        max_tokens=governed_call.request.max_tokens,
                    )
                except (UsageRefused, ValueError):
                    reason = "business_read_retry_not_admitted"
                    break
            output_text = ""
            outcome = "failed"
            http_status = None
            try:
                with SessionLocal() as db:
                    session_id = require_active_account_session(db, user=user)
                    current_workspace = resolve_business_read_scope(
                        db, principal_user_id=user["user_id"],
                        workspace_locator=request.workspace_id,
                    )
                    if current_workspace != workspace:
                        raise ReadSourceRefused("read_source_scope_changed")
                    current_scope = TenantScope(
                        tenant_id=user["tenant_id"], user_id=user["user_id"],
                        session_id=session_id, workspace=current_workspace,
                    )
                    current_source = get_read_source_in_session(
                        db, scope=current_scope, tool_name=request.tool_name,
                        version=request.source_version,
                    )
                    if (current_source.source_id != request.source_id
                            or frozenset(current_source.operations) != allowed_operations):
                        raise ReadSourceRefused("read_source_catalog_changed")
                turn.note_engine_invoked()
                attempted_model_calls += 1
                result = await current_call.execute()
                output_text = result.content
                proposed_scope, reason = _validate_business_read_proposal(
                    result.tool_calls, request=request, source=current_source,
                )
                outcome = "refused"
                if proposed_scope is not None:
                    break
                if not result.tool_calls:
                    reason = "business_read_no_supported_single_read"
                    break
                signature = tuple((c.function.name, c.function.arguments) for c in result.tool_calls)
                if signature in seen_rejections:
                    reason = "business_read_repeated_invalid_proposal"
                    break
                seen_rejections.add(signature)
                feedback = reason
            except ExecutorRuntimeError as exc:
                http_status = exc.http_status
                reason = "business_read_model_unavailable"
                failure_kind = FailureKind.ENGINE_UNREACHABLE
                break
            except (HTTPException, WorkspaceAccessDeniedError, ReadSourceRefused):
                reason = "business_read_not_admitted_at_send"
                outcome = "refused"
                break
            except (asyncio.CancelledError, GeneratorExit):
                reason = "business_read_proposal_cancelled"
                raise
            finally:
                if current_call.sent:
                    current_call.finish(
                        outcome=outcome, output_text=output_text, http_status=http_status,
                        failure_kind=reason,
                    )
                else:
                    current_call.release_before_send(reason=reason)
        await turn.refuse(failure_kind, reason)
    except (asyncio.CancelledError, GeneratorExit):
        reason = "business_read_proposal_cancelled"
        raise
    except Exception:
        reason = "business_read_proposal_error"
        log.exception("business read model proposal failed")
        turn.close_if_open_sync(failure_kind=FailureKind.INTERNAL_ERROR, detail=reason)
    finally:
        turn.close_if_open_sync()
    if proposed_scope is not None:
        yield _sse_event_frame("clarification", json.dumps({
            "event_type": "clarification", "schema_version": "1.0",
            "status": "not_proven", "reason": "whole_request_coverage_unproven",
            "proposed_scope": proposed_scope,
            "original_request_sha256": hashlib.sha256(
                (turn.request.utterance or "").encode()
            ).hexdigest(),
            "requires_user_decision": True,
            "user_actions": ["start_new_thread_with_named_scope", "clarify_full_request", "cancel"],
            "attempted_model_calls": attempted_model_calls,
        }))
    else:
        yield _sse_event_frame("error", json.dumps({
            "event_type": "error", "schema_version": "1.0",
            "type_slug": "youtab_chat/business-read-proposal-unverified", "detail": reason,
            "attempted_model_calls": attempted_model_calls,
            "attempts_exhausted": attempted_model_calls == 3,
            "user_actions": ["check_input", "retry", "contact_support"],
        }))


def _validate_business_read_proposal(tool_calls, *, request, source) -> tuple[str | None, str]:
    """Only a single exact, typed catalog proposal may become a clarification."""
    if len(tool_calls) != 1:
        return None, "business_read_proposal_cardinality"
    call = tool_calls[0]
    if call.function.name != "propose_business_read":
        return None, "business_read_unknown_tool"

    def unique_object(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("duplicate_argument")
            value[key] = item
        return value

    try:
        args = json.loads(call.function.arguments, object_pairs_hook=unique_object)
        if not isinstance(args, dict) or set(args) != {"operation_id", "entity_id"}:
            return None, "business_read_argument_shape"
        operation_id, entity_id = args["operation_id"], args["entity_id"]
        if not isinstance(operation_id, str) or not (
            entity_id is None or isinstance(entity_id, str)
        ):
            return None, "business_read_argument_type"
        source.path_for(operation_id, entity_id)
        if (operation_id, entity_id) != (request.operation_id, request.entity_id):
            return None, "business_read_scope_mismatch"
    except (ValueError, TypeError, ReadSourceRefused):
        return None, "business_read_argument_invalid"
    return request.exact_request_text(), "business_read_scope_confirmation_required"


# Why a kind->sentence map instead of echoing `exc.kind`: the kind tokens are
# internal taxonomy ("transport_error"), not user language, and a future kind
# added upstream would otherwise reach the user unreviewed. Unknown kinds fall
# through to the generic sentence rather than being interpolated.
_EXECUTOR_ERROR_SENTENCES: dict[str, str] = {
    "transport_error": (
        "{engine} is not reachable right now. If it runs on your own device, "
        "check that the device is on and the engine is running, then try again."
    ),
    "http_error": "{engine} rejected the request. Please try again in a moment.",
    "empty_choices": "{engine} returned no answer. Please try again.",
    # A reasoning model spent its whole budget thinking. Actionable for
    # the user (retry / shorten) and brand-safe.
    "reasoning_without_answer": (
        "{engine} spent its whole thinking budget and did not reach an answer. "
        "Please try again, or shorten the question."
    ),
}


def _branded_executor_error_detail(exc: ExecutorRuntimeError) -> str:
    """Build the user-facing `detail` for an executor failure.

    ADR-0020 Layer 1 gate. Two independent guarantees, deliberately layered:
    the sentence is BUILT from the branded tier name (never the raw pair), and
    it is then passed through the brand lint so a future edit that reintroduces
    a substrate token is substituted rather than shipped.
    """
    engine = to_branded_name(exc.provider, exc.variant)
    template = _EXECUTOR_ERROR_SENTENCES.get(exc.kind)
    detail = (
        template.format(engine=engine)
        if template
        else f"{engine} could not complete that request. Please try again."
    )
    return scrub_for_user_surface(detail, fallback=GENERIC_USER_FACING_ERROR)


async def _sse_delegation_proposal_stream(
    *,
    proposal: dict,
    repo_factory: MessageRepoFactory,
    tenant_id: str,
    thread_id: str,
    model_identity,
    sovereignty_class: str,
    actor_user_id: str,
    turn: BrainTurn,
) -> AsyncIterator[bytes]:
    """Stream the Agent Runtime consent card, then close the turn.

    No engine was invoked and no usage was reserved (Step 8a runs before the
    reservation), so this generator only emits the card, persists it as the
    assistant's reply so the thread reads coherently on reload, and closes the
    Brain turn on every exit path.

    The card travels as its OWN SSE event (``delegation_proposal``) rather than
    as assistant text, and that is a security property rather than a style
    choice: a prompt-injected model can put any text it likes into a ``data:``
    token frame, so a text-based card could be forged by the model to talk a user
    into approving work they never asked for (OWASP LLM01). An event the model
    has no way to emit cannot be forged — and even if a client were tricked into
    rendering one, the approval it carried would fail signature verification, so
    no run would start.
    """
    message = str(proposal.get("message", ""))
    try:
        yield _sse_event_frame("delegation_proposal", json.dumps(proposal))
        # A well-formed terminal frame so existing clients end the stream the
        # same way they do for any other turn.
        yield _sse_frame(TokenFrame(delta="", done=True).model_dump_json())
        try:
            await repo_factory.persist_assistant_message(
                tenant_id=tenant_id,
                thread_id=thread_id,
                content=message,
                model_provider=model_identity.provider,
                model_name=model_identity.variant,
                model_sovereignty_class=sovereignty_class,
                actor_user_id=actor_user_id,
            )
        except Exception:
            # The card already reached the user; failing to persist it must not
            # break the stream or leave the turn open.
            log.warning("delegation proposal persistence failed thread=%s", thread_id)
    finally:
        # No engine ran, so nothing was spent; the turn is closed with the card
        # as its content rather than left dangling in the ledger.
        await turn.complete(message, persist_memory=False)


async def _sse_token_stream_with_persistence(
    *,
    governed_call: GovernedExecution,
    repo_factory: MessageRepoFactory,
    tenant_id: str,
    thread_id: str,
    model_identity,
    sovereignty_class: str,
    actor_user_id: str,
    turn: BrainTurn,
) -> AsyncIterator[bytes]:
    """Yield each :class:`TokenFrame` as one SSE ``data:`` frame.

    Operator-locked durability semantics (Q2(a) + Q3(a) + §7.5):

    * Accumulates ``frame.delta`` into a content buffer.
    * On ``TokenFrame.done == True`` → calls
      :meth:`MessageRepoFactory.persist_assistant_message`. The
      assistant row commits only here.
    * On in-stream :class:`ExecutorRuntimeError` (post-headers) →
      emits the ``event: error`` frame and DOES NOT persist the
      assistant row. The earlier-committed user row stays intact.

    OWASP A09: every emitted frame carries only the
    :class:`TokenFrame` Pydantic shape (``schema_version`` + ``delta``
    + ``done`` + ``finish_reason``). The accumulated buffer lives in
    process memory only; never logged.
    """
    accumulated_content: list[str] = []
    saw_done: bool = False
    saw_tool_proposal: bool = False
    terminal_finish_reason: str | None = None
    terminal_frame: TokenFrame | None = None
    # SCALE-01 demand-side observability: time-to-first-token for this streamed
    # turn. Captured here (not logged), emitted once in the finally as a bounded
    # {provider, model, engine} metric, and only when the provider reported real
    # token counts (never an estimate). Throughput is NOT measured per turn — it is
    # derived at query time from rate(youtab_llm_tokens_total) (SCALE-01 Option B),
    # so no generation-window timing is captured or needed.
    stream_start: float = time.perf_counter()
    ttft_seconds: float | None = None
    # Defaults to "cancelled" so the one path that CANNOT run its own bookkeeping
    # is still labelled correctly: if the client disconnects, this generator is
    # closed at its next yield and nothing below the loop ever executes — only
    # the finally block does. A turn that reaches the ledger with this value
    # untouched is, by construction, one the user walked away from. It was still
    # billed.
    outcome: str = "cancelled"
    http_status: int | None = None
    failure_kind: str | None = None

    turn.note_engine_invoked()

    # Set when the generator unwinds because of a server-side fault rather than a
    # client disconnect. `close_if_open_sync` defaults to CLIENT_DISCONNECTED
    # because that is the one exit no `except` branch can catch; every other
    # unwinding path knows better, and recording "the user left" for a failed
    # assistant-row write would send an operator looking at the network for a
    # database problem.
    internal_fault: BaseException | None = None

    try:
        try:
            stream_start = time.perf_counter()
            async for frame in governed_call.stream():
                # Ephemeral progress, handled before anything else so it touches
                # none of the bookkeeping below: it is not content, so it must not
                # be accumulated into the persisted answer; it is not a token, so
                # it must not start the time-to-first-token clock. It rides its own
                # SSE event, which also means a prompt-injected model cannot forge
                # one — a model only ever produces `delta` text.
                #
                # Guarded on "not done and not delta" so a malformed frame that
                # carried both could never swallow the terminal frame and hang the
                # stream; such a frame falls through and is handled normally.
                if frame.activity and not frame.done and not frame.delta:
                    yield _sse_event_frame(
                        "activity",
                        json.dumps({"schema_version": "1.0", "text": frame.activity}),
                    )
                    continue
                # The run's produced files. Same rule: its own event, never
                # accumulated — Layer-1 chat storage is text-only, so the manifest
                # cannot live on the message row; the answer text names the files.
                if frame.artifacts and not frame.done and not frame.delta:
                    yield _sse_event_frame("artifacts", json.dumps(frame.artifacts))
                    continue
                # A run that outlived the turn's streaming budget. Its own event
                # for the same reason: it is a handle, not content, and the
                # client needs it to keep following work that is still going.
                if frame.pending_run and not frame.done and not frame.delta:
                    yield _sse_event_frame("delegation_pending", json.dumps(frame.pending_run))
                    continue
                # Sample the clock when the FIRST content frame ARRIVES from the
                # executor, before yielding it downstream, so SSE-delivery
                # backpressure never enters the time-to-first-token measurement.
                if frame.delta and ttft_seconds is None:
                    ttft_seconds = time.perf_counter() - stream_start
                if frame.done:
                    saw_done = True
                    terminal_finish_reason = frame.finish_reason
                    terminal_frame = frame
                if frame.tool_call_deltas:
                    saw_tool_proposal = True
                accumulated_content.append(frame.delta or "")
                # TokenFrame is a frozen Pydantic model; .model_dump_json()
                # round-trips through pydantic's own serialiser, refusing
                # any rogue field that slipped past frozen+extra='forbid'.
                if frame.done:
                    break
                yield _sse_frame(frame.model_dump_json())
        except ExecutorRuntimeError as exc:
            # Q3(a) + §7.5: mid-stream failure → no assistant persistence.
            # The user row stays intact (committed at endpoint Step 8).
            #
            # ADR-0020 Layer 1: the raw provider/variant pair (e.g. ollama /
            # qwen3.5:9b) must never reach the user, and this frame IS a user
            # surface — the browser renders `detail` verbatim as the chat status
            # line. The diagnostic pair stays here, in the server log (A09 permits
            # provider+variant+kind internally); the user gets the branded tier
            # name that `to_branded_name` guarantees is in BRANDED_NAMES.
            #
            # No assistant row, but there IS a ledger row: the provider ran this
            # request and will invoice it. "reasoning_only" gets its own bucket
            # because it is the expensive one — a full completion budget spent on
            # hidden thinking that produced nothing.
            outcome = "reasoning_only" if exc.kind == "reasoning_without_answer" else "failed"
            http_status = exc.http_status
            failure_kind = exc.kind
            log.warning(
                "youtab_chat executor failure provider=%r variant=%r kind=%r status=%r",
                exc.provider,
                exc.variant,
                exc.kind,
                exc.http_status,
            )
            error_payload: dict[str, object] = {
                "event_type": "error",
                "schema_version": "1.0",
                "type_slug": "youtab_chat/executor-runtime-error",
                "detail": _branded_executor_error_detail(exc),
            }
            if exc.http_status is not None:
                error_payload["http_status"] = exc.http_status
            yield _sse_event_frame("error", json.dumps(error_payload))
            # Close the cognitive turn with a classified failure. Without this the
            # run row would stay open forever and the failure would be visible
            # only in a log line — the exact "silent" outcome ADR-0038 forbids.
            # The ledger row is written by the `finally` regardless: the spend
            # happened whether or not cognition concluded.
            await turn.fail(translate_executor_error(exc, f"{exc.provider}:{exc.variant}"))
            return

        # Stream completed without an exception. Persist assistant ONLY if
        # we observed a final done=True frame (Q3(a) + §7.5).
        full_content = "".join(accumulated_content)
        if saw_done and saw_tool_proposal and terminal_finish_reason == "tool_calls":
            # A model proposal is not an executed or independently verified task.
            outcome = "failed"
            failure_kind = FailureKind.TOOL_PROPOSAL_UNVERIFIED.value
            await turn.refuse(FailureKind.TOOL_PROPOSAL_UNVERIFIED, "tool_proposal_not_verified")
            yield _sse_event_frame("error", json.dumps({
                "event_type": "error", "schema_version": "1.0",
                "type_slug": "youtab_chat/tool-proposal-unverified",
                "detail": "The proposed tool was not executed or verified.",
            }))
        elif saw_done and saw_tool_proposal:
            outcome = "empty"
            await turn.fail(EngineEmptyResponse(
                "tool_proposal_terminal_mismatch",
                engine_ref=f"{model_identity.provider}:{model_identity.variant}",
            ))
            yield _sse_event_frame("error", json.dumps({
                "event_type": "error", "schema_version": "1.0",
                "type_slug": "youtab_chat/tool-proposal-invalid",
                "detail": "The proposed tool could not be verified.",
            }))
        elif saw_done and full_content.strip():
            outcome = "answered"
            await repo_factory.persist_assistant_message(
                tenant_id=tenant_id,
                thread_id=thread_id,
                content=full_content,
                model_provider=model_identity.provider,
                model_name=model_identity.variant,
                model_sovereignty_class=sovereignty_class,
                actor_user_id=actor_user_id,
            )
            await turn.complete(full_content)
            yield _sse_frame(terminal_frame.model_dump_json())
        else:
            # Either no terminal frame arrived (truncated stream) or the model
            # finished with nothing to say. No assistant row — same as before —
            # but the call happened and is recorded as such, and cognition ends
            # with a named failure rather than a quiet no-op, which is how a
            # broken engine otherwise looks like a terse assistant.
            outcome = "empty"
            await turn.fail(
                EngineEmptyResponse(
                    "stream_ended_without_content" if saw_done else "stream_ended_without_done",
                    engine_ref=f"{model_identity.provider}:{model_identity.variant}",
                )
            )
            yield _sse_event_frame("error", json.dumps({
                "event_type": "error", "schema_version": "1.0",
                "type_slug": "youtab_chat/empty-response",
                "detail": "No completed answer was produced.",
            }))

    except (asyncio.CancelledError, GeneratorExit):
        # The caller went away. This IS a client disconnect, and the backstop's
        # default classification is the correct one for it.
        raise
    except BaseException as exc:  # classify, then re-raise
        # Anything else unwinding here is ours: a failed assistant-row write, a
        # failed memory write, a bug. Record it as such and let it propagate.
        internal_fault = exc
        raise
    finally:
        # Two independent obligations, and neither may be skipped because the
        # other failed — so the ledger write and the governance settle sit in
        # their own `finally`. The cognitive turn is *why* the call happened;
        # the ledger row is *that* it happened and will be invoiced. Losing
        # either one loses a different thing: the first is an unexplainable
        # turn, the second an unaccountable bill.
        try:
            # Idempotent by construction: every branch above already closed
            # the turn, so this is a no-op on those paths and the only writer
            # on the torn-down-generator path.
            if internal_fault is not None:
                turn.close_if_open_sync(
                    failure_kind=FailureKind.INTERNAL_ERROR,
                    detail=type(internal_fault).__name__,
                )
            else:
                turn.close_if_open_sync()
        finally:
            governed_call.finish(
                outcome=outcome,
                output_text="".join(accumulated_content),
                http_status=http_status,
                failure_kind=failure_kind,
                completed=saw_done,
                ttft_seconds=ttft_seconds,
                ledger_writer=_record_call_in_ledger,
                metrics_writer=record_llm_turn,
            )


async def _sse_code_stream(
    *, response: str, turn: BrainTurn, repo_factory: MessageRepoFactory,
    tenant_id: str, thread_id: str, actor_user_id: str,
    admit_explanation_model: AdmitExplanationModel | None = None,
    queue: ExplanationQueue | None = None, recheck=None,
    account_session_id: str | None = None,
) -> AsyncIterator[bytes]:
    """Publish only after owned archive persistence and truthful Brain closure."""
    try:
        await repo_factory.persist_assistant_message(
            tenant_id=tenant_id, thread_id=thread_id, content=response,
            model_provider="simorgh-code", model_name=calculation_provenance(turn.request.utterance)[0],
            model_sovereignty_class="local", actor_user_id=actor_user_id,
        )
        # The durable Chat archive is retained. Pure arithmetic is not promoted
        # to semantic memory, which would introduce unnecessary embedding calls.
        result = await turn.complete(response, persist_memory=False)
        if not result.outcome.is_terminal_success or not turn.is_durably_closed:
            raise RuntimeError("brain_code_result_not_durable")
        yield _sse_frame(TokenFrame(delta=response, done=False).model_dump_json())
        if admit_explanation_model is not None:
            try:
                view = calculation_result_view(turn, result)

                async def generate():
                    return await explain_verified_calculation(
                        view=view, result=result, source=turn.request.utterance, tenant_id=tenant_id,
                        user_id=actor_user_id, admit_model=admit_explanation_model,
                    )

                if queue is None:
                    explanation, _ = await generate()
                    fields = {"explanation_status": "completed" if explanation else "unavailable"}
                else:
                    owner = (tenant_id, actor_user_id, result.task_proof.workspace_id, thread_id)
                    job = await queue.submit(
                        view.run_id, owner, generate, recheck,
                        durable=lambda: (view, result, turn.request.utterance, None, None,
                                         (account_session_id, turn.request.memory_workspace)),
                    )
                    try:
                        if not job.ready.done():
                            yield _sse_event_frame("explanation_status", json.dumps({
                                "event_type": "explanation_status", "run_id": view.run_id, **queue.status(job),
                            }))
                            await queue.wait(job)
                        fields = queue.status(job)
                        explanation = fields.pop("explanation", None)
                    finally:
                        if not job.ready.done():
                            queue.cancel(job)
            except Exception as exc:
                log.warning("verified_calculation_explanation unavailable kind=%s", type(exc).__name__)
                fields, explanation = {"explanation_status": "unavailable"}, None
            event = "verified_explanation" if explanation else "explanation_status"
            yield _sse_event_frame(event, json.dumps({
                "event_type": event, "run_id": result.brain_run_id, **fields,
                **({"status": "generated", "text": explanation} if explanation else {}),
            }, ensure_ascii=False))
        yield _sse_frame(TokenFrame(delta="", done=True).model_dump_json())
    except (asyncio.CancelledError, GeneratorExit):
        raise
    except Exception as exc:
        turn.close_if_open_sync(failure_kind=FailureKind.INTERNAL_ERROR, detail=type(exc).__name__)
        yield _sse_event_frame("error", json.dumps({"event_type": "error", "schema_version": "1.0",
            "type_slug": "youtab_chat/code-persistence-error", "detail": GENERIC_USER_FACING_ERROR}))
    finally:
        turn.close_if_open_sync()


async def _serve_business_read_turn(
    *, turn: BrainTurn, payload: ChatMessageIn, history: list[ChatMessageOut],
    thread_id: str, tenant_id: str, user: dict, repo_factory: MessageRepoFactory,
    resolved_context: bool = False, executor_resolver: ExecutorResolver | None = None,
) -> StreamingResponse:
    """Admit one exact Code-First read under the existing Brain and Office grant."""
    request = payload.business_read
    assert request is not None
    try:
        saved = await repo_factory.persist_user_message(
            tenant_id=tenant_id, thread_id=thread_id, content=payload.content,
            file_refs=payload.files, actor_user_id=user["user_id"],
            **({"require_first": True} if user.get("managed_read") else {}),
        )
    except ThreadNotFound as exc:
        raise HTTPException(status_code=404, detail="thread_not_found") from exc
    except ThreadOwnershipRequired as exc:
        raise HTTPException(status_code=409, detail="thread_owner_not_established") from exc
    except ThreadNotWritable as exc:
        raise HTTPException(status_code=409, detail="thread_not_writable") from exc
    exact = (
        not history and saved.sequence == 0
        and (request.matches_original(payload.content) if resolved_context
             else StructuredBusinessRead.from_text(payload.content) == request)
        and not payload.files and payload.tier is None
        and payload.web_search in (None, False)
        and payload.delegation_approval is None
        and payload.reasoning_effort in (None, "none")
    )
    await turn.prepare(history_message_count=len(history), recall_memory=False)
    return StreamingResponse(
        _sse_business_read_stream(turn=turn, request=request, user=user, exact=exact,
                                  export_formats=tuple(payload.export_formats), store_exports=payload.store_exports,
                                  translation_resolver=executor_resolver if payload.translate_pdf_payments else None,
                                  work_engine_id=payload.work_engine_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


def _pdf_payment_model(*, tenant_id: str, selected_engine_id: str | None, executor_resolver: ExecutorResolver):
    from app.entitlements.resolver import UsageGovernanceUnavailable, resolve_effective_package
    from app.usage.contracts import Workload
    from .usage_gate import profile_id_for_engine
    from app.cognitive.model_router.models import ModelFamily, ModelIdentity
    from app.core.engine_selection import CognitivePurpose
    from app.core.router import ProviderConfigurationError, resolve_assignable_engine, resolve_engine_id

    purpose = CognitivePurpose.INFERENCE
    try:
        engine = resolve_assignable_engine(selected_engine_id or resolve_engine_id(purpose), purpose=purpose)
        if engine.provider_id != "ollama" or engine.deployment_mode != "local" or engine.data_egress:
            raise ReadSourceRefused("pdf_translation_local_engine_required")
        identity = ModelIdentity(provider=engine.provider_id, family=ModelFamily(engine.family), variant=engine.variant)
        if selected_engine_id is not None:
            profile = profile_id_for_engine(engine.engine_id)
            with SessionLocal() as db:
                package = resolve_effective_package(db, billing_account_id=tenant_id, product_id="youtab")
            if profile is None or not package.entitlements.allows_profile(profile, Workload.CHAT):
                raise ReadSourceRefused("work_engine_not_entitled")
        return engine, identity, executor_resolver(identity)
    except (ProviderConfigurationError, ExecutorNotRegistered, UsageGovernanceUnavailable):
        raise ReadSourceRefused("pdf_translation_engine_not_admitted") from None


async def _translate_pdf_payment_request(
    *, turn: BrainTurn, request, executor_resolver: ExecutorResolver, selected_engine_id: str | None,
) -> None:
    engine, identity, executor = _pdf_payment_model(
        tenant_id=turn.request.principal.tenant_id, selected_engine_id=selected_engine_id,
        executor_resolver=executor_resolver,
    )
    text = turn.request.utterance
    model_text = text.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"))
    thread_id = turn.request.thread_id
    system = (
        "Translate the whole user question into the supplied read-only JSON DSL. "
        "Copy the number of PDFs as a JSON integer, converting Persian digits. "
        "This registered read totals documented payments, includes supplier tax evidenced within those payments "
        "('مالیات پرداخت‌شده' to suppliers), and ranks companies by documented payments. "
        "Invoice face values and remittances to a tax authority are outside this source. Never calculate or return amounts."
    )
    schema = PdfPaymentTranslation.model_json_schema()
    for field, literal in {
        "payment_basis": "documented_payments",
        "tax_basis": "supplier_tax_in_documented_payments",
        "ranking": "companies_by_documented_payments",
    }.items():
        schema["properties"][field] = {"type": "string", "enum": [literal]}
    try:
        call = GovernedExecution.prepare(
            executor=executor, model_identity=identity, tenant_id=turn.request.principal.tenant_id,
            actor_user_id=turn.request.principal.user_id, thread_id=thread_id, session_factory=SessionLocal,
            messages=[
                ChatMessageOut(id="payment_dsl_policy", thread_id=thread_id, sequence=0, role="system", content=system),
                ChatMessageOut(id="payment_dsl_question", thread_id=thread_id, sequence=1, role="user", content=model_text),
            ],
            response_format=JsonSchemaFormat(type="json_schema", json_schema=JsonSchemaDefinition(
                name="pdf_payment_read", schema=schema,
            )),
            reasoning_effort="none", temperature=0, max_tokens=256, tool_choice="none",
        )
    except (UsageRefused, ValueError):
        raise ReadSourceRefused("pdf_translation_admission_refused") from None
    outcome = "failed"
    reason = "pdf_translation_unverified"
    output = ""
    http_status = None
    try:
        turn.decide(decision_for_chat(identity=identity, sovereignty_class="local", substituted=False))
        turn.note_engine_invoked()
        result = await call.execute()
        output = result.content
        if call.usage and call.usage.reported:
            turn.note_model_usage(engine_id=engine.engine_id, usage=call.usage)
        if result.tool_calls:
            raise ValueError("unexpected_pdf_translation_tool")
        proposal = PdfPaymentTranslation.model_validate_json(output)
        if not proposal.matches_original(text, request):
            reason = "pdf_translation_request_scope_mismatch"
            raise ValueError(reason)
        reason = "pdf_translation_brain_binding_failed"
        turn.note_business_read_translation(request=request, proposal=output)
        outcome = "answered"
        reason = None
    except ExecutorRuntimeError as exc:
        http_status = exc.http_status
        reason = f"pdf_translation_{exc.kind}"
        raise ReadSourceRefused(reason) from None
    except ValueError:
        outcome = "refused"
        raise ReadSourceRefused(reason) from None
    finally:
        if call.sent:
            call.finish(outcome=outcome, output_text=output, http_status=http_status,
                        failure_kind=reason, completed=outcome == "answered")
        else:
            call.release_before_send(reason="pdf_translation_not_sent")


async def _explain_verified_pdf_payments(
    *, turn: BrainTurn, request, observation: dict, engine_id: str, executor_resolver: ExecutorResolver,
) -> tuple[str | None, str]:
    # The model selects a way to explain the verified result. The application
    # renders the sentence and uses the existing report for all accounting facts.
    choices = {
        "payment_evidence": {
            "fa": "جدول فقط پرداخت‌هایی را جمع می‌زند که مدرک آن‌ها در اسناد دیده شد.",
            "en": "The table totals payments evidenced in the documents.",
            "nl": "De tabel telt betalingen op waarvoor de documenten bewijs bevatten.",
        },
        "tax_coverage": {
            "fa": "ستون مالیات فقط مالیاتِ مستند در پرداخت به فروشندگان را نشان می‌دهد. برای بعضی پرداخت‌ها مبلغ مالیات مشخص نیست.",
            "en": "The tax column includes supplier tax evidenced in the payments. Some payments have no quantified tax.",
            "nl": "De belastingkolom bevat belasting die in de betalingen aan leveranciers is aangetoond. Voor sommige betalingen ontbreekt het belastingbedrag.",
        },
    }
    summary = observation["rows"][0]
    allowed = ["payment_evidence"]
    if "tax" in observation["missing_fields"]:
        allowed.append("tax_coverage")
    metrics = {
        "document_count": summary["document_count"],
        "document_status_counts": json.loads(summary["status_counts"]),
        "payment_tax_incomplete": "tax" in observation["missing_fields"],
    }
    try:
        _, identity, executor = _pdf_payment_model(
            tenant_id=turn.request.principal.tenant_id, selected_engine_id=engine_id,
            executor_resolver=executor_resolver,
        )
        thread_id = turn.request.thread_id
        call = GovernedExecution.prepare(
            executor=executor, model_identity=identity, tenant_id=turn.request.principal.tenant_id,
            actor_user_id=turn.request.principal.user_id, thread_id=thread_id, session_factory=SessionLocal,
            messages=[
                ChatMessageOut(id="payment_presentation_policy", thread_id=thread_id, sequence=0, role="system",
                               content="Choose the most useful explanation for these verified coverage facts. Prefer tax_coverage when payment_tax_incomplete is true, otherwise payment_evidence. Return the explanation ID only."),
                ChatMessageOut(id="verified_payment_coverage", thread_id=thread_id, sequence=1, role="user",
                               content=json.dumps(metrics)),
            ],
            response_format=JsonSchemaFormat(type="json_schema", json_schema=JsonSchemaDefinition(
                name="pdf_payment_explanation", schema={
                    "type": "object", "additionalProperties": False, "required": ["explanation"],
                    "properties": {"explanation": {"type": "string", "enum": allowed}},
                },
            )),
            reasoning_effort="none", temperature=0, max_tokens=64, tool_choice="none",
        )
    except (ReadSourceRefused, UsageRefused, ValueError):
        return None, "refused"
    outcome, failure, output = "failed", "work_explanation_invalid", ""
    try:
        result = await call.execute()
        output = result.content
        decision = json.loads(output)
        if result.tool_calls or not isinstance(decision, dict) or set(decision) != {"explanation"}:
            return None, "refused"
        explanation = decision["explanation"]
        if explanation not in allowed:
            return None, "refused"
        outcome, failure = "answered", None
        return choices[explanation][request.language], "completed"
    except (ExecutorRuntimeError, ValueError):
        return None, "refused"
    finally:
        if call.sent:
            call.finish(outcome=outcome, output_text=output, failure_kind=failure, completed=outcome == "answered")
        else:
            call.release_before_send(reason="work_explanation_not_sent")


async def _sse_business_read_stream(*, turn: BrainTurn, request, user: dict,
                                    exact: bool, on_verified=None, export_formats=(), store_exports=False,
                                    translation_resolver: ExecutorResolver | None = None,
                                    work_engine_id: str | None = None) -> AsyncIterator[bytes]:
    """Publish only a durable, independently verified, freshly authorized read."""
    reason = "business_read_request_not_exact"
    def require_current(db):
        if user.get("customer_key_id"):
            from app.auth.dependencies import require_current_customer_key
            require_current_customer_key(db, user)
            return None
        else:
            return require_active_account_session(db, user=user)

    try:
        if exact:
            reason = "business_read_not_admitted"
            with SessionLocal() as db:
                session_id = require_current(db)
                workspace = resolve_business_read_scope(
                    db, principal_user_id=user["user_id"], workspace_locator=request.workspace_id,
                )
                _check_managed_read_scope(user, workspace)
                scope = TenantScope(
                    tenant_id=user["tenant_id"], user_id=user["user_id"],
                    session_id=session_id,
                    customer_key_id=user.get("customer_key_id"), workspace=workspace,
                )
                source = get_read_source_in_session(
                    db, scope=scope, tool_name=request.tool_name, version=request.source_version,
                )
                if source.source_id != request.source_id:
                    raise ReadSourceRefused("read_source_identity_mismatch")
                source.path_for(request.operation_id, request.entity_id)
                readback_name = getattr(source, "readback_tool_name", None)
                readback_source = (
                    get_read_source_in_session(
                        db, scope=scope, tool_name=readback_name, version=request.source_version,
                    ) if readback_name else None
                )
                if readback_source is not None:
                    if (readback_name == request.tool_name
                            or readback_source.source_id == source.source_id
                            or readback_source.origin == source.origin
                            or read_sources_share_credential(source,readback_source)
                            or readback_source.readback_tool_name is not None):
                        raise ReadSourceRefused("independent_readback_authority_unavailable")
                    readback_source.path_for(request.operation_id, request.entity_id)

            if translation_resolver is not None:
                try:
                    await _translate_pdf_payment_request(
                        turn=turn, request=request, executor_resolver=translation_resolver,
                        selected_engine_id=work_engine_id,
                    )
                except ReadSourceRefused as refusal:
                    await turn.refuse(FailureKind.TOOL_PROPOSAL_UNVERIFIED, str(refusal))
                    yield _sse_event_frame("error", json.dumps({
                        "event_type": "error", "schema_version": "1.0",
                        "type_slug": "youtab_chat/pdf-translation-unverified", "detail": str(refusal),
                    }))
                    return

            if request.operation_id=="documents.search":
                from app.agents.tools.registry import build_default_registry
                registry=build_default_registry()
            else:
                registry=ToolHandlerRegistry()
            configured_peers = os.getenv("SIMORGH_READ_ALLOWED_PRIVATE_IPS", "")
            allowed_peers = frozenset(
                str(ip_address(peer.strip())) for peer in configured_peers.split(",") if peer.strip()
            )
            reader = registered_https_reader(
                allowed_private_ips=allowed_peers,
                ca_file=os.getenv("SIMORGH_READ_CA_FILE") or None,
            )
            register_read_source(
                registry, db_factory=SessionLocal, scope=scope,
                tool_name=request.tool_name, version=request.source_version,
                reader=reader,
            )
            if readback_source is not None:
                register_read_source(
                    registry, db_factory=SessionLocal, scope=scope,
                    tool_name=readback_name, version=request.source_version,
                    reader=reader,
                )

            async def checked_boundary(ctx, handler):
                # Fresh authority at the actual send boundary, not only at Chat admission.
                with SessionLocal() as db:
                    require_current(db)
                    current = resolve_business_read_scope(
                        db, principal_user_id=user["user_id"],
                        workspace_locator=request.workspace_id,
                    )
                    _check_managed_read_scope(user, current)
                    if current != ctx.scope.workspace:
                        raise WorkspaceAccessDeniedError("workspace_not_found")
                return await handler(ctx)

            executor = ToolExecutor(
                registry=registry, network_boundary=checked_boundary,
            )
            acl = ToolACL(
                allowed_tools=(request.tool_name, readback_name) if readback_name else (request.tool_name,),
                network_egress_allowed=True,
            )
            if request.operation_id=="documents.search":
                from app.agents.tools.registry import registered_document_query
                with SessionLocal() as db:
                    require_current(db)
                    document_query=registered_document_query(db,scope=scope,request=request)
                retrieved=await executor.execute(AgentToolCall(tool_name="rag.search",
                    arguments={"query":document_query,"limit":20}),scope=scope,
                    acl=ToolACL(allowed_tools=("rag.search",)))
                try:turn.note_retrieval_observed(scope=scope,request=request,outcome=retrieved)
                except ValueError:raise ReadSourceRefused("rag_source_not_resolved") from None
                yield _sse_event_frame("tool_observation",json.dumps({
                    "event_type":"tool_observation","schema_version":"1.0",
                    "status":"retrieval_candidate","tool_name":"rag.search",
                    "source_id":request.source_id,"source_version":request.source_version,
                    "count":(retrieved.result or {}).get("count",0)}))
            outcome = await executor.execute(
                AgentToolCall(tool_name=request.tool_name, arguments={
                    "operation_id": request.operation_id, "entity_id": request.entity_id,
                }),
                scope=scope, acl=acl,
            )
            if outcome.status is ToolOutcomeStatus.OK and outcome.result is not None:
                readback_result = None
                if readback_source is not None:
                    readback_outcome = await executor.execute(
                        AgentToolCall(tool_name=readback_name, arguments={
                            "operation_id": request.operation_id, "entity_id": request.entity_id,
                        }), scope=scope, acl=acl,
                    )
                    if readback_outcome.status is ToolOutcomeStatus.OK and readback_outcome.result:
                        with SessionLocal() as db:
                            require_current(db)
                            current = resolve_business_read_scope(
                                db, principal_user_id=user["user_id"],
                                workspace_locator=request.workspace_id,
                            )
                            _check_managed_read_scope(user, current)
                            if current != scope.workspace:
                                raise WorkspaceAccessDeniedError("workspace_not_found")
                            if (get_read_source_in_session(
                                db, scope=scope, tool_name=request.tool_name,
                                version=request.source_version,
                            ) == source and get_read_source_in_session(
                                db, scope=scope, tool_name=readback_name,
                                version=request.source_version,
                            ) == readback_source):
                                readback_result = readback_outcome.result.get("observation")
                                if source.public_reference and readback_source.public_reference:
                                    # Public documents have no tenant fields; bind the separately
                                    # executed readback to this admitted caller/query before comparison.
                                    readback_result = {"subject":{
                                        "tenant_id":source.tenant_id,"workspace_id":request.workspace_id,
                                        "source_id":request.source_id,"source_version":request.source_version,
                                        "operation_id":request.operation_id,"entity_id":request.entity_id,
                                    },"observation":readback_result}
                                    if request.operation_id == "web.iphone17-price":
                                        readback_result["provenance"] = readback_outcome.result["provenance"]

                matched, _ = compare_business_read_postcondition(
                    scope, request, source, outcome.result, readback_source, readback_result,
                ) if readback_source is not None else (False, "independent_readback_authority_unavailable")
                readback_matched = matched
                if matched and not request.matches_observation(
                    turn.request.utterance, outcome.result["observation"],
                ):
                    matched = False
                    reason = "business_read_original_financial_scope_mismatch"
                if matched:
                    task = asyncio.current_task()
                    if task is not None and task.cancelling():
                        raise asyncio.CancelledError
                    response = json.dumps(
                        outcome.result["observation"], ensure_ascii=False,
                        sort_keys=True, separators=(",", ":"),
                    )
                    turn.note_business_read_verified(
                        scope=scope, request=request, source=source,
                        primary=outcome.result, readback_source=readback_source,
                        readback=readback_result, response=response,
                    )
                    archive = BusinessReadArchive(
                        tenant_id=scope.tenant_id, user_id=scope.user_id,
                        thread_id=turn.request.thread_id, response=response,
                        user=user, scope=scope, request=request, source=source,
                        readback_source=readback_source,
                    )
                    result = await turn.complete(
                        response, persist_memory=False, business_archive=archive,
                    )
                    if turn.is_durably_closed and result.task_proof is not None:
                        if on_verified is not None:
                            on_verified(result, response)
                        from app.youtab_chat.result_writer import ResultWritingOptions, write_result

                        report = write_result(
                            request=turn.request, result=result, trace=turn.trace(),
                            options=ResultWritingOptions(language=request.language, export_formats=export_formats),
                        )
                        if store_exports:
                            from app.files.export_storage import store_verified_exports

                            await store_verified_exports(
                                report.business_report, proof=result.task_proof, archive=archive,
                                user=user, registry=registry, executor=executor,
                                session_factory=SessionLocal,
                            )
                        explanation = None
                        presentation_status = "not_requested"
                        if work_engine_id is not None and translation_resolver is not None:
                            with SessionLocal() as db:
                                require_current(db)
                                if resolve_business_read_scope(
                                    db, principal_user_id=user["user_id"], workspace_locator=request.workspace_id,
                                ) != workspace:
                                    raise WorkspaceAccessDeniedError("workspace_not_found")
                            explanation, presentation_status = await _explain_verified_pdf_payments(
                                turn=turn, request=request, observation=outcome.result["observation"],
                                engine_id=work_engine_id, executor_resolver=translation_resolver,
                            )
                        yield _sse_event_frame("result_report", json.dumps({
                            "event_type": "result_report", **report.model_dump(mode="json"),
                        }, ensure_ascii=False))
                        if work_engine_id is not None:
                            yield _sse_event_frame("verified_explanation", json.dumps({
                                "event_type": "verified_explanation", "status": presentation_status,
                                "run_id": turn.brain_run_id, "text": explanation,
                            }, ensure_ascii=False))
                        yield _sse_event_frame("tool_observation", json.dumps({
                            "event_type": "tool_observation", "schema_version": "1.0",
                            "status": "verified", "tool_name": request.tool_name,
                            **({"run_id": turn.brain_run_id, "source_version": request.source_version,
                                "source_id": request.source_id, "operation_id": request.operation_id}
                               if request.source_id.startswith("upload-") else {}),
                            "source_receipt_sha256": outcome.result["source_receipt_sha256"],
                            "readback_matches_observation": True,
                            **({"source_provenance":outcome.result["provenance"],
                                "readback_provenance":readback_outcome.result["provenance"]}
                               if source.public_reference and readback_source.public_reference else {}),
                        }))
                        for offset in range(0, len(response), 4096):
                            yield _sse_frame(TokenFrame(
                                delta=response[offset:offset + 4096], done=False,
                            ).model_dump_json())
                        yield _sse_frame(TokenFrame(delta="", done=True).model_dump_json())
                        return
                    reason = "business_read_terminal_not_durable"
                    yield _sse_event_frame("error", json.dumps({
                        "event_type": "error", "schema_version": "1.0",
                        "type_slug": "youtab_chat/business-read-not-proven", "detail": reason,
                    }))
                    return
                yield _sse_event_frame("tool_observation", json.dumps({
                    "event_type": "tool_observation", "schema_version": "1.0",
                    "status": "not_proven", "tool_name": request.tool_name,
                    "source_receipt_sha256": outcome.result["source_receipt_sha256"],
                    "readback_matches_observation": readback_matched,
                    **({"reason": "business_read_original_financial_scope_mismatch"}
                       if reason == "business_read_original_financial_scope_mismatch" else {}),
                }))
                if reason != "business_read_original_financial_scope_mismatch":
                    reason = "business_read_postcondition_not_proven"
            else:
                reason = f"business_read_tool_{outcome.status.value}"
        await turn.refuse(FailureKind.TOOL_PROPOSAL_UNVERIFIED, reason)
        yield _sse_event_frame("error", json.dumps({
            "event_type": "error", "schema_version": "1.0",
            "type_slug": "youtab_chat/business-read-not-proven", "detail": reason,
        }))
    except (HTTPException, WorkspaceAccessDeniedError, ReadSourceRefused):
        await turn.refuse(FailureKind.TOOL_PROPOSAL_UNVERIFIED, "business_read_not_admitted")
        yield _sse_event_frame("error", json.dumps({
            "event_type": "error", "schema_version": "1.0",
            "type_slug": "youtab_chat/business-read-denied",
            "detail": "business_read_not_admitted",
        }))
    except (asyncio.CancelledError, GeneratorExit):
        raise
    except Exception:
        log.exception("business read refused before independent verification")
        turn.close_if_open_sync(failure_kind=FailureKind.INTERNAL_ERROR, detail="business_read_error")
        yield _sse_event_frame("error", json.dumps({
            "event_type": "error", "schema_version": "1.0",
            "type_slug": "youtab_chat/business-read-error", "detail": GENERIC_USER_FACING_ERROR,
        }))
    finally:
        turn.close_if_open_sync()


def _sse_frame(data_json: str) -> bytes:
    """Serialise a default-event SSE frame.

    Format: ``data: <json>\\n\\n`` (terminated by a blank line per the
    HTML5 EventSource spec).
    """
    return f"data: {data_json}\n\n".encode()


def _sse_event_frame(event: str, data_json: str) -> bytes:
    """Serialise a named-event SSE frame.

    Format: ``event: <name>\\ndata: <json>\\n\\n``.
    """
    return f"event: {event}\ndata: {data_json}\n\n".encode()


__all__ = ["router"]
