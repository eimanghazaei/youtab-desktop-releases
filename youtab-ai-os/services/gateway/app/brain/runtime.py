"""``SimorghBrain`` — the reachable cognitive runtime (ADR-0038 §1).

The Brain is split into ``begin`` → ``prepare`` → ``decide`` → ``complete``
rather than one ``run()`` call, because the canonical chat surface streams:
the response does not exist as a value until the last SSE frame. A single
blocking entry point would force the surface either to buffer the whole answer
before persisting anything, or to bypass the Brain for streaming — and the
second is how a "canonical" path quietly stops being canonical.

The split keeps the ownership intact. Simorgh assembles the context, recalls
the memory, records the decision, and writes the outcome; the surface only
moves bytes between the Engine and the client.

What the runtime guarantees:

* Recall runs before inference and its result is in the engine-visible context
  — not returned beside it.
* Every terminal state is one of four named outcomes.
* Degradation is named, carried on the result and written to the trace.
* An interrupted turn leaves an open run row and the steps it reached.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

from app.brain import journal as journal_steps
from app.brain.contracts import (
    ArithmeticTaskProof,
    PersonalFileTaskProof,
    BrainContext,
    BrainDecision,
    BrainIdentity,
    BrainOutcome,
    BrainRequest,
    BrainResult,
    BrainTrace,
    BusinessReadTaskProof,
    DegradationReason,
    FailureKind,
    MemoryNamespace,
    MemoryWriteDisposition,
    RecalledMemory,
)
from app.brain.errors import BrainError
from app.brain.identity import IDENTITY_REVISION, brain_identity
from app.brain.journal import BrainJournal, BusinessReadArchive, ClosureReceipt, ClosureStatus
from app.brain.memory_link import BrainMemory, BrainRecallPage, format_recalled_block
from app.memory.authority import MemoryWriteAuthority
from app.memory.types import EventSource, RecallContinuation
from app.memory.untrusted_content import project_recalled_content

log = logging.getLogger(__name__)

# The classification rule, stated once so nobody has to infer it from the table.
#
# The question a terminal outcome answers is **"did something break?"**, not
# "what HTTP status went out". A status-class rule ("4xx refuses, 5xx fails")
# is the obvious shorthand and it is wrong here, because 503 and 501 are the
# same status class and opposite answers:
#
#   REFUSED — the turn was declined and nothing is broken. No Engine executed.
#             A thread that does not exist (404), one the caller does not own
#             (409), and *no executable Engine currently available* (503) all
#             belong here. An operator scanning for incidents should not have
#             to filter these out; a capacity shortage is not a defect.
#
#   FAILED  — something on our side is broken, or execution began and did not
#             complete. An engine that is registered in policy but has no
#             implementation (501) is a platform defect and belongs here even
#             though it never executed. So does an internal error (500), any
#             classified BrainError, and a client disconnect — the turn did not
#             complete, and `CLIENT_DISCONNECTED` says who left.
#
# The distinction that matters operationally: "no Engine was available to run
# this" (REFUSED / ENGINE_UNREACHABLE) versus "an Engine was supposed to be
# there and was not, or ran and broke" (FAILED). Alerting can page on the
# second and rate-limit on the first.
#
# Only statuses the chat handler can actually raise between opening a turn and
# starting the stream appear here; anything else falls through to the default
# below, which is deliberately conservative rather than clever.
_STATUS_CLASSIFICATION: dict[int, tuple[BrainOutcome, FailureKind]] = {
    404: (BrainOutcome.REFUSED, FailureKind.REQUEST_REJECTED),
    409: (BrainOutcome.REFUSED, FailureKind.REQUEST_REJECTED),
    422: (BrainOutcome.REFUSED, FailureKind.REQUEST_REJECTED),
    501: (BrainOutcome.FAILED, FailureKind.ENGINE_NOT_EXECUTABLE),
    503: (BrainOutcome.REFUSED, FailureKind.ENGINE_UNREACHABLE),
}


def classify_exception(exc: BaseException) -> tuple[BrainOutcome, FailureKind, str]:
    """Map any catchable exception onto a terminal Brain state.

    The rule is documented above :data:`_STATUS_CLASSIFICATION`: ``REFUSED``
    means declined with nothing broken, ``FAILED`` means broken or attempted
    and incomplete. It is not a status-class rule — 503 refuses and 501 fails,
    and both are 5xx.

    Deliberately total: an exception the taxonomy does not recognise becomes
    ``FAILED`` / ``INTERNAL_ERROR`` rather than falling through. A turn that
    ends without a named outcome is indistinguishable from one that is still
    running, and that ambiguity is what makes an orphan expensive. An
    unrecognised 5xx therefore fails, which is the conservative direction: an
    over-reported incident is cheaper than a defect nobody was paged for.
    """

    if isinstance(exc, BrainError):
        return BrainOutcome.FAILED, exc.failure_kind, exc.detail or type(exc).__name__

    if isinstance(exc, asyncio.CancelledError | GeneratorExit):
        return (
            BrainOutcome.FAILED,
            FailureKind.CLIENT_DISCONNECTED,
            type(exc).__name__,
        )

    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        outcome, kind = _STATUS_CLASSIFICATION.get(
            status,
            (BrainOutcome.REFUSED, FailureKind.REQUEST_REJECTED)
            if 400 <= status < 500
            else (BrainOutcome.FAILED, FailureKind.INTERNAL_ERROR),
        )
        # `detail` on an HTTPException is a slug the handler chose
        # (`thread_not_found`), not user content — safe for the journal.
        detail = str(getattr(exc, "detail", "") or f"http_{status}")
        return outcome, kind, f"{status}:{detail}"[:512]

    return BrainOutcome.FAILED, FailureKind.INTERNAL_ERROR, type(exc).__name__


def _with_journal_degradation(result: BrainResult) -> BrainResult:
    """The same conclusion, marked as one the journal could not record.

    A ``COMPLETED`` turn becomes ``DEGRADED``; an already-degraded or failed
    one keeps its outcome and gains the reason. The outcome is never upgraded
    — a failure does not become a success because the journal also broke.
    """

    if DegradationReason.JOURNAL_PERSISTENCE_UNAVAILABLE in result.degradations:
        return result
    degradations = (*result.degradations, DegradationReason.JOURNAL_PERSISTENCE_UNAVAILABLE)
    if result.outcome is BrainOutcome.COMPLETED:
        return result.model_copy(
            update={"outcome": BrainOutcome.DEGRADED, "degradations": degradations}
        )
    if result.outcome is BrainOutcome.DEGRADED:
        return result.model_copy(update={"degradations": degradations})
    # FAILED / REFUSED carry a failure kind and no degradations by contract.
    return result


class BrainTurn:
    """One in-flight cognitive turn.

    Not reusable and not thread-safe: a turn is created, driven once and
    closed. Reusing one would let two turns share a run id, which is the one
    thing the trace's uniqueness constraint cannot repair.
    """

    def __init__(
        self,
        *,
        request: BrainRequest,
        memory: BrainMemory,
        journal: BrainJournal,
        identity: BrainIdentity,
    ) -> None:
        self.request = request
        self.namespace = MemoryNamespace.for_principal(
            request.principal,
            workspace=request.memory_workspace,
            workspace_required=request.memory_workspace_required,
        )
        self.identity = identity
        self._memory = memory
        self._journal = journal
        self._started = time.perf_counter()
        self._degradations: list[DegradationReason] = []
        self._decision: BrainDecision | None = None
        self._context: BrainContext | None = None
        self._recall_continuation: RecallContinuation | None = None
        self._recall_limit = 8
        self._content_offsets: dict[str, int] = {}
        self._content_exhausted: set[str] = set()
        #: The terminal result this turn decided on, if any. Distinct from
        #: durability: a turn can have concluded and still not have persisted.
        self._terminal: BrainResult | None = None
        self._code_proof: ArithmeticTaskProof | PersonalFileTaskProof | None = None
        self._business_read_proof: BusinessReadTaskProof | None = None
        self._retrieval_source = None
        self._business_archive: BusinessReadArchive | None = None
        self._business_read_translation = None
        self._engine_invoked = False
        self._receipt: ClosureReceipt | None = None
        self._durably_closed = False

    @property
    def brain_run_id(self) -> str:
        return self._journal.brain_run_id

    @property
    def context(self) -> BrainContext | None:
        return self._context

    @property
    def decision(self) -> BrainDecision | None:
        return self._decision

    def trace(self) -> BrainTrace:
        return self._journal.trace()

    def adopt_language(self, language: str | None) -> None:
        """Record the language the platform resolved for this turn.

        The turn is opened before the language decision exists, because it has
        to be open before the first step that can raise — and the thread's
        language preference is read from the database, which can. This carries
        the decision onto the request once it is made, so ``BrainContext``
        still reports the language actually in force rather than ``None``.
        """

        if language is None:
            return
        self.request = self.request.model_copy(update={"language": language})

    # -- 1. context assembly -----------------------------------------------

    async def prepare(
        self,
        *,
        directives: Sequence[str] = (),
        history_message_count: int = 0,
        recall_limit: int = 8,
        recall_memory: bool = True,
    ) -> BrainContext:
        """Assemble what Simorgh will think with, including recalled memory.

        Recall happens here — before any Engine is invoked — so the retrieved
        material can reach inference. A surface that wanted recall *after*
        would be asking for a citation, not for cognition.
        """

        self._recall_limit = recall_limit
        page = await self._memory.recall_page(
            namespace=self.namespace,
            query_text=self.request.utterance,
            limit=recall_limit,
        ) if recall_memory else BrainRecallPage((), None, None)
        recalled = page.memories
        degradation = page.degradation
        self._recall_continuation = page.continuation
        if degradation is not None:
            self._degradations.append(degradation)
            self._journal.append(
                journal_steps.STEP_MEMORY_RECALL_FAILED,
                {"reason": degradation.value},
            )
        else:
            self._journal.append(
                journal_steps.STEP_MEMORY_RECALLED if recall_memory else journal_steps.STEP_MEMORY_RECALL_SKIPPED,
                {"count": len(recalled)},
            )

        context = BrainContext(
            identity=self.identity,
            namespace=self.namespace,
            directives=tuple(d for d in directives if d.strip()),
            recalled=recalled,
            history_message_count=history_message_count,
            language=self.request.language,
            degradations=tuple(self._degradations),
        )
        self._context = context
        self._journal.append(
            journal_steps.STEP_CONTEXT_ASSEMBLED,
            {
                "directives": len(context.directives),
                "recalled": context.recall_count,
                "history_messages": history_message_count,
                "language": context.language,
            },
        )
        return context

    @property
    def has_more_recall(self) -> bool:
        """Whether another bounded ranked page remains reachable."""

        return self._recall_continuation is not None

    async def recall_more(self) -> tuple[RecalledMemory, ...]:
        """Fetch and attach the next bounded page under the original scope.

        This is an explicit continuation operation: ordinary turns still pay
        for one page, while legitimate long-horizon work can continue until
        ``has_more_recall`` is false. The Bus cursor is fingerprint-bound to
        the same query and server-derived principal.
        """

        if self._context is None:
            raise RuntimeError("prepare must run before recall continuation")
        if self._recall_continuation is None:
            return ()

        page = await self._memory.recall_page(
            namespace=self.namespace,
            query_text=self.request.utterance,
            limit=self._recall_limit,
            continuation=self._recall_continuation,
        )
        if page.degradation is not None:
            self._degradations.append(page.degradation)
            self._journal.append(
                journal_steps.STEP_MEMORY_RECALL_FAILED,
                {"reason": page.degradation.value, "continuation": True},
            )
            return ()

        self._recall_continuation = page.continuation
        existing_ids = {memory.memory_id for memory in self._context.recalled}
        additional = tuple(
            memory for memory in page.memories if memory.memory_id not in existing_ids
        )
        if additional:
            self._context = self._context.model_copy(
                update={"recalled": (*self._context.recalled, *additional)}
            )
        self._journal.append(
            journal_steps.STEP_MEMORY_RECALLED,
            {
                "count": len(additional),
                "continuation": True,
                "has_more": self.has_more_recall,
            },
        )
        return additional

    def recalled_block(
        self,
        *,
        memory_ids: Sequence[str] | None = None,
        max_items: int | None = None,
        max_chars_per_item: int = 2_000,
    ) -> str:
        """The engine-visible rendering of recalled memory.

        Empty when nothing was recalled, so the surface can skip injecting an
        empty system message rather than telling every Engine that Simorgh
        remembered nothing.
        """

        if self._context is None:
            return ""
        selected = self._context.recalled
        if memory_ids is not None:
            wanted = set(memory_ids)
            selected = tuple(memory for memory in selected if memory.memory_id in wanted)
        operation_limit = self._recall_limit if max_items is None else max_items
        return format_recalled_block(
            selected,
            max_items=operation_limit,
            max_chars_per_item=max_chars_per_item,
            content_offsets=self._content_offsets,
        )

    def continue_recalled_content(
        self,
        memory_id: str,
        *,
        max_chars: int = 2_000,
    ) -> str:
        """Return the next safe content window for one already recalled row."""

        if self._context is None:
            raise RuntimeError("prepare must run before content continuation")
        memory = next(
            (item for item in self._context.recalled if item.memory_id == memory_id),
            None,
        )
        if memory is None:
            raise KeyError("memory is not present in this Brain context")
        if memory_id in self._content_exhausted:
            return ""
        offset = self._content_offsets.get(memory_id, 0)
        projection = project_recalled_content(memory.content, max_chars=max_chars, offset=offset)
        if projection.next_offset is None:
            self._content_offsets.pop(memory_id, None)
            self._content_exhausted.add(memory_id)
        else:
            self._content_offsets[memory_id] = projection.next_offset
        return format_recalled_block(
            (memory,),
            max_items=1,
            max_chars_per_item=max_chars,
            content_offsets={memory_id: offset},
        )

    # -- 2. decision --------------------------------------------------------

    def decide(self, decision: BrainDecision) -> BrainDecision:
        """Record which Engine serves this turn.

        A substitution is a degradation with a name: the user asked one thing
        and something else answered, which they are entitled to know.
        """

        self._code_proof = None
        self._business_read_proof = None
        self._business_read_translation = None
        self._retrieval_source = None
        self._decision = decision
        if decision.substituted:
            self._degradations.append(DegradationReason.ENGINE_SUBSTITUTED)
        self._journal.append(
            journal_steps.STEP_ENGINE_SELECTED,
            {
                "engine_ref": decision.engine_ref,
                "sovereignty_class": decision.sovereignty_class,
                "reason": decision.selection_reason,
                "substituted": decision.substituted,
            },
        )
        return decision

    def note_engine_invoked(self) -> None:
        self._engine_invoked = True
        self._code_proof = None
        self._business_read_proof = None
        self._business_read_translation = None
        self._retrieval_source = None
        self._journal.append(journal_steps.STEP_ENGINE_INVOKED, {})

    def note_model_usage(self, *, engine_id: str, usage) -> None:
        """Journal a final provider measurement on this run, never an estimate."""
        from app.youtab_chat.executors.protocol import UsageSnapshot

        if not isinstance(usage, UsageSnapshot):
            raise ValueError("model_usage_receipt_unavailable")
        counts = (
            usage.prompt_tokens, usage.completion_tokens,
            usage.reasoning_tokens, usage.cached_prompt_tokens,
        )
        if (
            self._terminal is not None or not self._engine_invoked
            or self._decision is None or not engine_id
            or not usage.reported or usage.estimated
            or any(type(value) is not int or value < 0 for value in counts)
            or usage.prompt_tokens + usage.completion_tokens == 0
            or usage.reasoning_tokens > usage.completion_tokens
            or usage.cached_prompt_tokens > usage.prompt_tokens
            or journal_steps.STEP_MODEL_USAGE_REPORTED in self.trace().steps()
        ):
            raise ValueError("model_usage_receipt_unavailable")
        self._journal.append(journal_steps.STEP_MODEL_USAGE_REPORTED, {
            "engine_id": engine_id,
            "engine_ref": self._decision.engine_ref,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "reasoning_tokens": usage.reasoning_tokens,
            "cached_prompt_tokens": usage.cached_prompt_tokens,
            "source": "provider_reported",
        })

    def verify_personal_file(self, *, raw: bytes, extension: str, source_sha256: str,
                             companions=(), translation=None) -> tuple[str, dict]:
        """Bind the full question to the submitted bytes and compare both scans before release."""
        import hashlib
        import json
        from app.files.delimited_data import table_scalar, readback_table_scalar
        from app.files.work_intent import (personal_file_query, linked_hours, reconcile_hours,
                                           net_components, ledger_difference, personal_intent)

        principal = self.request.principal
        if (principal.tenant_id != "local-desktop" or principal.surface != "work"
                or principal.session_id or principal.customer_key_id or self.request.memory_workspace
                or self.request.native_history or self.request.thread_id or self._context is None
                or self._terminal is not None or self._decision is not None or self._engine_invoked
                or self._business_read_proof is not None or self._code_proof is not None
                or not isinstance(raw, bytes) or hashlib.sha256(raw).hexdigest() != source_sha256):
            raise ValueError("work_file_scope_or_digest_mismatch")
        question = self.request.utterance
        files = (raw, *companions)
        hashes = [hashlib.sha256(f).hexdigest() for f in files]
        proposal = None
        if translation is not None:
            if (not isinstance(translation, dict) or set(translation) != {"model","dsl","tokens"}
                    or not isinstance(translation["model"], str) or not translation["model"].lower().startswith("qwen")
                    or type(translation["tokens"]) is not int or translation["tokens"] < 0
                    or not isinstance(translation["dsl"], str) or len(translation["dsl"]) > 256):
                raise ValueError("work_clarify_intent_mismatch")
            proposal = translation["dsl"]
        from app.files.work_analytics import analyze, resolve
        plan = resolve(question)
        if question.startswith("/analysis "):
            from app.files.work_analytics import contracted
            if companions or translation is not None or len(question)>500:
                raise ValueError("work_clarify_scope_or_filter")
            try:
                query, result = contracted(raw, extension, question, readback=False)
                check_query, checked = contracted(raw, extension, question, readback=True)
            except (ValueError, KeyError, TypeError, ArithmeticError, RecursionError):
                raise ValueError("work_clarify_analysis_contract") from None
            if check_query != query:
                raise ValueError("work_readback_unverified")
        elif plan:
            if proposal is not None:
                pairs = json.loads(proposal, object_pairs_hook=list)
                if (not proposal.lstrip().startswith("{") or len(pairs)!=2
                        or dict(pairs) != plan[0].model_dump()):
                    raise ValueError("work_clarify_intent_mismatch")
            if len(set(hashes)) != len(files):
                raise ValueError("work_clarify_sources")
            if companions:
                source_sha256 = hashlib.sha256("".join(hashes).encode("ascii")).hexdigest()
            query, result = analyze(files, extension, plan, readback=False)
            check_query, checked = analyze(files, extension, plan, readback=True)
            if check_query != query:
                raise ValueError("work_readback_unverified")
        elif companions:
            if extension != "xlsx" or len(files) != 3 or len(set(hashes)) != 3:
                raise ValueError("work_clarify_reconciliation")
            query = linked_hours(files, question, proposal)
            source_sha256 = hashlib.sha256("".join(hashes).encode("ascii")).hexdigest()
            result = reconcile_hours(files, query, readback=False)
            checked = reconcile_hours(files, query, readback=True)
        else:
            try:
                intent, _ = personal_intent(question, proposal)
            except ValueError:
                if proposal is not None:
                    raise
                intent = None
            if intent and intent.operation == "net":
                query = net_components(raw, extension, question, proposal)
                result = ledger_difference(raw, query, readback=False)
                checked = ledger_difference(raw, query, readback=True)
            else:
                query = personal_file_query(raw, extension, question, proposal)
                result = table_scalar(raw, **query)
                checked = readback_table_scalar(raw, **query)
        if (result != checked or result["missing_fields"]
                or len(result["rows"]) != 1 or result["rows"][0]["value"] is None):
            raise ValueError("work_readback_unverified")
        def encode(value):
            return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        def digest(value):
            return hashlib.sha256(value.encode()).hexdigest()
        if companions:
            query["sources"] = hashes
        if translation:
            query["translator"] = translation
        answer = encode(result)
        proof = PersonalFileTaskProof(
            capability=query["operation"], brain_run_id=self.brain_run_id, user_id=principal.user_id,
            tenant_id=principal.tenant_id, source_sha256=source_sha256, query_sha256=digest(encode(query)),
            request_sha256=digest(self.request.utterance), response_sha256=digest(answer),
        )
        self._journal.append(journal_steps.STEP_CODE_VERIFIED, {
            "capability": proof.capability, "verifier": proof.verifier,
            "source_sha256": proof.source_sha256, "query_sha256": proof.query_sha256,
            "response_sha256": proof.response_sha256, "generation_attempts": int(bool(translation)), "embedding_attempts": 0,
            **({"source_hashes": hashes} if companions else {}),
            **({"translation": translation} if translation else {}),
        })
        self._code_proof = proof
        return answer, query

    def note_code_verified(self, *, capability: str, response: str) -> None:
        """An independently checked code result, never an Engine invocation."""
        import hashlib

        from app.youtab_chat.code_first import calculate, calculation_provenance, isolated_user_history

        if self.request.native_history and not isolated_user_history(
            self.request.native_history, self.request.utterance
        ):
            raise ValueError("task_proof_native_context_mismatch")
        if (
            self._terminal is not None
            or self._decision is not None
            or self._engine_invoked
            or self._code_proof is not None
            or capability != calculation_provenance(self.request.utterance)[0]
            or calculate(self.request.utterance) != response
        ):
            raise ValueError("unproven_full_request_calculation")
        self._code_proof = ArithmeticTaskProof(
            capability=capability,
            verifier=calculation_provenance(self.request.utterance)[1],
            brain_run_id=self.brain_run_id,
            tenant_id=self.request.principal.tenant_id,
            user_id=self.request.principal.user_id,
            session_id=self.request.principal.session_id,
            workspace_id=self.request.memory_workspace.workspace_id
            if self.request.memory_workspace
            else None,
            request_sha256=hashlib.sha256(self.request.utterance.encode()).hexdigest(),
            response_sha256=hashlib.sha256(response.encode()).hexdigest(),
        )

        self._journal.append(journal_steps.STEP_CODE_VERIFIED, {
            "capability": capability,
            "verifier": self._code_proof.verifier,
            "response_sha256": hashlib.sha256(response.encode()).hexdigest(),
            "generation_attempts": 0,
            "embedding_attempts": 0,
        })

    def note_translated_code_verified(self, *, proposal: str, response: str) -> None:
        """Existing arithmetic authority, explicitly retaining model provenance.

        This never relaxes note_code_verified's zero-model invariant. A model
        cannot attest the source meaning or grant workspace authority.
        """
        import hashlib

        from app.youtab_chat.code_first import isolated_user_history, translated_calculation

        if (self._terminal is not None or self._code_proof is not None
                or self._decision is None or not self._engine_invoked
                or self.request.has_attachments
                or not isolated_user_history(self.request.native_history, self.request.utterance)):
            raise ValueError("unproven_translated_request")
        verified = translated_calculation(self.request.utterance, proposal)
        if verified is None or verified[1] != response:
            raise ValueError("unproven_translated_request")
        self._code_proof = ArithmeticTaskProof(
            brain_run_id=self.brain_run_id, tenant_id=self.request.principal.tenant_id,
            user_id=self.request.principal.user_id, session_id=self.request.principal.session_id,
            workspace_id=self.request.memory_workspace.workspace_id if self.request.memory_workspace else None,
            request_sha256=hashlib.sha256(self.request.utterance.encode()).hexdigest(),
            response_sha256=hashlib.sha256(response.encode()).hexdigest(),
            mode="model_translated", translated_program=verified[0],
        )
        self._journal.append(journal_steps.STEP_CODE_VERIFIED, {
            "capability": "arithmetic.exact", "verifier": "fraction_recomputation",
            "mode": "model_translated", "generation_attempts": 1,
            "proposal_sha256": hashlib.sha256(proposal.encode()).hexdigest(),
            "program_sha256": hashlib.sha256(verified[0].encode()).hexdigest(),
            "response_sha256": self._code_proof.response_sha256,
        })

    def note_retrieval_observed(self, *, scope, request, outcome) -> None:
        """Record real source discovery, without minting execution/truth success."""
        import hashlib,json,re
        from app.cognitive.agents.executor import _scope_key
        from app.agents.tools.models import ToolOutcomeStatus
        if (self._terminal is not None or self._engine_invoked or scope.workspace is None
                or scope.tenant_id!=self.request.principal.tenant_id
                or scope.user_id!=self.request.principal.user_id
                or request.operation_id!="documents.search"
                or outcome.status is not ToolOutcomeStatus.OK or not outcome.executed
                or outcome.provenance.tool_name!="rag.search"
                or outcome.provenance.scope_key!=_scope_key(scope)
                or request.workspace_id!=scope.workspace.workspace_id):
            raise ValueError("unproven_source_retrieval")
        matches=[h for h in (outcome.result or {}).get("hits",[]) if
            h.get("provenance",{}).get("source_file_id")==request.entity_id
            and h["provenance"].get("source_version")==request.source_version
            and h["provenance"].get("source_workspace_id")==request.workspace_id
            and h["provenance"].get("source_access_revalidated") is True
            and isinstance(h["provenance"].get("source_sha256"),str)
            and re.fullmatch(r"[a-f0-9]{64}",h["provenance"]["source_sha256"])
            and h["provenance"].get("source_sha256")==h["provenance"].get("source_readback_sha256")]
        if not matches:raise ValueError("retrieval_did_not_resolve_original_source")
        digest=hashlib.sha256(json.dumps(outcome.result,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        self._retrieval_source=(scope.tenant_id,scope.user_id,request.workspace_id,
            request.entity_id,request.source_version,digest)
        self._journal.append(journal_steps.STEP_RETRIEVAL_OBSERVED,{
            "tool_name":"rag.search","source_id":request.source_id,
            "source_version":request.source_version,"hit_count":len(matches),
            "retrieval_receipt_sha256":digest,"verified_business_answer":False})

    def note_business_read_translation(self, *, request, proposal: str) -> None:
        """Bind an independently accepted DSL to this turn for one scoped read."""
        from app.youtab_chat.schemas import PdfPaymentTranslation

        translation = PdfPaymentTranslation.model_validate_json(proposal)
        if (
            self._terminal is not None or self._context is None or self._decision is None
            or self._decision.sovereignty_class != "local"
            or self._decision.substituted
            or self.trace().steps().count(journal_steps.STEP_ENGINE_INVOKED) != 1
            or self._business_read_translation is not None
            or self.request.has_attachments or self.request.native_history
            or not translation.matches_original(self.request.utterance, request)
        ):
            raise ValueError("unproven_pdf_payment_translation")
        self._journal.append("business_read_translation_verified", translation.model_dump())
        self._business_read_translation = request

    def note_business_read_verified(
        self, *, scope, request, source, primary: dict, readback_source,
        readback: dict, response: str,
    ) -> None:
        """Mint proof only after rechecking the independent result and full turn."""
        import hashlib
        import json

        from app.youtab_chat.business_read_postcondition import compare_business_read_postcondition

        retrieval_hash=None
        if request.operation_id=="documents.search":
            expected=(scope.tenant_id,scope.user_id,request.workspace_id,request.entity_id,request.source_version)
            if self._retrieval_source is None or self._retrieval_source[:5]!=expected:
                raise ValueError("source_retrieval_proof_required")
            retrieval_hash=self._retrieval_source[5]
        matched, _ = compare_business_read_postcondition(
            scope, request, source, primary, readback_source, readback,
        )
        observation = primary["observation"] if matched else None
        canonical = json.dumps(observation, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if (
            self._terminal is not None or self._context is None
            or ((self._decision is not None or self._engine_invoked)
                and self._business_read_translation != request)
            or self._code_proof is not None or self._business_read_proof is not None
            or self.request.native_history or not matched
            or not request.matches_original(self.request.utterance)
            or not request.matches_observation(self.request.utterance, observation)
            or response != canonical
            or scope.tenant_id != self.request.principal.tenant_id
            or scope.user_id != self.request.principal.user_id
            or bool(self.request.principal.session_id) == bool(self.request.principal.customer_key_id)
            or bool(scope.session_id) == bool(scope.customer_key_id)
            or self.request.principal.customer_key_id != scope.customer_key_id
            or (self.request.principal.customer_key_id and not self.request.thread_id)
            or scope.workspace is None
        ):
            raise ValueError("unproven_full_request_business_read")
        def digest(value: str) -> str:
            return hashlib.sha256(value.encode()).hexdigest()
        price_provenance = {}
        if request.operation_id == "web.iphone17-price":
            from datetime import UTC, datetime

            from app.security.registered_read_worker import (
                APPLE_NL_IPHONE17_ORIGIN, APPLE_NL_IPHONE17_PATH,
                APPLE_NL_PRICE_ORACLE_ORIGIN, APPLE_NL_PRICE_ORACLE_PATH,
            )

            for label, packet, expected in (
                ("source", primary, APPLE_NL_IPHONE17_ORIGIN + APPLE_NL_IPHONE17_PATH),
                ("readback", readback, APPLE_NL_PRICE_ORACLE_ORIGIN + APPLE_NL_PRICE_ORACLE_PATH),
            ):
                provenance = packet.get("provenance")
                if not isinstance(provenance, dict) or provenance.get("source_url") != expected:
                    raise ValueError("unproven_public_price_provenance")
                timestamp = datetime.fromisoformat(provenance["fetched_at_utc"])
                if not 0 <= (datetime.now(UTC) - timestamp).total_seconds() <= 120:
                    raise ValueError("unproven_public_price_observation_time")
                price_provenance[label] = provenance
        self._business_read_proof = BusinessReadTaskProof(
            brain_run_id=self.brain_run_id,
            tenant_id=scope.tenant_id, user_id=scope.user_id,
            thread_id=self.request.thread_id or self.request.principal.session_id,
            account_session_id=scope.session_id,
            customer_key_id=scope.customer_key_id,
            workspace_id=scope.workspace.workspace_id,
            source_id=request.source_id, source_version=request.source_version,
            readback_source_id=readback_source.source_id,
            readback_source_version=readback_source.version,
            operation_id=request.operation_id, entity_id=request.entity_id,
            retrieval_receipt_sha256=retrieval_hash,
            request_sha256=digest(self.request.utterance),
            response_sha256=digest(response),
            primary_receipt_sha256=primary["source_receipt_sha256"],
            readback_receipt_sha256=digest(json.dumps(readback, sort_keys=True, default=str)),
        )
        self._journal.append(journal_steps.STEP_BUSINESS_READ_VERIFIED, {
            "source_id": request.source_id,
            "source_version": request.source_version,
            "primary_receipt_sha256": primary["source_receipt_sha256"],
            "readback_receipt_sha256": self._business_read_proof.readback_receipt_sha256,
            "response_sha256": digest(response),
            **({"public_price_provenance": price_provenance} if price_provenance else {}),
        })

    # -- 3. completion ------------------------------------------------------

    async def complete(
        self,
        response: str,
        *,
        persist_memory: bool = True,
        memory_authority: MemoryWriteAuthority | None = None,
        memory_source: EventSource | None = None,
        business_archive: BusinessReadArchive | None = None,
    ) -> BrainResult:
        """Close a turn that produced an answer.

        Memory is written here, after inference, with Brain provenance. A
        write that fails degrades the turn; it never discards the answer, and
        it never lets the turn claim ``COMPLETED``.

        ``persist_memory`` exists for a surface whose *own* policy decides
        whether the owner's memory is updated — the Agent surface gates the
        write on the agent's ``write_memory`` capability (ADR-0044: routing the
        write through the Brain must not silently start writing for an agent
        that was never permitted to). ``False`` records the turn's outcome and
        trace but attempts no memory write, so the disposition is
        ``NOT_ATTEMPTED`` rather than a policy skip or an outage. The default is
        ``True``, so Chat and every existing caller are unchanged.
        """

        if self._code_proof is not None:
            import hashlib

            from app.youtab_chat.code_first import isolated_user_history

            if self.request.native_history and not isolated_user_history(
                self.request.native_history, self.request.utterance
            ):
                raise ValueError("task_proof_native_context_mismatch")
            proof = self._code_proof
            if isinstance(proof, PersonalFileTaskProof) and (persist_memory or self._business_read_proof
                    or self.request.principal.surface != "work" or self.request.principal.customer_key_id):
                raise ValueError("work_file_scope_or_digest_mismatch")
            if proof.mode == "code_only":
                from app.youtab_chat.code_first import calculate, calculation_provenance
                if ((proof.capability, proof.verifier) != calculation_provenance(self.request.utterance)
                        or calculate(self.request.utterance) != response):
                    raise ValueError("task_proof_binding_mismatch")
            if proof.mode == "model_translated":
                from app.youtab_chat.code_first import verify_translated_program
                if (proof.capability != "arithmetic.exact" or proof.verifier != "fraction_recomputation"
                        or self._decision is None or not self._engine_invoked
                        or not proof.translated_program
                        or verify_translated_program(self.request.utterance, proof.translated_program) != response):
                    raise ValueError("task_proof_binding_mismatch")
            elif self._decision is not None or self._engine_invoked or proof.translated_program is not None:
                raise ValueError("task_proof_binding_mismatch")
            if (
                proof.brain_run_id != self.brain_run_id
                or proof.tenant_id != self.request.principal.tenant_id
                or proof.user_id != self.request.principal.user_id
                or proof.session_id != self.request.principal.session_id
                or proof.workspace_id
                != (
                    self.request.memory_workspace.workspace_id
                    if self.request.memory_workspace
                    else None
                )
                or proof.request_sha256 != hashlib.sha256(self.request.utterance.encode()).hexdigest()
                or proof.response_sha256 != hashlib.sha256(response.encode()).hexdigest()
            ):
                raise ValueError("task_proof_binding_mismatch")

        if self._business_read_proof is not None:
            import hashlib

            proof = self._business_read_proof
            if (
                proof.brain_run_id != self.brain_run_id
                or proof.tenant_id != self.request.principal.tenant_id
                or proof.user_id != self.request.principal.user_id
                or proof.thread_id != (self.request.thread_id or self.request.principal.session_id)
                or proof.customer_key_id != self.request.principal.customer_key_id
                or proof.request_sha256 != hashlib.sha256(self.request.utterance.encode()).hexdigest()
                or proof.response_sha256 != hashlib.sha256(response.encode()).hexdigest()
                or ((self._decision is not None or self._engine_invoked)
                    and (business_archive is None or self._business_read_translation != business_archive.request))
            ):
                raise ValueError("task_proof_binding_mismatch")

        if business_archive is not None:
            if self._business_read_proof is None or persist_memory:
                raise ValueError("business_archive_proof_required")
            self._business_archive = business_archive

        if persist_memory:
            disposition, degradation = await self._memory.remember_turn(
                namespace=self.namespace,
                brain_run_id=self.brain_run_id,
                utterance=self.request.utterance,
                response=response,
                engine_ref=self._decision.engine_ref if self._decision else None,
                outcome="completed",
                recalled_ids=self._recalled_ids(),
                authority=memory_authority,
                **({"source": memory_source} if memory_source is not None else {}),
            )
        else:
            disposition, degradation = MemoryWriteDisposition.NOT_ATTEMPTED, None
        if degradation is not None:
            self._degradations.append(degradation)
            self._journal.append(
                journal_steps.STEP_MEMORY_WRITE_FAILED,
                {"reason": degradation.value, "disposition": disposition.value},
            )
        elif disposition.is_fully_persisted:
            # The step name is a durable claim, so emit it only for the one
            # disposition that proves every intended write persisted. Policy
            # skips and NOT_ATTEMPTED remain visible on the terminal run row
            # through memory_disposition without masquerading as writes.
            self._journal.append(
                journal_steps.STEP_MEMORY_WRITTEN,
                {"disposition": disposition.value},
            )

        if self._journal.persistence_degraded:
            # Journal writes *before* this point already failed. The terminal
            # commit has not been attempted yet, so this is a conclusion the
            # turn can still carry into that attempt.
            self._degradations.append(DegradationReason.JOURNAL_PERSISTENCE_UNAVAILABLE)

        degradations = self._unique_degradations()
        outcome = BrainOutcome.DEGRADED if degradations else BrainOutcome.COMPLETED
        return self._finalise(
            BrainResult(
                brain_run_id=self.brain_run_id,
                outcome=outcome,
                content=response,
                identity=self.identity,
                decision=self._decision,
                degradations=degradations,
                recall_count=self._context.recall_count if self._context else 0,
                memory_written=disposition.is_fully_persisted,
                memory_disposition=disposition,
                elapsed_ms=self._elapsed_ms(),
            )
        )

    async def fail(
        self,
        error: BrainError | Exception,
        *,
        persist_memory: bool = True,
        memory_authority: MemoryWriteAuthority | None = None,
        memory_source: EventSource | None = None,
    ) -> BrainResult:
        """Close a turn that did not produce an answer.

        The user's utterance is still written when possible: their question is
        theirs regardless of whether an Engine answered it, and losing it
        because inference failed couples user data to Engine availability —
        the exact coupling the chat handler is built to avoid.
        """

        if isinstance(error, BrainError):
            failure_kind = error.failure_kind
            detail = error.detail or None
        else:
            failure_kind = FailureKind.INTERNAL_ERROR
            detail = error.__class__.__name__

        self._journal.append(
            journal_steps.STEP_ENGINE_FAILED,
            {"failure_kind": failure_kind.value, "detail": detail},
        )

        if persist_memory:
            disposition, write_degradation = await self._memory.remember_turn(
                namespace=self.namespace,
                brain_run_id=self.brain_run_id,
                utterance=self.request.utterance,
                response="",
                engine_ref=self._decision.engine_ref if self._decision else None,
                outcome="failed",
                recalled_ids=self._recalled_ids(),
                authority=memory_authority,
                **({"source": memory_source} if memory_source is not None else {}),
            )
        else:
            disposition, write_degradation = MemoryWriteDisposition.NOT_ATTEMPTED, None
        if write_degradation is not None:
            # The outcome stays FAILED — the engine failure is what the turn is
            # about — but a memory outage during a failed turn is a *second*
            # thing that went wrong, and dropping it on the floor left an
            # operator no trace of it at all. The disposition already lands on
            # the immutable row; this puts the reason in the trace beside it.
            self._journal.append(
                journal_steps.STEP_MEMORY_WRITE_FAILED,
                {
                    "reason": write_degradation.value,
                    "disposition": disposition.value,
                },
            )
        elif disposition.is_fully_persisted:
            self._journal.append(
                journal_steps.STEP_MEMORY_WRITTEN,
                {"disposition": disposition.value},
            )

        return self._finalise(
            BrainResult(
                brain_run_id=self.brain_run_id,
                outcome=BrainOutcome.FAILED,
                content="",
                identity=self.identity,
                decision=self._decision,
                failure_kind=failure_kind,
                failure_detail=detail,
                recall_count=self._context.recall_count if self._context else 0,
                memory_written=disposition.is_fully_persisted,
                memory_disposition=disposition,
                elapsed_ms=self._elapsed_ms(),
            )
        )

    async def refuse(self, failure_kind: FailureKind, detail: str) -> BrainResult:
        """Close a turn the Brain declined to serve.

        Distinct from ``fail``: nothing broke. A refusal is a decision, and
        conflating it with a fault would misreport both.
        """

        return self._finalise(
            BrainResult(
                brain_run_id=self.brain_run_id,
                outcome=BrainOutcome.REFUSED,
                content="",
                identity=self.identity,
                decision=self._decision,
                failure_kind=failure_kind,
                failure_detail=detail[:512],
                recall_count=self._context.recall_count if self._context else 0,
                elapsed_ms=self._elapsed_ms(),
            )
        )

    # -- guaranteed closure -------------------------------------------------
    #
    # Everything below exists so that no catchable exception can leave a run
    # row open. Process death, SIGKILL and container termination are genuinely
    # outside this layer and belong to CP-04's reaper; an HTTPException on the
    # way to the stream is not, and deferring it there would be an excuse.

    @property
    def is_closed(self) -> bool:
        """True once this turn has *decided* its terminal result.

        Guards re-entry. It is deliberately not the same question as "is the
        outcome on disk" — see :attr:`is_durably_closed`. Conflating the two
        is what allowed a half-closed run to look finished.
        """

        return self._terminal is not None

    @property
    def is_durably_closed(self) -> bool:
        """True only once the terminal outcome is committed."""

        return self._durably_closed

    @property
    def closure_receipt(self) -> ClosureReceipt | None:
        """The typed result of the last durable-closure attempt."""

        return self._receipt

    @asynccontextmanager
    async def guarded_setup(self) -> AsyncIterator[BrainTurn]:
        """Close the turn if the enclosed setup raises; otherwise leave it open.

        The asymmetry is the point. A streaming surface returns its response
        object while the turn is still in flight, so a context manager that
        closed on *clean* exit would terminate every successful turn before its
        first token. Closing only on the exception path covers exactly the
        window the audit found unguarded: everything between opening the turn
        and handing the stream to the framework.

        The original exception is always re-raised unchanged; the HTTP contract
        the chat handler already had is not altered by the Brain observing it.
        """

        try:
            yield self
        except BaseException as exc:
            await self.close_from_exception(exc)
            raise

    async def close_from_exception(self, exc: BaseException) -> BrainResult | None:
        """Close an open turn from an exception. Idempotent, and never raises.

        Returns ``None`` when the turn was already closed, so a second
        enclosing layer that also tries to finalise becomes a no-op rather
        than a competing terminal outcome.

        This must not mask the original exception: callers re-raise. It also
        swallows its own errors — a database that is down while we record a
        failure must not replace the caller's real exception with a
        persistence one, which would hide the actual cause from the user and
        from the log.
        """

        if self.is_closed:
            return None
        try:
            outcome, failure_kind, detail = classify_exception(exc)
            if outcome is BrainOutcome.REFUSED:
                return await self.refuse(failure_kind, detail)
            return await self._fail_without_memory(failure_kind, detail)
        except Exception:  # never displace the original error
            log.exception("brain turn %s could not record its failure", self.brain_run_id)
            return None

    def close_if_open_sync(
        self,
        *,
        failure_kind: FailureKind = FailureKind.CLIENT_DISCONNECTED,
        detail: str = "closed_without_terminal_outcome",
    ) -> None:
        """Last-resort synchronous close. Idempotent, and never raises.

        Used where awaiting is unsafe or unavailable: an async generator being
        torn down receives ``GeneratorExit``, and awaiting a memory write at
        that point can itself raise. The journal writes are synchronous
        underneath, so the run row can still be closed honestly here — the
        memory write is the part that is skipped, and skipping it is why this
        path never claims ``COMPLETED``.
        """

        if self.is_closed:
            return
        try:
            self._finalise(
                BrainResult(
                    brain_run_id=self.brain_run_id,
                    outcome=BrainOutcome.FAILED,
                    identity=self.identity,
                    decision=self._decision,
                    failure_kind=failure_kind,
                    failure_detail=detail[:512],
                    recall_count=self._context.recall_count if self._context else 0,
                    elapsed_ms=self._elapsed_ms(),
                )
            )
        except Exception:
            log.exception("brain turn %s could not be closed", self.brain_run_id)

    async def _fail_without_memory(self, failure_kind: FailureKind, detail: str) -> BrainResult:
        """Close as FAILED without attempting a memory write.

        ``fail`` writes the user's utterance so a failed turn still preserves
        their question. That is right when inference failed; it is wrong when
        the request never became a servable turn — writing memory for a thread
        the caller does not own would create a record the ownership check just
        refused.
        """

        self._journal.append(
            journal_steps.STEP_ENGINE_FAILED,
            {"failure_kind": failure_kind.value, "detail": detail},
        )
        return self._finalise(
            BrainResult(
                brain_run_id=self.brain_run_id,
                outcome=BrainOutcome.FAILED,
                identity=self.identity,
                decision=self._decision,
                failure_kind=failure_kind,
                failure_detail=detail[:512],
                recall_count=self._context.recall_count if self._context else 0,
                elapsed_ms=self._elapsed_ms(),
            )
        )

    # -- internals ----------------------------------------------------------

    def _finalise(self, result: BrainResult) -> BrainResult:
        """Decide the terminal result, then try to make it durable.

        Order matters and used to be wrong. The previous version set
        ``_closed`` before persisting and swallowed any failure, so a run
        could end up with a ``run_closed`` event on record, ``outcome`` still
        NULL, and a turn that believed it was finished and would refuse to
        retry. Now the in-memory turn is only marked *durably* closed after
        the transaction commits; a failed persist leaves the run open,
        recoverable, and retryable via :meth:`retry_durable_closure`.

        A second, different terminal decision is still refused outright: that
        is a programming error, and allowing it is how a failure becomes a
        success in the record.
        """

        if self._terminal is not None:
            # A second terminal *decision* on the same turn is a programming
            # error, whatever it concludes: `complete` and `fail` also write
            # memory, so allowing a second call would duplicate that too.
            # Retrying *persistence* of an already-decided result is a
            # different thing and has its own entry point,
            # `retry_durable_closure`.
            raise RuntimeError(f"brain turn {self.brain_run_id} is already closed")
        if result.outcome is BrainOutcome.COMPLETED and (
            self._decision is None
            or (self._code_proof is not None and self._code_proof.mode == "model_translated")
            or (self._business_read_translation is not None and self._business_read_proof is not None)
        ):
            result._task_proof = self._code_proof or self._business_read_proof
        self._terminal = result
        self._receipt = self._journal.close_run(
            result, business_archive=self._business_archive,
        )

        if self._receipt.is_durable:
            self._durably_closed = True
            return result

        log.error(
            "brain turn %s could not be closed durably (%s/%s); the run stays "
            "open and recoverable",
            self.brain_run_id,
            self._receipt.status.value,
            self._receipt.detail,
        )

        # The terminal commit itself failed. The conclusion the caller is
        # holding says nothing about that, and returning a clean COMPLETED
        # after the journal refused to record it is precisely the silent state
        # this whole section exists to prevent.
        #
        # Revising is only safe after a *definite* rollback: nothing is on
        # record, so a retry of the revised conclusion cannot conflict with an
        # earlier one. After an indeterminate commit the conclusion stays
        # exactly as attempted — revising it there would risk overwriting a
        # conclusion that did land, which is the "commit ambiguously, then
        # retry as something else" trap.
        if self._receipt.may_revise_conclusion:
            self._terminal = _with_journal_degradation(result)
        return self._terminal

    def retry_durable_closure(self) -> ClosureReceipt:
        """Re-attempt persistence of an already-decided terminal result.

        Exists because a transient storage failure must not permanently strand
        a turn whose conclusion is already known. Idempotent: if the identical
        outcome is already committed this returns ``ALREADY_CLOSED`` without
        writing a second terminal event.
        """

        if self._terminal is None:
            raise RuntimeError(f"brain turn {self.brain_run_id} has no terminal result")
        if self._durably_closed:
            return ClosureReceipt(status=ClosureStatus.ALREADY_CLOSED)

        # `close_run` reconciles against storage under the row lock before it
        # writes anything: an identical committed conclusion returns
        # ALREADY_CLOSED, a different one raises. That is what makes a retry
        # after an indeterminate commit safe — the database, not this object,
        # decides whether the earlier attempt landed.
        self._receipt = self._journal.close_run(
            self._terminal, business_archive=self._business_archive,
        )
        if self._receipt.is_durable:
            self._durably_closed = True
        return self._receipt

    def _recalled_ids(self) -> tuple[str, ...]:
        if self._context is None:
            return ()
        return tuple(m.memory_id for m in self._context.recalled)

    def _unique_degradations(self) -> tuple[DegradationReason, ...]:
        seen: dict[DegradationReason, None] = {}
        for reason in self._degradations:
            seen.setdefault(reason, None)
        return tuple(seen)

    def _elapsed_ms(self) -> float:
        return (time.perf_counter() - self._started) * 1000.0


class SimorghBrain:
    """The cognitive locus. One instance serves many turns.

    Dependencies are injected rather than resolved from module state so a test
    can drive a complete turn — including memory and journalling — without a
    database or an embedding model, and so the engine-replacement tests can
    hold everything else constant while swapping only the Engine.
    """

    name = "Simorgh"

    def __init__(
        self,
        *,
        memory: BrainMemory | None = None,
        journal_factory=BrainJournal,
    ) -> None:
        self._memory = memory or BrainMemory()
        self._journal_factory = journal_factory

    def identity(self) -> BrainIdentity:
        return brain_identity()

    def issue_runtime_grant(self, scope, path, payload, correlation, nonce):
        """Issue a short-lived read grant from the active tenant agent definition."""
        import base64
        import json
        import os
        import re
        import uuid
        from datetime import UTC, datetime, timedelta
        from app.agents.runtime_connector import AgentRuntimeError
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from app.agents.registry import get_agent_for

        key_id = os.getenv("YOUTAB_BRAIN_KEY_ID", "")
        try:
            if not re.fullmatch(r"[a-zA-Z0-9._:-]{3,128}", key_id):
                raise ValueError
            with open(os.environ["YOUTAB_BRAIN_PRIVATE_KEY_FILE"], "rb") as key_file:
                key = Ed25519PrivateKey.from_private_bytes(base64.b64decode(key_file.read(129).strip(), validate=True))
        except (OSError, KeyError, ValueError):
            raise AgentRuntimeError("grant_key_unavailable", "Brain signing key unavailable.", 503) from None

        cancel = re.fullmatch(r"/runs/([a-zA-Z0-9_.:-]+)/cancel", path)
        toolsets = []
        if cancel:
            agent = engine = "control"
            objective = "cancel:" + cancel[1]
            seconds, tokens, cost = 30, 1, 0
        elif path == "/runs":
            agent, engine, objective = payload["agent"], payload.get("engine"), payload["task"]
            spec = get_agent_for(agent, tenant_id=scope.tenant_id)
            if not spec or not engine or objective != objective.strip() or not objective:
                raise AgentRuntimeError("managed_binding_missing", "Active agent and engine required.", 403)
            if "title" in payload or payload.get("skills") or payload.get("goal_mode") or payload.get("deterministic"):
                raise AgentRuntimeError("managed_scope_denied", "Unsupported managed read options.", 403)
            payload.pop("skills", None)
            tokens = spec["token_budget"]
            cost = spec["cost_budget_cents"] * 10000
            seconds = min(spec["latency_budget_ms"] // 1000, payload.get("max_runtime_seconds", 300), 300)
            if seconds < 1 or tokens < 1 or cost < 0:
                raise AgentRuntimeError("invalid_budget", "No managed execution budget.", 403)
            from app.youtab_chat.schemas import (
                PUBLIC_PRICE_READ_TOOL, PUBLIC_PRICE_SEARCH_TOOL, is_public_price_objective,
            )

            required = {PUBLIC_PRICE_READ_TOOL}
            if is_public_price_objective(objective):
                if engine != "eco.v01":
                    raise AgentRuntimeError("public_web_local_engine_required", "Local ECO engine required.", 403)
                required.add(PUBLIC_PRICE_SEARCH_TOOL)
                toolsets.append("web")
            if not required.issubset(set(spec["tool_acl"] or ())):
                raise AgentRuntimeError("managed_read_not_granted", "Agent has no authorized Simorgh read.", 403)
            names = sorted(required)
            toolsets.append("mcp-simorgh")
            payload.update(allowed_tool_names=names, max_runtime_seconds=seconds)
        else:
            raise AgentRuntimeError("new_grant_required", "A fresh authorized task is required.", 409)

        now = datetime.now(UTC).replace(microsecond=0)
        expiry = (now + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")
        run = uuid.uuid4().hex
        grant = dict(
            schema_version="youtab.agent-command.v2", issuer="youtab-one-brain",
            audience="youtab-agent-runtime", protocol_version="youtab.runtime-sig.v2",
            command_id=uuid.uuid4().hex, task_id=run, root_run_id=run, parent_task_id=None, attempt=1,
            tenant_id=scope.tenant_id, workspace_id=scope.workspace_id, user_id=scope.user_id,
            membership_generation=scope.membership_generation, authorization_epoch=scope.authorization_version,
            agent_id=agent, engine_id=engine, trace_id=correlation, nonce=nonce, objective=objective,
            allowed_toolsets=sorted(toolsets), allowed_memory_scopes=[], allowed_artifact_scopes=[],
            effect_proposal_scopes=[], issued_at=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            expires_at=expiry, key_id=key_id,
            reasoning=dict(max_iterations=min(50, tokens), max_spawn_depth=0, max_concurrent_agents=1,
                           max_total_tokens=tokens, max_cost_micros=cost, max_retries=0, deadline_at=expiry),
        )
        def encode():
            return json.dumps(grant, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        grant["signature"] = base64.b64encode(key.sign(encode())).decode()
        return key_id, base64.b64encode(encode()).decode()


    def begin(self, request: BrainRequest) -> BrainTurn:
        """Open a turn and journal it before any inference happens."""

        brain_run_id = str(uuid.uuid4())
        turn_journal = self._journal_factory(brain_run_id)
        turn_journal.open_run(request, identity_revision=IDENTITY_REVISION)
        return BrainTurn(
            request=request,
            memory=self._memory,
            journal=turn_journal,
            identity=self.identity(),
        )


_brain: SimorghBrain | None = None


def get_brain() -> SimorghBrain:
    """Process-wide Brain. There is one cognitive locus, by definition."""

    global _brain
    if _brain is None:
        _brain = SimorghBrain()
    return _brain


def reset_brain() -> None:
    """Test hook — drops the singleton so a test can inject dependencies."""

    global _brain
    _brain = None


__all__ = [
    "BrainTurn",
    "RecalledMemory",
    "SimorghBrain",
    "classify_exception",
    "get_brain",
    "reset_brain",
]
