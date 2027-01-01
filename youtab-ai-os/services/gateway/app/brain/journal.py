"""Write-through journal for one cognitive turn (ADR-0038 §7).

The contrast with ``app/agents/replay.py`` is deliberate. That log accumulates
every step in a Python list and writes once, in a ``finally`` block; a process
killed mid-run therefore loses the entire trace and leaves its run row at
``running`` with nobody to close it. The Brain writes each step as it happens,
so an interrupted turn leaves the steps it actually reached and an open run row
that CP-04's reaper can find by index.

Journalling must never be the reason a turn fails. A trace write that cannot
commit is logged and counted as a degradation; it does not take the user's
answer down with it. The one thing it must not do is stay silent — an
unrecorded step that nobody notices is the failure this module exists to
prevent.
"""

# These exception names describe durable closure states and are part of the
# journal vocabulary; an Error suffix would obscure their persisted meaning.
# ruff: noqa: N818

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from app.brain.contracts import (
    BrainRequest,
    BrainResult,
    BrainTrace,
    BrainTraceEvent,
)
from app.brain.ledger_hashchain import HASH_VERSION, event_hash, genesis_root
from app.db.brain_models import BrainRun, BrainTraceEventRow
from app.db.database import SessionLocal
from sqlalchemy import func, select

log = logging.getLogger(__name__)

# Step names are a closed vocabulary so a trace stays greppable and the
# CP-05 loop can key recovery on a step rather than on a free-text label.
STEP_RUN_OPENED = "run_opened"
STEP_CONTEXT_ASSEMBLED = "context_assembled"
STEP_MEMORY_RECALLED = "memory_recalled"
STEP_MEMORY_RECALL_SKIPPED = "memory_recall_skipped"
STEP_CODE_VERIFIED = "code_verified"
STEP_BUSINESS_READ_VERIFIED = "business_read_verified"
STEP_RETRIEVAL_OBSERVED = "retrieval_observed"
STEP_MEMORY_RECALL_FAILED = "memory_recall_failed"
STEP_ENGINE_SELECTED = "engine_selected"
STEP_ENGINE_INVOKED = "engine_invoked"
STEP_MODEL_USAGE_REPORTED = "model_usage_reported"
STEP_ENGINE_FAILED = "engine_failed"
STEP_MEMORY_WRITTEN = "memory_written"
STEP_MEMORY_WRITE_FAILED = "memory_write_failed"
STEP_RUN_CLOSED = "run_closed"


def _utcnow() -> datetime:
    return datetime.now(UTC)


class ClosureStatus(StrEnum):
    """What actually happened when a turn tried to close durably."""

    CLOSED = "closed"
    """The terminal event and the terminal outcome committed in one transaction."""

    ALREADY_CLOSED = "already_closed"
    """The identical terminal outcome was already committed. Idempotent success."""

    ROLLED_BACK = "rolled_back"
    """The transaction definitely did not commit. Nothing landed.

    Safe to revise the conclusion and retry: since nothing is on record, a
    retry that adds ``JOURNAL_PERSISTENCE_UNAVAILABLE`` cannot conflict with an
    earlier committed state, because there is no earlier committed state.
    """

    INDETERMINATE = "indeterminate"
    """A commit was issued and its acknowledgement was lost.

    Distinct from ``ROLLED_BACK`` on purpose, and the distinction is
    load-bearing. After a rollback we know the run is untouched; here we do
    not, and revising the conclusion before reading the database back would
    risk overwriting a conclusion that did commit. A retry must reconcile
    against storage first.
    """


@dataclass(frozen=True)
class ClosureReceipt:
    """The typed result of a durable-closure attempt."""

    status: ClosureStatus
    detail: str | None = None
    #: The originating exception, kept as structured provenance rather than
    #: flattened into a string. The Brain never lets a journalling error
    #: replace the caller's real exception, so this is the only place the
    #: underlying failure survives for an operator to inspect.
    cause: BaseException | None = None

    @property
    def is_durable(self) -> bool:
        """True only when the terminal state is on disk.

        ``ALREADY_CLOSED`` counts: the outcome is committed, this attempt just
        was not the one that committed it.
        """

        return self.status in (ClosureStatus.CLOSED, ClosureStatus.ALREADY_CLOSED)

    @property
    def may_revise_conclusion(self) -> bool:
        """True only when nothing can possibly be on record for this run.

        The guard against the failure mode of "commit COMPLETED ambiguously,
        then retry as DEGRADED and create a conflict with yourself". Revising
        is safe after a definite rollback and never after an indeterminate one.
        """

        return self.status is ClosureStatus.ROLLED_BACK


@dataclass(frozen=True)
class BusinessReadArchive:
    """The one assistant row committed with a verified read's Brain outcome."""

    tenant_id: str
    user_id: str
    thread_id: str
    response: str
    user: dict
    scope: object
    request: object
    source: object
    readback_source: object


def _verify_business_archive_authority(db, archive: BusinessReadArchive, proof, *, archived=False) -> None:
    """Recheck current customer authority, Office grant, sources and original turn."""
    import hashlib
    import json

    from app.auth.dependencies import customer_key_principal, require_active_account_session
    from app.cognitive.agents.tool_registry import get_read_source_in_session
    from app.commerce.canonical import PRODUCT_ID
    from app.db.cognitive_agent_models import AgentToolRegistryRow
    from app.db.apikey_models import APIKey
    from app.db.cognitive_models import CognitiveLayerFlag
    from app.db.entitlement_models import PackageEntitlementVersion
    from app.db.org_models import Organization
    from app.db.user_models import User, UserSession
    from app.entitlements.resolver import resolve_effective_package
    from app.office.authorization import resolve_business_read_scope
    from app.office.models import (
        OrganizationWorkspaceAuthorityRecord,
        WorkspaceMembershipRecord,
        WorkspaceRecord,
    )
    from app.youtab_chat.orm import YoutabChatMessage, YoutabChatThread
    from sqlalchemy import select, text

    if db.bind.dialect.name != "postgresql":
        raise ValueError("business_read_subscription_lock_unavailable")
    request, scope = archive.request, archive.scope
    if (
        not proof.thread_id or archive.thread_id != proof.thread_id
        or archive.tenant_id != proof.tenant_id or archive.user_id != proof.user_id
        or hashlib.sha256(archive.response.encode()).hexdigest() != proof.response_sha256
        or archive.user.get("tenant_id") != proof.tenant_id
        or archive.user.get("user_id") != proof.user_id
        or archive.user.get("session_id") != proof.account_session_id
        or archive.user.get("customer_key_id") != proof.customer_key_id
        or scope.tenant_id != proof.tenant_id or scope.user_id != proof.user_id
        or scope.session_id != proof.account_session_id
        or scope.customer_key_id != proof.customer_key_id
        or request.workspace_id != proof.workspace_id
        or request.source_id != proof.source_id
        or request.source_version != proof.source_version
        or request.operation_id != proof.operation_id
        or request.entity_id != proof.entity_id
    ):
        raise ValueError("business_read_authority_binding_mismatch")
    # Keep the mutable admission rows stable until this terminal transaction commits.
    for statement in (
        (select(UserSession).where(UserSession.id == proof.account_session_id)
         if proof.account_session_id else select(APIKey).where(APIKey.id == proof.customer_key_id)),
        select(User).where(User.id == proof.user_id),
        select(Organization).where(Organization.id == proof.tenant_id),
        select(OrganizationWorkspaceAuthorityRecord).where(
            OrganizationWorkspaceAuthorityRecord.tenant_id == proof.tenant_id,
            OrganizationWorkspaceAuthorityRecord.organization_id == proof.tenant_id,
        ),
        select(WorkspaceRecord).where(WorkspaceRecord.id == proof.workspace_id),
        select(WorkspaceMembershipRecord).where(
            WorkspaceMembershipRecord.id == scope.workspace.membership_id,
            WorkspaceMembershipRecord.tenant_id == proof.tenant_id,
        ),
        select(CognitiveLayerFlag).where(
            CognitiveLayerFlag.tenant_id == proof.tenant_id,
            CognitiveLayerFlag.flag_name == "simorgh_business_read_enabled",
        ),
        *(select(AgentToolRegistryRow).where(
            AgentToolRegistryRow.tenant_id == proof.tenant_id,
            AgentToolRegistryRow.tool_name == name,
        ) for name in sorted((request.tool_name, archive.source.readback_tool_name))),
    ):
        if db.scalar(statement.with_for_update(read=True, nowait=True).execution_options(
            populate_existing=True,
        )) is None:
            raise ValueError("business_read_authority_missing")
    trigger = db.scalar(text("""
        SELECT EXISTS (
            SELECT 1 FROM pg_trigger
            WHERE tgname = 'trg_simorgh_business_read_subscription_lock'
              AND tgrelid = to_regclass('public.subscriptions')
              AND tgenabled = 'O'
        )
    """))
    if not trigger:
        raise ValueError("business_read_subscription_lock_missing")
    if not db.scalar(text("SELECT pg_try_advisory_xact_lock(7993462, hashtext(:tenant))"),
                     {"tenant": proof.tenant_id}):
        raise ValueError("business_read_subscription_change_in_progress")
    package = resolve_effective_package(
        db, billing_account_id=proof.tenant_id, product_id=PRODUCT_ID,
    )
    if db.scalar(select(PackageEntitlementVersion).where(
        PackageEntitlementVersion.id == package.entitlement_version_id,
        PackageEntitlementVersion.status == "enabled",
    ).with_for_update(read=True, nowait=True)) is None:
        raise ValueError("business_read_entitlement_changed")
    if proof.account_session_id:
        if require_active_account_session(db, user=archive.user) != proof.account_session_id:
            raise ValueError("business_read_session_changed")
    else:
        key = db.get(APIKey, proof.customer_key_id, populate_existing=True)
        current = customer_key_principal(db, key)
        if (current["customer_key_id"] != proof.customer_key_id
                or current["tenant_id"] != proof.tenant_id
                or current["user_id"] != proof.user_id
                or current["workspace_id"] != proof.workspace_id):
            raise ValueError("business_read_customer_key_changed")
    workspace = resolve_business_read_scope(
        db, principal_user_id=proof.user_id, workspace_locator=proof.workspace_id,
    )
    if workspace != scope.workspace:
        raise ValueError("business_read_workspace_changed")
    if (
        get_read_source_in_session(
            db, scope=scope, tool_name=request.tool_name, version=proof.source_version,
        ) != archive.source
        or get_read_source_in_session(
            db, scope=scope, tool_name=archive.source.readback_tool_name,
            version=proof.source_version,
        ) != archive.readback_source
        or archive.readback_source.source_id != proof.readback_source_id
        or archive.readback_source.version != proof.readback_source_version
    ):
        raise ValueError("business_read_source_changed")
    thread = db.scalar(select(YoutabChatThread).where(
        YoutabChatThread.id == proof.thread_id,
        YoutabChatThread.tenant_id == proof.tenant_id,
    ).with_for_update())
    original = db.scalar(select(YoutabChatMessage).where(
        YoutabChatMessage.thread_id == proof.thread_id,
        YoutabChatMessage.tenant_id == proof.tenant_id,
        YoutabChatMessage.sequence == 0,
    ))
    if (
        thread is None or thread.owner_user_id != proof.user_id
        or thread.lifecycle_state != "active" or thread.last_sequence != (1 if archived else 0)
        or original is None or original.role != "user"
        or hashlib.sha256((original.content or "").encode()).hexdigest() != proof.request_sha256
        or not request.matches_original(original.content)
        or not request.matches_observation(original.content, json.loads(archive.response))
    ):
        raise ValueError("business_read_original_turn_changed")
    if archived:
        assistant = db.scalar(select(YoutabChatMessage).where(
            YoutabChatMessage.thread_id == proof.thread_id,
            YoutabChatMessage.tenant_id == proof.tenant_id,
            YoutabChatMessage.sequence == 1,
        ))
        run = db.scalar(select(BrainRun).where(
            BrainRun.brain_run_id == proof.brain_run_id,
            BrainRun.tenant_id == proof.tenant_id, BrainRun.user_id == proof.user_id,
        ))
        terminal = db.scalar(select(BrainTraceEventRow).where(
            BrainTraceEventRow.brain_run_id == proof.brain_run_id,
            BrainTraceEventRow.step == STEP_RUN_CLOSED,
        ))
        if (assistant is None or assistant.role != "assistant"
            or hashlib.sha256((assistant.content or "").encode()).hexdigest() != proof.response_sha256
            or run is None or run.outcome != "completed" or terminal is None
            or terminal.detail.get("task_proof") != proof.model_dump()):
            raise ValueError("business_read_archived_proof_changed")


class _TerminalWriteRejected(RuntimeError):
    """Internal marker: a terminal write failed before any commit was issued.

    Carries the real database error as ``__cause__``. Definite by construction:
    every statement is flushed explicitly before the commit boundary, so
    reaching this marker means the DBAPI never saw a COMMIT for this
    transaction.
    """


class _CommitAcknowledgementLost(RuntimeError):
    """Internal marker: the commit was issued and its result is unknown."""


def _cause_name(exc: BaseException) -> str:
    """The originating error's type name, for the receipt's ``detail``.

    The marker classes above exist to route the failure, not to describe it, so
    what a reader needs is the exception underneath — an ``IntegrityError`` and
    a dropped connection are the same marker and very different incidents.
    """

    cause = exc.__cause__ or exc
    return type(cause).__name__


class BrainRunNotFound(LookupError):
    """No ``brain_run`` row exists for this identifier.

    Raised by :meth:`BrainJournal.attach` rather than creating the row, so a
    stray or mistyped identifier cannot fabricate a cognitive run that never
    happened.
    """

    def __init__(self, brain_run_id: str) -> None:
        self.brain_run_id = brain_run_id
        super().__init__(f"no brain run {brain_run_id!r} exists")


class TerminalOutcomeConflict(RuntimeError):
    """A different terminal outcome is already committed for this run.

    Raised rather than silently overwritten: a run that failed and was then
    recorded as completed is worse than a run nobody could close, because the
    first is invisible and the second is at least detectable.
    """

    def __init__(self, *, brain_run_id: str, committed: str, attempted: str) -> None:
        self.brain_run_id = brain_run_id
        self.committed = committed
        self.attempted = attempted
        super().__init__(
            f"brain run {brain_run_id} is already closed as {committed!r}; "
            f"refusing to overwrite with {attempted!r}"
        )


def _terminal_detail(result: BrainResult) -> dict[str, Any]:
    """The trace payload for a terminal event. Never persist response content."""

    detail = {
        "outcome": result.outcome.value,
        "degradations": [d.value for d in result.degradations],
        "failure_kind": result.failure_kind.value if result.failure_kind else None,
    }
    if result.task_proof is not None:
        detail["task_proof"] = result.task_proof.model_dump()
    if result.outcome.value == "completed" and result.decision is not None:
        detail["response_sha256"] = hashlib.sha256(result.content.encode()).hexdigest()
    return detail


def _row_matches(row: BrainRun, result: BrainResult) -> bool:
    """Is the committed terminal state the same conclusion as this one?

    Compared on the fields that define the conclusion — outcome, failure kind
    and degradations — and deliberately not on timing or counters, which can
    differ between a first attempt and its retry without the conclusion having
    changed.
    """

    committed_failure = row.failure_kind
    attempted_failure = result.failure_kind.value if result.failure_kind else None
    return (
        row.outcome == result.outcome.value
        and committed_failure == attempted_failure
        and sorted(row.degradations or []) == sorted(d.value for d in result.degradations)
    )


def _apply_terminal(row: BrainRun, result: BrainResult) -> None:
    """Write the terminal state onto the run row. Caller owns the transaction."""

    row.outcome = result.outcome.value
    row.degradations = [d.value for d in result.degradations]
    row.failure_kind = result.failure_kind.value if result.failure_kind else None
    row.failure_detail = result.failure_detail
    row.recall_count = result.recall_count
    row.memory_written = result.memory_written
    row.memory_disposition = result.memory_disposition.value
    row.elapsed_ms = result.elapsed_ms
    row.finished_at = _utcnow()
    if result.decision is not None:
        row.engine_ref = result.decision.engine_ref
        row.sovereignty_class = result.decision.sovereignty_class
        row.selection_reason = result.decision.selection_reason
        row.engine_substituted = result.decision.substituted


class BrainJournal:
    """One journal per turn. Not shared across turns and not thread-safe."""

    def __init__(
        self,
        brain_run_id: str,
        *,
        session_factory=SessionLocal,
        on_locked: Callable[[object], None] | None = None,
    ) -> None:
        self.brain_run_id = brain_run_id
        self._session_factory = session_factory
        #: Called inside the terminal transaction, after the run row lock is
        #: held and before anything is written. Injected the same way
        #: ``session_factory`` is — production passes nothing and the hook is
        #: never consulted, so there is no test-specific global state in the
        #: shipped path.
        #:
        #: It exists because "both workers were ready to call `close_run`" and
        #: "both workers were inside overlapping transactions" are different
        #: claims, and only a hook that can hold one worker *while it holds the
        #: lock* can demonstrate the second.
        self._on_locked = on_locked
        self._next_index = 0
        #: The hash of the most recently appended event, which the next event
        #: chains to. ``None`` means "no event yet", so the first append links to
        #: the run's genesis root. Seeded from storage by :meth:`attach`.
        self._last_hash: str | None = None
        self._attached = False
        self._events: list[BrainTraceEvent] = []
        #: Set when a trace or run write could not commit. The runtime turns
        #: this into a named degradation instead of discarding it.
        self.persistence_degraded = False

    # -- recovery -----------------------------------------------------------

    @classmethod
    def attach(
        cls,
        brain_run_id: str,
        *,
        session_factory=SessionLocal,
        on_locked: Callable[[object], None] | None = None,
    ) -> BrainJournal:
        """Attach a new journal to a run that already exists in storage.

        The persistence primitive CP-04's reaper will need, and nothing more:
        no scheduling, no sweep, no policy. What it provides is the ability to
        close a run without the object that opened it, which the first cut
        could not do — a fresh journal started its counter at zero and would
        collide with the run's own ``run_opened`` event.

        The position is derived from storage rather than assumed, so an
        attached journal can append and close as if it had been there all
        along. Raises :class:`BrainRunNotFound` when there is no such run:
        inventing a run row from a stray identifier would fabricate exactly the
        evidence this table exists to be trusted for.
        """

        with session_factory() as db:
            exists = db.execute(
                select(BrainRun.brain_run_id).where(BrainRun.brain_run_id == brain_run_id)
            ).scalar()
            if exists is None:
                raise BrainRunNotFound(brain_run_id)
            highest = db.execute(
                select(func.max(BrainTraceEventRow.step_index)).where(
                    BrainTraceEventRow.brain_run_id == brain_run_id
                )
            ).scalar()
            # Seed the chain head from the durable last event so an attached
            # journal (a reaper, a cross-process retry) continues the hash chain
            # rather than restarting it at genesis.
            last_hash = None
            if highest is not None:
                last_hash = db.execute(
                    select(BrainTraceEventRow.event_hash).where(
                        BrainTraceEventRow.brain_run_id == brain_run_id,
                        BrainTraceEventRow.step_index == int(highest),
                    )
                ).scalar()

        journal = cls(brain_run_id, session_factory=session_factory, on_locked=on_locked)
        journal._next_index = 0 if highest is None else int(highest) + 1
        journal._last_hash = last_hash
        journal._attached = True
        return journal

    @property
    def is_attached(self) -> bool:
        """True when this journal resumed an existing run rather than opening one."""

        return self._attached

    # -- run lifecycle ------------------------------------------------------

    def open_run(self, request: BrainRequest, *, identity_revision: int) -> None:
        """Insert the run row before inference starts.

        Opening before rather than after is what makes an interrupted turn
        discoverable: a row that exists with ``finished_at`` NULL is evidence,
        a row that was never written is silence.
        """
        from app.youtab_chat.code_first import isolated_user_history


        try:
            with self._session_factory() as db:
                db.add(
                    BrainRun(
                        brain_run_id=self.brain_run_id,
                        request_id=request.request_id,
                        tenant_id=request.principal.tenant_id,
                        user_id=request.principal.user_id,
                        surface=request.principal.surface,
                        session_id=request.principal.session_id,
                        thread_id=request.thread_id,
                        objective_id=request.objective_id,
                        identity_revision=identity_revision,
                        degradations=[],
                    )
                )
                db.commit()
        except Exception:  # journalling must not fail a turn
            self.persistence_degraded = True
            log.exception("brain run open failed run=%s", self.brain_run_id)

        self.append(
            STEP_RUN_OPENED,
            {
                "surface": request.principal.surface,
                "has_thread": request.thread_id is not None,
                "has_objective": request.objective_id is not None,
                "request_sha256": hashlib.sha256(request.utterance.encode("utf-8", "surrogatepass")).hexdigest(),
                "single_text_context": not request.has_attachments and (
                    not request.native_history or isolated_user_history(
                        request.native_history, request.utterance,
                    )
                ),
            },
        )

    def close_run(
        self, result: BrainResult, *, business_archive: BusinessReadArchive | None = None,
    ) -> ClosureReceipt:
        """Commit the terminal trace event and the terminal outcome atomically.

        One transaction, both writes. The previous shape appended the
        ``run_closed`` event in its own transaction and then updated the run
        row in a second one, and swallowed a failure in either — which let a
        run reach a half-closed state that nothing could tell apart from a
        healthy one: a ``run_closed`` event on record, ``brain_run.outcome``
        still NULL, and the in-memory turn already believing it was finished
        and refusing to retry.

        The row is locked ``FOR UPDATE`` on backends that have row locks, so
        two concurrent closers serialise rather than race. On SQLite there is
        no row-level lock — it serialises the whole database instead — and the
        partial unique index on ``(brain_run_id) WHERE step = 'run_closed'``
        is what makes a duplicate terminal event impossible on both backends.

        Returns a :class:`ClosureReceipt` rather than ``None`` so the caller
        can tell "committed", "already committed identically" and "could not
        be proven durable" apart. Raises :class:`TerminalOutcomeConflict` when
        a *different* terminal outcome is already on record — overwriting it
        would let a failure be rewritten as a success after the fact.
        """

        terminal = _terminal_detail(result)
        if result.task_proof is not None and result.task_proof.capability == "business.read" and (
            business_archive is None
            or business_archive.tenant_id != result.task_proof.tenant_id
            or business_archive.user_id != result.task_proof.user_id
            or business_archive.thread_id != result.task_proof.thread_id
            or business_archive.response != result.content
        ):
            return ClosureReceipt(status=ClosureStatus.ROLLED_BACK, detail="business_read_archive_missing")
        try:
            with self._session_factory() as db:
                row = self._locked_run(db)
                if self._on_locked is not None:
                    # The lock is held and nothing has been written yet.
                    self._on_locked(db)
                if row is None:
                    # `open_run` never committed. There is nothing to close and
                    # nothing to be confident about.
                    self.persistence_degraded = True
                    return ClosureReceipt(
                        status=ClosureStatus.ROLLED_BACK,
                        detail="run_row_missing",
                    )

                if row.outcome is not None:
                    # Somebody already closed it. Same conclusion → idempotent
                    # success and no second event. Different conclusion → a
                    # real invariant violation the caller must see.
                    if _row_matches(row, result):
                        committed = (
                            db.query(BrainTraceEventRow)
                            .filter(
                                BrainTraceEventRow.brain_run_id == self.brain_run_id,
                                BrainTraceEventRow.step == STEP_RUN_CLOSED,
                            )
                            .first()
                        )
                        previous = (committed.detail or {}) if committed else {}
                        if (previous.get("task_proof") == terminal.get("task_proof")
                            and ("response_sha256" not in previous
                                 or previous["response_sha256"] == terminal.get("response_sha256"))):
                            return ClosureReceipt(status=ClosureStatus.ALREADY_CLOSED)
                    raise TerminalOutcomeConflict(
                        brain_run_id=self.brain_run_id,
                        committed=str(row.outcome),
                        attempted=result.outcome.value,
                    )

                # Allocate the terminal index from what is *durably* on record,
                # not from this object's private counter. A journal constructed
                # fresh — by a reaper, by a retry in another process — starts
                # its counter at zero and would collide with the run's own
                # `run_opened` event at index 0, so a run could only ever be
                # closed by the exact object that opened it. Reading the
                # maximum here, while the row lock is held, is what makes
                # closure a property of the run rather than of a live object.
                terminal_index = self._durable_next_index(db)
                event = BrainTraceEvent(
                    step_index=terminal_index,
                    step=STEP_RUN_CLOSED,
                    detail=terminal,
                )
                # Chain the terminal event to the durable last event's hash,
                # read while the row lock is held (an attached closer has no
                # in-memory chain head). Genesis root only if this is somehow the
                # very first event.
                terminal_prev = self._durable_last_hash(db, before_index=terminal_index)
                if terminal_prev is None:
                    terminal_prev = genesis_root(self.brain_run_id)
                terminal_hash = event_hash(
                    brain_run_id=self.brain_run_id,
                    step_index=event.step_index,
                    step=event.step,
                    detail=event.detail,
                    prev_hash=terminal_prev,
                )
                db.add(
                    BrainTraceEventRow(
                        brain_run_id=self.brain_run_id,
                        step_index=event.step_index,
                        step=event.step,
                        detail=event.detail,
                        occurred_at=event.occurred_at,
                        event_hash=terminal_hash,
                        prev_hash=terminal_prev,
                        hash_version=HASH_VERSION,
                    )
                )
                # Both terminal writes are flushed explicitly, and in this
                # order, before the commit boundary is reached at all.
                #
                # The ordering is load-bearing: the post-terminal trigger
                # refuses any event inserted into a run that is already
                # terminal, and SQLAlchemy's unit of work does not guarantee
                # INSERT-before-UPDATE on its own, so without the first flush
                # the legitimate terminal transaction could trip the very guard
                # that exists to stop illegitimate ones.
                #
                # The *second* flush is what makes the failure classification
                # honest. Leaving the UPDATE to the implicit flush inside
                # `Session.commit()` meant a trigger, constraint or
                # serialization failure on that UPDATE surfaced from
                # `commit()` and was recorded as INDETERMINATE — even though no
                # DBAPI commit had been issued and the transaction had
                # certainly rolled back. That misclassification then withheld
                # `may_revise_conclusion` from a turn that was perfectly safe
                # to revise. Flushing here moves every such failure to where it
                # belongs: a definite rollback.
                try:
                    db.flush()
                    _apply_terminal(row, result)
                    db.flush()
                    if result.task_proof is not None and result.task_proof.capability == "business.read":
                        from app.youtab_chat.repositories import MessageRepository

                        _verify_business_archive_authority(db, business_archive, result.task_proof)
                        MessageRepository(db).append_assistant_message(
                            tenant_id=business_archive.tenant_id,
                            thread_id=business_archive.thread_id,
                            content=business_archive.response,
                            model_provider="simorgh-code",
                            model_name="business.read",
                            model_sovereignty_class="local",
                            actor_user_id=business_archive.user_id,
                        )
                        db.flush()
                except Exception as exc:
                    # Nothing was committed and nothing can have been. Roll back
                    # explicitly rather than relying on the context manager, so
                    # "definite rollback" is something this code does, not
                    # something it assumes.
                    #
                    # A rollback that itself raises must not cost us the real
                    # cause: the classification is still ROLLED_BACK either way
                    # (no COMMIT was issued), and the DDL error the operator
                    # needs to see is the one from the flush, not from the
                    # cleanup. Losing it would send them looking in the wrong
                    # place, so the original is re-raised regardless.
                    try:
                        db.rollback()
                    except Exception:
                        log.exception("brain run rollback also failed run=%s", self.brain_run_id)
                    raise _TerminalWriteRejected() from exc

                # Only now, with no pending SQL left, is a failure genuinely
                # ambiguous: the commit was issued and its acknowledgement may
                # simply have been lost.
                try:
                    db.commit()
                except Exception as exc:
                    raise _CommitAcknowledgementLost() from exc
        except TerminalOutcomeConflict:
            raise
        except _TerminalWriteRejected as exc:
            # A terminal INSERT or UPDATE was rejected before any commit was
            # attempted. Definite: the conclusion may safely be revised and
            # retried, because nothing is on record to conflict with.
            self.persistence_degraded = True
            log.exception("brain run terminal write rejected run=%s", self.brain_run_id)
            return ClosureReceipt(
                status=ClosureStatus.ROLLED_BACK,
                detail=_cause_name(exc),
                cause=exc.__cause__,
            )
        except _CommitAcknowledgementLost as exc:
            # The commit was issued and we never learned its fate. Saying
            # "rolled back" here would be a guess, and acting on that guess is
            # how a committed conclusion gets overwritten.
            self.persistence_degraded = True
            log.exception("brain run close indeterminate run=%s", self.brain_run_id)
            return ClosureReceipt(
                status=ClosureStatus.INDETERMINATE,
                detail=_cause_name(exc),
                cause=exc.__cause__,
            )
        except Exception as exc:
            # Raised before the commit was issued — building the session,
            # taking the lock, flushing. Nothing can have landed.
            self.persistence_degraded = True
            log.exception("brain run close rolled back run=%s", self.brain_run_id)
            return ClosureReceipt(
                status=ClosureStatus.ROLLED_BACK,
                detail=type(exc).__name__,
                cause=exc,
            )

        # Mirror the committed event in memory only after it is durable, so
        # `trace()` cannot report a step the database never accepted.
        self._next_index = event.step_index + 1
        self._events.append(event)
        return ClosureReceipt(status=ClosureStatus.CLOSED)

    def _durable_next_index(self, db) -> int:
        """The next free ``step_index`` for this run, read from storage.

        Safe to call only while the run row is locked: between reading the
        maximum and inserting, a concurrent writer holding no lock could take
        the same index. The terminal path holds `FOR UPDATE`; ordinary appends
        do not need this because an in-flight turn has exactly one writer (the
        request serving it), and that writer owns its counter.
        """

        highest = db.execute(
            select(func.max(BrainTraceEventRow.step_index)).where(
                BrainTraceEventRow.brain_run_id == self.brain_run_id
            )
        ).scalar()
        return 0 if highest is None else int(highest) + 1

    def _durable_last_hash(self, db, *, before_index: int) -> str | None:
        """The ``event_hash`` of the highest-indexed event below ``before_index``.

        The terminal event chains to whatever is durably last, read while the
        run row lock is held. Returns ``None`` when no prior event exists.
        """

        return db.execute(
            select(BrainTraceEventRow.event_hash)
            .where(
                BrainTraceEventRow.brain_run_id == self.brain_run_id,
                BrainTraceEventRow.step_index < before_index,
            )
            .order_by(BrainTraceEventRow.step_index.desc())
            .limit(1)
        ).scalar()

    def _locked_run(self, db) -> BrainRun | None:
        """Fetch the run row, holding a row lock where the backend has one.

        PostgreSQL gets ``FOR UPDATE``: two closers racing on the same run
        must not both read ``outcome IS NULL`` and both proceed. SQLite has no
        row-level locking at all, so the query is issued plainly and the
        partial unique index carries the guarantee there — stating that
        explicitly is better than emitting a clause one backend silently
        ignores.
        """

        query = db.query(BrainRun).filter(BrainRun.brain_run_id == self.brain_run_id)
        if db.bind is not None and db.bind.dialect.name == "postgresql":
            query = query.with_for_update()
        return query.one_or_none()

    # -- steps --------------------------------------------------------------

    def append(self, step: str, detail: dict[str, Any] | None = None) -> BrainTraceEvent:
        """Record one step and commit it now.

        ``detail`` must stay free of prompts, response bodies, credentials and
        endpoints (OWASP A09). Callers pass counts, flags and taxonomy tokens.
        """

        event = BrainTraceEvent(
            step_index=self._next_index,
            step=step,
            detail=detail or {},
        )
        self._next_index += 1
        self._events.append(event)

        # Chain this event to its predecessor (or the run's genesis root for the
        # first event). Computed before the write and advanced in lockstep with
        # the index, so a persistence degradation surfaces later as an honest
        # chain break rather than a silently re-based chain.
        prev = self._last_hash if self._last_hash is not None else genesis_root(self.brain_run_id)
        ehash = event_hash(
            brain_run_id=self.brain_run_id,
            step_index=event.step_index,
            step=event.step,
            detail=event.detail,
            prev_hash=prev,
        )
        self._last_hash = ehash

        try:
            with self._session_factory() as db:
                db.add(
                    BrainTraceEventRow(
                        brain_run_id=self.brain_run_id,
                        step_index=event.step_index,
                        step=event.step,
                        detail=event.detail,
                        occurred_at=event.occurred_at,
                        event_hash=ehash,
                        prev_hash=prev,
                        hash_version=HASH_VERSION,
                    )
                )
                db.commit()
        except Exception:
            self.persistence_degraded = True
            log.exception("brain trace write failed run=%s step=%s", self.brain_run_id, step)

        return event

    # -- read ---------------------------------------------------------------

    def trace(self) -> BrainTrace:
        """The in-memory view of this turn, for the caller and for tests."""

        return BrainTrace(brain_run_id=self.brain_run_id, events=tuple(self._events))


def load_trace(brain_run_id: str, *, session_factory=SessionLocal) -> BrainTrace:
    """Read a persisted trace back in step order.

    Exists so a crash test can assert what actually reached the database,
    rather than what the in-memory journal believed it had written.
    """

    with session_factory() as db:
        rows = (
            db.query(BrainTraceEventRow)
            .filter(BrainTraceEventRow.brain_run_id == brain_run_id)
            .order_by(BrainTraceEventRow.step_index.asc())
            .all()
        )
    return BrainTrace(
        brain_run_id=brain_run_id,
        events=tuple(
            BrainTraceEvent(
                step_index=r.step_index,
                step=r.step,
                detail=dict(r.detail or {}),
                occurred_at=r.occurred_at or _utcnow(),
            )
            for r in rows
        ),
    )


__all__ = [
    "STEP_BUSINESS_READ_VERIFIED",
    "STEP_CODE_VERIFIED",
    "STEP_CONTEXT_ASSEMBLED",
    "STEP_ENGINE_FAILED",
    "STEP_ENGINE_INVOKED",
    "STEP_ENGINE_SELECTED",
    "STEP_MEMORY_RECALLED",
    "STEP_MEMORY_RECALL_FAILED",
    "STEP_MEMORY_RECALL_SKIPPED",
    "STEP_MEMORY_WRITE_FAILED",
    "STEP_MEMORY_WRITTEN",
    "STEP_RUN_CLOSED",
    "STEP_RUN_OPENED",
    "BrainJournal",
    "BrainRunNotFound",
    "BusinessReadArchive",
    "ClosureReceipt",
    "ClosureStatus",
    "TerminalOutcomeConflict",
    "load_trace",
]
