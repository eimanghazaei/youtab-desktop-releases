import asyncio
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime

from app.core.limits_policy import resolve_int_required
from app.db.database import SessionLocal
from app.db.learning_models import AgentCallTask
from app.db.user_models import User
from app.db.voice_models import VoiceCall
from app.learning.call_provider import place_agent_call_task
from app.learning.call_safety import (
    agent_call_recovery_status,
    block_agent_call_task,
    claim_agent_call_task,
    is_agent_call_authorized,
    is_agent_call_claim_expired,
    parse_scheduled_at,
    transition_agent_call_task_status,
)
from app.monitoring.scheduler_metrics import (
    AGENT_CALL_QUEUE,
    queue_service_timer,
    set_queue_depth,
)
from app.voice.reports import generate_and_persist_report
from sqlalchemy import and_, func, or_
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)

# BN-05: the per-cycle scan was ``.all()`` — an unbounded read that grows the
# working set (and the event-loop stall of the for-loop below) with the whole
# backlog. Each cycle now reads at most this many rows; a backlog larger than
# the batch is drained across subsequent cycles in a deterministic order (see
# the ``order_by`` on the scan), so nothing is starved. Env-tunable via the
# shared limits resolver so an operator can raise it without a code change, and
# empty/invalid/non-positive values fall back to the shipped default rather than
# breaking the boot (see app.core.limits_policy).
_SCAN_BATCH_LIMIT_ENV = "AGENT_CALL_SCAN_BATCH_LIMIT"
_SCAN_BATCH_LIMIT_DEFAULT = 100


def _scan_batch_limit() -> int:
    """Resolve the bounded scan size for this cycle.

    Resolved per cycle (not pinned at import) so an operator's change takes
    effect on the next tick and so tests can drive it with ``monkeypatch.setenv``.
    """
    return resolve_int_required(
        _SCAN_BATCH_LIMIT_ENV,
        default=_SCAN_BATCH_LIMIT_DEFAULT,
        constant="_SCAN_BATCH_LIMIT_DEFAULT",
        module="app.workers.call_scheduler",
    )


RECONCILABLE_STATUSES = (
    "queued",
    "ready",
    "calling",
    "initiated",
    "ringing",
    "in-progress",
    "answered",
)

TERMINAL_STATUSES = ("completed", "busy", "failed", "no-answer", "canceled", "cancelled")
RECOVERY_STATUSES = (*TERMINAL_STATUSES, "dispatch_unknown")


def _eligible_predicate():
    """The WHERE clause for rows the scheduler must act on this cycle.

    Deliberately broad: it selects both dispatchable rows AND in-flight calls
    (``calling``/``initiated``/``ringing``/``in-progress``/``answered``) that
    need *reconciliation* against provider-observed truth, plus recovery-needed
    terminal rows lacking a report. This is the predicate for the row SCAN — not
    for the queue-depth gauge (see ``_waiting_predicate``).
    """
    return or_(
        AgentCallTask.status.in_(RECONCILABLE_STATUSES),
        and_(
            AgentCallTask.status.in_(RECOVERY_STATUSES),
            AgentCallTask.report.is_(None),
        ),
    )


#: The subset of ``RECONCILABLE_STATUSES`` that is genuinely *waiting to be
#: dispatched* — i.e. enqueued work that has not yet been handed to the
#: provider. Everything else in ``_eligible_predicate`` (the in-flight call
#: states and the recovery-terminal reconciliation rows) is being serviced or
#: reconciled, NOT waiting, so it must never inflate the saturation gauge.
WAITING_STATUSES = ("queued", "ready")


def _waiting_predicate():
    """The WHERE clause for the queue-depth gauge: enqueued dispatchable-waiting
    rows only.

    Distinct from ``_eligible_predicate`` on purpose. Feeding the broad
    scan predicate into a gauge named "queue depth" counted in-flight calls and
    recovery-reconciliation rows as waiting backlog, producing false saturation
    alerts and hiding whether dispatchable work was actually draining
    (Greptile P1). This predicate counts only ``queued``/``ready`` rows.

    Scheduled-but-not-yet-due rows in ``queued``/``ready`` ARE counted: they are
    genuinely in the queue awaiting their dispatch time, which is the standard
    queue-depth meaning. ``_is_due`` is a per-row Python check over the
    ``scheduled_at`` String column and is intentionally NOT applied here — the
    gauge stays a single bounded aggregate ``COUNT`` (no row fetch, no unbounded
    scan). The REQUIRED property is that in-flight/active and recovery rows do
    not inflate it.
    """
    return AgentCallTask.status.in_(WAITING_STATUSES)


def _waiting_depth(database: Session) -> int:
    """True count of enqueued dispatchable-waiting rows for the queue-depth
    gauge. An aggregate ``COUNT`` — it does not fetch rows, so it never
    reintroduces the unbounded-scan hazard the bounded batch removed."""
    total = database.query(func.count(AgentCallTask.id)).filter(_waiting_predicate()).scalar()
    return int(total or 0)


def _is_due(task: AgentCallTask, now: datetime) -> bool:
    if task.schedule_type == "now":
        return True
    if task.schedule_type != "scheduled" or not task.scheduled_at:
        return False
    scheduled = parse_scheduled_at(task.scheduled_at)
    if scheduled is None:
        return False
    return scheduled <= now


@dataclass(frozen=True)
class _AgentCallDispatchView:
    """Immutable, fully-materialised snapshot of the fields the off-loop
    dispatch reads off an ``AgentCallTask`` row.

    SCALE-03 (Greptile P1): ``place_agent_call_task`` runs on a thread-pool
    thread (``run_in_executor``) and duck-types many attributes off whatever it
    is handed (``org_id``, ``user_id``, ``contact_name``, ``phone_number``,
    ``message``, ``voice_id``, ``language``, ``caller_id_mode``,
    ``caller_display_name``, ``id`` — see
    ``app.learning.call_provider.place_agent_call_task``). Handing it the *live*
    ORM object is a data race: the ``except``/success handlers on the main
    thread commit the ``database`` session (SQLAlchemy default
    ``expire_on_commit=True`` expires every attribute), so an attribute read on
    the pool thread would trigger a lazy refresh against a session being
    committed/closed on another thread → ``DetachedInstanceError`` /
    concurrent-session-use, stranding the call in the non-retryable
    ``dispatch_unknown`` state.

    Fix: build this frozen view from the live row on the MAIN thread while the
    session is alive (before ``run_in_executor``), capturing plain values, and
    hand the *view* — never the ORM object — to the executor. The view is
    inert: reading it never touches a session, so no thread ever refreshes an
    expired attribute. The field set is exactly what ``place_agent_call_task``
    reads (verified against ``call_provider.py``); it uses only duck-typed
    attribute/``getattr`` access, so a matching frozen dataclass is a drop-in.
    """

    id: str
    org_id: str
    user_id: str
    contact_name: str
    phone_number: str
    message: str
    voice_id: str | None
    language: str | None
    caller_id_mode: str
    caller_display_name: str | None

    @classmethod
    def from_task(cls, task: AgentCallTask) -> "_AgentCallDispatchView":
        """Materialise every dispatch-read attribute now, on the caller's
        thread, so the returned view is fully self-contained. Mirrors the exact
        access pattern of ``place_agent_call_task`` (raw attribute for the
        always-present columns, ``getattr`` with a default for the optional
        ones) so the value the provider sees is unchanged."""
        return cls(
            id=task.id,
            org_id=task.org_id,
            user_id=task.user_id,
            contact_name=task.contact_name,
            phone_number=task.phone_number,
            message=task.message,
            voice_id=task.voice_id,
            language=getattr(task, "language", None),
            caller_id_mode=getattr(task, "caller_id_mode", "user"),
            caller_display_name=getattr(task, "caller_display_name", None),
        )


async def _process_cycle(database: Session, now: datetime) -> None:
    """Run one scheduler pass over a bounded batch of due/reconcilable tasks.

    Extracted from the ``while True`` loop so a single cycle is testable without
    spinning the loop or sleeping. Behaviour, ordering, and error handling are
    unchanged from the original inline body — the only differences are the
    bounded scan (BN-05), the queue-depth telemetry, and the off-loop dispatch.
    """
    candidates = (
        database.query(AgentCallTask)
        .filter(_eligible_predicate())
        # Deterministic FIFO order so a backlog larger than the batch drains
        # fairly across cycles instead of starving the oldest rows.
        .order_by(AgentCallTask.created_at.asc(), AgentCallTask.id.asc())
        .limit(_scan_batch_limit())
        .all()
    )

    # Backlog visibility. ``len(candidates)`` is capped at the scan batch limit,
    # so a backlog at or above the limit would look identical every cycle and
    # growth/drain would be invisible — the exact failure mode a bounded scan
    # introduces. Set the gauge from a TRUE COUNT of enqueued waiting-to-dispatch
    # rows (``_waiting_predicate``): an aggregate COUNT does not fetch the rows,
    # so it does not reintroduce the unbounded-scan hazard, and processing still
    # runs over the bounded batch. The gauge counts ONLY ``queued``/``ready``
    # work — in-flight calls and recovery-reconciliation rows (both selected by
    # the broader scan ``_eligible_predicate``) are being serviced, not waiting,
    # and must not inflate a saturation signal (Greptile P1).
    set_queue_depth(AGENT_CALL_QUEUE, _waiting_depth(database))

    for candidate in candidates:
        voice_call = (
            database.query(VoiceCall)
            .filter(
                VoiceCall.tenant_id == candidate.org_id,
                VoiceCall.user_id == candidate.user_id,
                VoiceCall.agent_call_task_id == candidate.id,
            )
            .order_by(VoiceCall.started_at.desc())
            .first()
        )
        if voice_call is not None:
            if voice_call.status in TERMINAL_STATUSES and voice_call.report_payload is None:
                try:
                    generate_and_persist_report(db=database, call=voice_call)
                except Exception as exc:
                    database.rollback()
                    log.warning(
                        "agent-call report reconciliation failed: %s",
                        exc.__class__.__name__,
                    )
                    continue
            recovered_status = agent_call_recovery_status(voice_call, now=now)
            if recovered_status:
                transition_agent_call_task_status(
                    database,
                    AgentCallTask,
                    task_id=candidate.id,
                    tenant_id=candidate.org_id,
                    user_id=candidate.user_id,
                    allowed_statuses=(candidate.status,),
                    new_status=recovered_status,
                    updates={
                        AgentCallTask.recording_url: voice_call.recording_url,
                        AgentCallTask.transcript: voice_call.transcription,
                        AgentCallTask.report: (
                            json.dumps(voice_call.report_payload)
                            if voice_call.report_payload is not None
                            else None
                        ),
                    },
                )
            continue

        if candidate.status == "calling":
            if is_agent_call_claim_expired(candidate, now=now):
                transition_agent_call_task_status(
                    database,
                    AgentCallTask,
                    task_id=candidate.id,
                    tenant_id=candidate.org_id,
                    user_id=candidate.user_id,
                    allowed_statuses=("calling",),
                    new_status="dispatch_unknown",
                    updates={AgentCallTask.claimed_at: None},
                )
            continue

        if candidate.status not in {"queued", "ready"}:
            continue

        if not _is_due(candidate, now):
            continue

        principal = (
            database.query(User)
            .filter(
                User.id == candidate.user_id,
                User.org_id == candidate.org_id,
            )
            .first()
        )
        if not is_agent_call_authorized(principal):
            block_agent_call_task(
                database,
                AgentCallTask,
                task_id=candidate.id,
                tenant_id=candidate.org_id,
                user_id=candidate.user_id,
                allowed_statuses=("queued", "ready"),
            )
            continue

        task = claim_agent_call_task(
            database,
            AgentCallTask,
            task_id=candidate.id,
            tenant_id=candidate.org_id,
            user_id=candidate.user_id,
            allowed_statuses=("queued", "ready"),
        )
        if task is None:
            continue

        # SCALE-03 (Greptile P1): capture an immutable, fully-materialised
        # snapshot of the row on THIS (main) thread — while the session is
        # alive — and hand that to the executor instead of the live ORM object.
        # ``place_agent_call_task`` runs on a pool thread and reads many
        # attributes off what it is given; a commit on the main thread (the
        # handlers below, ``expire_on_commit=True`` by default) would expire the
        # live row's attributes and turn a pool-thread read into a cross-thread
        # lazy refresh against a committing/closing session → DetachedInstance /
        # concurrent-session-use. The snapshot is inert, so no thread ever
        # refreshes an expired attribute. The scalar identity fields captured
        # here (``task_id``/``tenant_id``/``user_id``) are then reused by every
        # ``transition_*`` call below so the handlers likewise never trigger a
        # fresh attribute load that could race the executor.
        dispatch_view = _AgentCallDispatchView.from_task(task)
        task_id = dispatch_view.id
        tenant_id = dispatch_view.org_id
        user_id = dispatch_view.user_id

        try:
            # BN-05: ``place_agent_call_task`` is a synchronous, side-effecting
            # network dispatch. Called directly it blocked the event loop for the
            # whole outbound call; offload it to the default thread-pool executor
            # so the loop stays responsive. The default (shared) pool is
            # deliberate rather than a dedicated one: dispatch here is strictly
            # sequential — one await per cycle, proven bounded-to-one by
            # ``test_dispatch_concurrency_is_bounded_to_one_by_sequential_await``
            # — so at most one scheduler dispatch ever occupies a pool thread and
            # it cannot exhaust the shared pool. A dedicated bounded executor
            # would only become necessary if this dispatch were ever parallelised.
            # Behaviour, ordering, and the
            # exception handling below are unchanged — a failure in the executor
            # propagates here exactly as a direct call's would. The service time
            # is recorded whether the dispatch succeeds or raises.
            loop = asyncio.get_running_loop()
            with queue_service_timer(AGENT_CALL_QUEUE):
                result = await loop.run_in_executor(None, place_agent_call_task, dispatch_view)
        except asyncio.CancelledError:
            # BN-05: ``run_in_executor`` is a cancellation point. On gateway
            # shutdown the executor thread keeps running the outbound dispatch
            # while CancelledError unwinds this coroutine, so the outcome is
            # genuinely unknown — exactly the terminal-uncertain case. Record
            # ``dispatch_unknown`` (never leave the row stuck in ``calling``) and
            # then re-raise so cancellation is honoured, not swallowed. Uses the
            # pre-captured scalars, never a fresh read off ``task`` (see above).
            transition_agent_call_task_status(
                database,
                AgentCallTask,
                task_id=task_id,
                tenant_id=tenant_id,
                user_id=user_id,
                allowed_statuses=("calling",),
                new_status="dispatch_unknown",
            )
            log.warning("agent-call dispatch cancelled mid-flight; marked dispatch_unknown")
            raise
        except Exception as exc:
            transition_agent_call_task_status(
                database,
                AgentCallTask,
                task_id=task_id,
                tenant_id=tenant_id,
                user_id=user_id,
                allowed_statuses=("calling",),
                new_status="dispatch_unknown",
            )
            log.error(
                "agent-call dispatch outcome unknown: %s",
                exc.__class__.__name__,
            )
            continue

        report = result.get("report")
        transition_agent_call_task_status(
            database,
            AgentCallTask,
            task_id=task_id,
            tenant_id=tenant_id,
            user_id=user_id,
            allowed_statuses=("calling",),
            new_status=result["status"],
            updates={
                AgentCallTask.recording_url: result.get("recording_url"),
                AgentCallTask.transcript: result.get("transcript"),
                AgentCallTask.report: json.dumps(report) if report is not None else None,
            },
        )


async def process_calls():
    while True:
        database: Session = SessionLocal()
        try:
            await _process_cycle(database, datetime.now(UTC))
        except Exception:
            database.rollback()
            log.error("agent-call scheduler iteration failed")
        finally:
            database.close()

        await asyncio.sleep(10)


# ---------------------------------------------------------------------------
# DESIGN NOTES (SCALE-03, dependent slice) — PostgreSQL leasing + dead-letter.
# Design only. No migration is created by this change. See
# ``tests/workers/test_leasing_deadletter_BLOCKED.py`` for the skipped proofs
# this design is meant to satisfy once unblocked.
# ---------------------------------------------------------------------------
#
# Why this is design-only, not implemented:
#
# ``FOR UPDATE SKIP LOCKED`` leasing exists to let *multiple concurrent
# scheduler instances* partition a shared backlog without racing on the same
# rows. Today there is exactly one process running this loop: PR #724
# (SCALE-02, "feat(scale-02): deep /ready readiness + worker supervision
# (migration-free slice)", commit 13463521) adds ``WorkerSupervisor`` and a
# single-process ``LeaderGuard`` but its own commit message states it
# "does not touch durable per-row leases" and explicitly defers "compose
# worker-service extraction; 2-worker real-PG no-duplicate-work evidence" to a
# follow-up. #724 itself is an unmerged Draft PR (not an ancestor of origin/main
# as of this slice). Until a follow-up on top of #724 actually runs more than
# one concurrent scheduler instance, there is no concurrent claimant for
# ``SKIP LOCKED`` to protect against on real PostgreSQL — the existing
# single-row conditional UPDATE (``claim_agent_call_task`` /
# ``transition_agent_call_task_status`` in ``app.learning.call_safety``) already
# gives correct, race-free exactly-once claiming for the current single-leader
# topology. Adding a row lock and a migration now would ship an unlockable code
# path with no real multi-instance scenario to prove it against — exactly the
# "simulate leasing with mocks and call it complete" trap this slice is scoped
# to avoid.
#
# Exact prerequisite: PR #724 (SCALE-02 worker lifecycle) merging to main AND
# its deferred follow-up ("compose worker-service extraction") landing, so this
# scheduler can actually run as 2+ concurrent instances against one database.
#
# Next free migration number (verified against
# ``services/gateway/alembic/versions`` on the merged base, highest existing
# revision 0116_verify_loop_step): **0117**. Not created here.
#
# What 0117 (or whichever number is next when #724 lands) would need to add to
# ``agent_call_tasks`` (see ``app/db/learning_models.py::AgentCallTask``) —
# today it has only ``status`` (unconstrained ``String``, no enum — same
# convention as ``agent_runs.status``) and ``claimed_at``:
#
# * ``attempts`` (``Integer``, server_default ``0``) — incremented once per
#   failed dispatch/reconciliation attempt. Nothing today counts retries; a
#   task that keeps landing in ``dispatch_unknown`` currently cycles through
#   reconciliation indefinitely with no ceiling. This column is the missing
#   piece for a poison-work ceiling.
# * ``lease_owner`` (``String``, nullable) — an opaque worker/instance
#   identity (e.g. a UUID minted per process at startup), so an expired lease
#   can be attributed to a specific dead instance in logs/metrics without
#   naming a user or tenant (keeps the existing PII-free label discipline in
#   ``scheduler_metrics.py``).
# * ``lease_expires_at`` (``DateTime(timezone=True)``, nullable) — replaces the
#   current ad-hoc ``claimed_at`` + fixed 5-minute ``is_agent_call_claim_expired``
#   window (in ``app.learning.call_safety``) with an explicit, per-claim
#   expiry so the lease duration can vary by dispatch type without a code
#   change.
#
# Claim query would become (conceptually — NOT implemented):
#
#     SELECT * FROM agent_call_tasks
#     WHERE <_eligible_predicate()> AND (lease_expires_at IS NULL OR lease_expires_at < now())
#     ORDER BY created_at ASC, id ASC
#     LIMIT <_scan_batch_limit()>
#     FOR UPDATE SKIP LOCKED
#
# — i.e. the same bounded, deterministically-ordered scan this slice already
# ships (see ``_process_cycle`` above), with ``FOR UPDATE SKIP LOCKED`` added
# so N concurrent instances each get a disjoint slice of the backlog instead of
# all N racing the same top-``_scan_batch_limit()`` rows through the
# conditional UPDATE (correct today, but wasteful and unfair under concurrency
# — every loser still paid for the SELECT). The row lock would be held only for
# the duration of setting ``lease_owner``/``lease_expires_at`` in the same
# transaction, then released; the actual dispatch stays off-transaction exactly
# as it is today (offloaded to the executor, see BN-05 above).
#
# Poison-work / dead-letter: once ``attempts`` on a row exceeds a configurable
# ceiling (same pattern as ``_SCAN_BATCH_LIMIT_ENV`` —
# ``resolve_int_required`` with an env-tunable, fail-safe-to-default ceiling),
# the row transitions to a new terminal status ``"dead_letter"`` instead of
# re-entering the reconcilable set. Because ``status`` is already an
# unconstrained ``String`` column, adding the new *value* needs no migration —
# only the ``attempts`` counter that decides when to use it does. A
# dead-lettered row must be excluded from ``_eligible_predicate()`` (it is
# terminal, like the existing ``TERMINAL_STATUSES``) but remain queryable by
# tenant/operator tooling for manual triage — mirroring how
# ``TERMINAL_STATUSES``/``RECOVERY_STATUSES`` are already partitioned above.
