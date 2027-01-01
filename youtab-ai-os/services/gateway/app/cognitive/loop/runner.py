"""Phase 6.4.2 — :class:`LoopRunner` production driver.

Composes the 9 :class:`LoopStepInterceptor` instances into a single
iteration with:

* per-iteration audit emission (started / completed / escalated /
  stalled) via :mod:`app.cognitive.loop._driver`;
* per-step transition audit emission (RUNNING entry + final status);
* bounded-execution enforcement
  (:data:`~app.cognitive.loop.limits.MAX_LOOP_STEPS_PER_ITERATION` +
  :data:`~app.cognitive.loop.limits.MAX_LOOP_ITERATION_WALL_CLOCK_SECONDS`);
* decision aggregation (COMPLETE / ESCALATE / STALL) based on step
  outcomes — never raises :class:`LoopLimitExceeded` at the API
  boundary; budget exhaustion becomes ``LoopIterationResult(STALL)``.

**Step bodies are NOT implemented here.** The 9 ``Default*Step``
classes in :mod:`app.cognitive.loop.protocols` still raise
:class:`NotImplementedYet` for the phases that fill them
(``reason`` + ``plan`` in 6.4.3; ``act`` + ``observe`` in 6.4.4;
``update_memory`` + ``reflect`` + ``next_step`` in 6.4.5). Tests
inject mock interceptors via the constructor kwargs.

**Composition discipline (ADR 0010):** the runner does NOT call
``model_router`` directly. The reason+plan steps own that routing
decision when they land in 6.4.3.

**Approval-gate placement (PHASE_06_4_DESIGN.md §8):** when any
step returns status ``AWAITING_APPROVAL``, the runner short-circuits
+ returns ``LoopIterationResult(decision=ESCALATE)``. The
checkpoint-write that Phase 6.7 consumes is wired in 6.4.4 — for
6.4.2 the escalation is emitted, the checkpoint is not yet
persisted.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from app.cognitive.loop._checkpoint import (
    load_latest_checkpoint,
    write_interrupt_checkpoint,
)
from app.cognitive.loop._driver import (
    emit_iteration_completed,
    emit_iteration_continued,
    emit_iteration_escalated,
    emit_iteration_stalled,
    emit_iteration_started,
    emit_step_transition,
    recover_goal_summary,
)
from app.cognitive.loop.limits import (
    MAX_LOOP_ITERATION_WALL_CLOCK_SECONDS,
    MAX_LOOP_STEPS_PER_ITERATION,
)
from app.cognitive.loop.models import (
    ALL_LOOP_STEPS,
    LoopIterationDecision,
    LoopIterationResult,
    LoopStepName,
    LoopStepResult,
    LoopStepStatus,
)
from app.cognitive.protocols.errors import NotImplementedYet

if TYPE_CHECKING:
    from app.cognitive.loop.models import LoopCheckpoint, LoopContext
    from app.cognitive.protocols.tenant_scope import TenantScope
    from sqlalchemy.orm import Session


def _completed_step_names(
    step_results: list[LoopStepResult],
) -> tuple[LoopStepName, ...]:
    """Steps whose work does not need doing again, in order.

    SUCCEEDED and SKIPPED only. A FAILED step is not completed — a resume
    must re-run it, not step over the thing that broke — and neither is
    AWAITING_APPROVAL, which is the approval path's business.
    """
    done = (LoopStepStatus.SUCCEEDED, LoopStepStatus.SKIPPED)
    return tuple(r.step for r in step_results if r.status in done)


_STEP_ATTR: dict[LoopStepName, str] = {
    LoopStepName.PREPARE_CONTEXT: "_prepare_context",
    LoopStepName.RETRIEVE: "_retrieve",
    LoopStepName.REASON: "_reason",
    LoopStepName.PLAN: "_plan",
    LoopStepName.ACT: "_act",
    LoopStepName.OBSERVE: "_observe",
    LoopStepName.VERIFY: "_verify",
    LoopStepName.UPDATE_MEMORY: "_update_memory",
    LoopStepName.REFLECT: "_reflect",
    LoopStepName.NEXT_STEP: "_next_step",
}


class LoopRunner:
    """9-step cognitive-loop driver.

    Constructor takes 9 optional interceptor kwargs (one per step).
    For 6.4.2 the production wiring path resolves each slot from
    the kwarg if present; tests inject mock interceptors directly
    to exercise the driver semantics without needing real LLM /
    memory plumbing.

    Phase 6.4.5 wires the ``Default*Step`` fallbacks so callers can
    instantiate ``LoopRunner()`` with no kwargs and get a working
    loop; for now the kwargs are required (callers without kwargs
    will hit :class:`NotImplementedYet` on the first unimplemented
    step).
    """

    def __init__(
        self,
        prepare_context: object | None = None,
        retrieve: object | None = None,
        reason: object | None = None,
        plan: object | None = None,
        act: object | None = None,
        observe: object | None = None,
        verify: object | None = None,
        update_memory: object | None = None,
        reflect: object | None = None,
        next_step: object | None = None,
        session_factory: Callable[[], Session] | None = None,
    ) -> None:
        self._prepare_context = prepare_context
        self._retrieve = retrieve
        self._reason = reason
        self._plan = plan
        self._act = act
        self._observe = observe
        self._verify = verify
        self._update_memory = update_memory
        self._reflect = reflect
        self._next_step = next_step
        self._session_factory = session_factory

    # -----------------------------------------------------------------
    # Public API.
    # -----------------------------------------------------------------

    def iterate(
        self,
        ctx: LoopContext,
        scope: TenantScope,
        *,
        already_completed: tuple[LoopStepName, ...] = (),
    ) -> LoopIterationResult:
        """Drive a single iteration of the 9-step loop.

        Returns a :class:`LoopIterationResult` with one of three
        decisions: ``COMPLETE`` (all 9 steps succeeded), ``ESCALATE``
        (any step returned ``AWAITING_APPROVAL``), or ``STALL`` (any
        step returned ``FAILED`` / budget exceeded / unhandled
        exception in driver setup).

        Never raises :class:`LoopLimitExceeded` at the API boundary;
        budget exhaustion is captured + emitted via the stalled
        audit kind. :class:`NotImplementedYet` from step interceptors
        DOES propagate — it is a programming-completeness signal
        for the chained 6.4.3 / 6.4.4 / 6.4.5 commits, not a
        runtime stall.

        ``already_completed`` names steps a previous attempt at this
        iteration finished. They are recorded SKIPPED and their
        interceptors are not called, which is what makes a resume a
        continuation rather than a restart. :meth:`resume_from_checkpoint`
        fills it from the persisted checkpoint; direct callers leave it
        empty and get the unchanged from-scratch behaviour.
        """
        from app.db.database import SessionLocal

        started = time.monotonic()
        iteration_id = ctx.iteration_id
        step_results: list[LoopStepResult] = []

        with SessionLocal() as db:
            # commit=True: this row carries the goal, and a resume reads it
            # back. Deferring it to the exit commit would mean an iteration
            # killed mid-flight left no record of what it was doing.
            emit_iteration_started(
                db,
                scope=scope,
                iteration_id=iteration_id,
                goal_summary=ctx.goal_summary,
                commit=True,
            )

            decision, summary = self._drive_steps(
                db=db,
                ctx=ctx,
                scope=scope,
                started=started,
                step_results=step_results,
                already_completed=frozenset(already_completed),
            )

            elapsed = time.monotonic() - started
            self._emit_exit_audit(
                db=db,
                scope=scope,
                iteration_id=iteration_id,
                decision=decision,
                step_count=len(step_results),
                wall_clock_seconds=elapsed,
                summary=summary,
            )

            db.commit()

        return LoopIterationResult(
            iteration_id=iteration_id,
            decision=decision,
            step_results=tuple(step_results),
            summary=summary,
        )

    def resume_from_checkpoint(
        self,
        checkpoint: LoopCheckpoint,
        scope: TenantScope,
    ) -> LoopIterationResult:
        """Phase 6.4.5 — resume an interrupted iteration from a
        captured ``loop_checkpoint`` row.

        The legacy public shape accepts a caller-created model, but that model
        is never authority.  This boundary resolves the checkpoint and its
        terminal decision from server storage and validates the exact tenant,
        actor, digest, policy and expiry binding.

        Legacy checkpoints do not persist the original action payload,
        principal run/attempt or a canonical effect-intent reference.  Even an
        approved row therefore cannot safely reconstruct execution.  A valid
        legacy approval is reported as an explicit STALL until the canonical
        admission/dispatch path supplies those facts; it must never re-run all
        steps from caller metadata and manufacture completion.
        """
        from app.cognitive.loop.models import LoopIterationDecision, LoopIterationResult
        from app.db.cognitive_loop_models import ApprovalDecisionRow, LoopCheckpointRow
        from app.db.database import SessionLocal
        from sqlalchemy.exc import SQLAlchemyError

        refused_iteration = "resume-refused"
        factory = self._session_factory or SessionLocal
        try:
            with factory() as db:
                persisted = (
                    db.query(LoopCheckpointRow)
                    .filter(
                        LoopCheckpointRow.checkpoint_id == checkpoint.checkpoint_id,
                        LoopCheckpointRow.tenant_id == scope.tenant_id,
                    )
                    .one_or_none()
                )
                if persisted is None:
                    summary = "checkpoint_resume_not_found_or_cross_tenant"
                else:
                    refused_iteration = persisted.iteration_id
                    decisions = (
                        db.query(ApprovalDecisionRow)
                        .filter(
                            ApprovalDecisionRow.checkpoint_id == persisted.checkpoint_id,
                            ApprovalDecisionRow.tenant_id == persisted.tenant_id,
                        )
                        .all()
                    )
                    approved = [row for row in decisions if row.decision == "approved"]
                    now = datetime.now(UTC)
                    captured_at = persisted.captured_at
                    if captured_at.tzinfo is None:
                        captured_at = captured_at.replace(tzinfo=UTC)
                    deadline = (
                        captured_at + timedelta(hours=persisted.approval_timeout_hours)
                        if persisted.approval_timeout_hours is not None
                        else None
                    )
                    timed_out = bool(deadline is not None and now > deadline)
                    approved_at = approved[0].decided_at if approved else None
                    if approved_at is not None and approved_at.tzinfo is None:
                        approved_at = approved_at.replace(tzinfo=UTC)
                    approval_was_timely = bool(
                        approved_at is not None
                        and approved_at <= (deadline or approved_at)
                        and approved_at <= now
                    )
                    exact_binding = bool(
                        not persisted.awaiting_approval
                        and persisted.actor_user_id
                        and persisted.effect_digest
                        and persisted.policy_epoch
                        and persisted.policy_epoch != "legacy-unversioned"
                        and len(decisions) == 1
                        and len(approved) == 1
                        and approved[0].effect_digest == persisted.effect_digest
                        and approved[0].policy_epoch == persisted.policy_epoch
                        and approved[0].decided_by_role_id
                        and approved[0].decided_by_user_id
                        and approved[0].decided_by_user_id != persisted.actor_user_id
                        and approval_was_timely
                        and not timed_out
                    )
                    summary = (
                        "legacy_checkpoint_resume_payload_unavailable"
                        if exact_binding
                        else "checkpoint_resume_authority_refused"
                    )
        except SQLAlchemyError:
            summary = "checkpoint_resume_authority_unavailable"

        return LoopIterationResult(
            iteration_id=refused_iteration,
            decision=LoopIterationDecision.STALL,
            summary=summary,
        )

    def _resume_interrupt_from_checkpoint(
        self,
        checkpoint: LoopCheckpoint,
        scope: TenantScope,
    ) -> LoopIterationResult:
        """Phase 6.4.5 — resume an interrupted iteration from a
        captured ``loop_checkpoint`` row.

        Reads the checkpoint metadata (current_step + completed_steps),
        reconstructs a minimal :class:`LoopContext` from the
        checkpoint's tenant_id + iteration_id, and re-invokes
        :meth:`iterate` to run remaining steps.

        **Tenancy ironclad** (OWASP A01): the checkpoint's
        ``tenant_id`` MUST match ``scope.tenant_id`` — if not, the
        resume is refused with a STALL result. No cross-tenant
        replay possible.

        **Approval-decision callback** (Phase 6.7): the approval
        workflow polls ``loop_checkpoint WHERE awaiting_approval=TRUE``
        and, on operator decision (approve / reject), calls
        :meth:`resume_from_checkpoint` with the same checkpoint to
        continue execution OR :meth:`iterate` with a new context to
        abandon. Phase 6.7 wires that callback; 6.4.5 ships the
        entry point.

        **Continuation, not restart.** ``completed_steps`` used to be read
        and thrown away: the resumed iteration re-ran all nine steps. That
        made resumption worthless on the path that needs it most — an
        iteration interrupted by the wall-clock on step 9 would redo steps
        1-8 and hit the same wall-clock again, so it could never finish. The
        completed steps are now passed to :meth:`iterate` as
        ``already_completed`` and recorded SKIPPED without executing.

        **The goal comes back too.** There is no ``goal_summary`` column on
        ``loop_checkpoint``, but :func:`~app.cognitive.loop._driver.emit_iteration_started`
        persists the goal in the iteration's audit row, so
        :func:`~app.cognitive.loop._driver.recover_goal_summary` reads it from
        there. The ``resumed_from_checkpoint:<id>`` prefix is kept ahead of it
        so the reconstructed context still says plainly that it is a
        resumption; when the goal cannot be recovered the prefix stands alone,
        exactly as before.
        """
        from app.cognitive.loop.models import (
            LoopContext,
            LoopIterationDecision,
            LoopIterationResult,
        )

        if checkpoint.tenant_id != scope.tenant_id:
            return LoopIterationResult(
                iteration_id=checkpoint.iteration_id,
                decision=LoopIterationDecision.STALL,
                summary="cross_tenant_resume_refused",
            )

        goal = f"resumed_from_checkpoint:{checkpoint.checkpoint_id}"
        recovered = recover_goal_summary(
            tenant_id=scope.tenant_id,
            actor=scope.user_id or "system",
            iteration_id=checkpoint.iteration_id,
        )
        if recovered:
            # LoopContext.goal_summary is max_length=2048; keep the prefix
            # and truncate the recovered goal rather than raising on a goal
            # that was already at the limit when it was written.
            goal = f"{goal}:{recovered}"[:2048]

        ctx = LoopContext(
            iteration_id=checkpoint.iteration_id,
            tenant_id=scope.tenant_id,
            goal_summary=goal,
        )
        return self.iterate(
            ctx,
            scope,
            already_completed=tuple(checkpoint.completed_steps),
        )

    def resume_iteration(
        self,
        *,
        iteration_id: str,
        scope: TenantScope,
    ) -> LoopIterationResult:
        """Resume an interrupted iteration given only its id.

        The entry point a queue worker or an operator actually has: after a
        crash nobody is holding the :class:`LoopCheckpoint` object, only the
        iteration_id from a log line or an audit row. Loads the newest
        checkpoint for ``(scope.tenant_id, iteration_id)`` and hands it to
        :meth:`resume_from_checkpoint`.

        A STALL summary of ``no_checkpoint_to_resume`` means there is nothing
        persisted for that iteration under this tenant — which, before the
        interrupt checkpoint existed, was the answer for every interrupted
        iteration there had ever been.
        """
        from app.cognitive.loop.models import (
            LoopCheckpoint,
            LoopIterationDecision,
            LoopIterationResult,
        )

        row = load_latest_checkpoint(
            tenant_id=scope.tenant_id,
            iteration_id=iteration_id,
        )
        if row is None:
            return LoopIterationResult(
                iteration_id=iteration_id,
                decision=LoopIterationDecision.STALL,
                summary="no_checkpoint_to_resume",
            )
        return self._resume_interrupt_from_checkpoint(
            LoopCheckpoint(
                checkpoint_id=row.checkpoint_id,
                iteration_id=row.iteration_id,
                tenant_id=row.tenant_id,
                completed_steps=tuple(LoopStepName(s) for s in (row.completed_steps or [])),
                current_step=LoopStepName(row.current_step),
                awaiting_approval=bool(row.awaiting_approval),
            ),
            scope,
        )

    # -----------------------------------------------------------------
    # Internal driver helpers.
    # -----------------------------------------------------------------

    # -----------------------------------------------------------------
    # Internal driver helpers.
    # -----------------------------------------------------------------

    def _drive_steps(
        self,
        *,
        db,
        ctx: LoopContext,
        scope: TenantScope,
        started: float,
        step_results: list[LoopStepResult],
        already_completed: frozenset[LoopStepName] = frozenset(),
    ) -> tuple[LoopIterationDecision, str]:
        """Run the 9 steps in canonical order; return (decision, summary).

        Each step: budget pre-check → RUNNING audit → execute →
        final-status audit → break-on-AWAITING_APPROVAL or FAILED.

        **Every STALL return writes an interrupt checkpoint first.** The
        wall-clock branch is why: ``MAX_LOOP_ITERATION_WALL_CLOCK_SECONDS``
        promises in its own docstring that "on exceed it captures a
        checkpoint", and it did not. An iteration that got through eight
        steps and hit the limit on the ninth threw all eight away. The
        checkpoint is written by
        :func:`~app.cognitive.loop._checkpoint.write_interrupt_checkpoint`,
        which commits in its own session — ``iterate`` commits once at exit,
        so a checkpoint added to that session would not survive an
        interruption that stopped the iteration from returning.

        The limits themselves are untouched. Whether the loop should be
        bounded at all is a separate question from whether hitting a bound
        should destroy the work; this fixes the second one.
        """
        for step in ALL_LOOP_STEPS:
            completed = _completed_step_names(step_results)

            # 1. Step-count budget.
            if len(step_results) >= MAX_LOOP_STEPS_PER_ITERATION:
                reason = "loop_steps_per_iteration_exceeded"
                checkpoint_id = write_interrupt_checkpoint(
                    scope=scope,
                    iteration_id=ctx.iteration_id,
                    current_step=step,
                    completed_steps=completed,
                    reason=reason,
                )
                emit_iteration_stalled(
                    db,
                    scope=scope,
                    iteration_id=ctx.iteration_id,
                    reason=reason,
                    exception_class="LoopStepsPerIterationExceeded",
                    extra={
                        "step_count": len(step_results),
                        "checkpoint_id": checkpoint_id,
                    },
                )
                return LoopIterationDecision.STALL, reason

            # 2. Wall-clock budget.
            elapsed = time.monotonic() - started
            if elapsed >= MAX_LOOP_ITERATION_WALL_CLOCK_SECONDS:
                reason = "loop_wall_clock_exceeded"
                checkpoint_id = write_interrupt_checkpoint(
                    scope=scope,
                    iteration_id=ctx.iteration_id,
                    current_step=step,
                    completed_steps=completed,
                    reason=reason,
                )
                emit_iteration_stalled(
                    db,
                    scope=scope,
                    iteration_id=ctx.iteration_id,
                    reason=reason,
                    exception_class="LoopWallClockExceeded",
                    extra={
                        "wall_clock_seconds": elapsed,
                        "checkpoint_id": checkpoint_id,
                    },
                )
                return LoopIterationDecision.STALL, reason

            # 2b. Already done by the attempt this one is resuming.
            #
            # Recorded, audited and counted like any other step — the step
            # simply is not executed, because its work is already persisted.
            # This is the difference between resuming and restarting: without
            # it, an iteration interrupted on step 9 redid steps 1-8 and could
            # exhaust the same wall-clock all over again, so a resume could
            # never make progress a fresh attempt could not.
            if step in already_completed:
                skipped = LoopStepResult(
                    iteration_id=ctx.iteration_id,
                    step=step,
                    status=LoopStepStatus.SKIPPED,
                    output_summary="resumed_from_checkpoint",
                    started_at=ctx.started_at,
                    completed_at=None,
                    metadata={"resumed": True},
                )
                step_results.append(skipped)
                emit_step_transition(
                    db,
                    scope=scope,
                    iteration_id=ctx.iteration_id,
                    step_name=step.value,
                    status=LoopStepStatus.SKIPPED.value,
                    output_summary="resumed_from_checkpoint",
                )
                continue

            # 3. Resolve interceptor.
            interceptor = getattr(self, _STEP_ATTR[step])
            # VERIFY is fail-closed: an unwired VERIFY slot defaults to the
            # production interceptor so completion can never bypass verification
            # simply because the caller omitted the verify kwarg.
            if interceptor is None and step == LoopStepName.VERIFY:
                from app.cognitive.loop.protocols import DefaultVerifyStep

                interceptor = DefaultVerifyStep()
            if interceptor is None:
                reason = "step_interceptor_missing"
                checkpoint_id = write_interrupt_checkpoint(
                    scope=scope,
                    iteration_id=ctx.iteration_id,
                    current_step=step,
                    completed_steps=completed,
                    reason=reason,
                )
                emit_iteration_stalled(
                    db,
                    scope=scope,
                    iteration_id=ctx.iteration_id,
                    reason=reason,
                    exception_class=None,
                    extra={
                        "step_name": step.value,
                        "checkpoint_id": checkpoint_id,
                    },
                )
                return LoopIterationDecision.STALL, reason

            # 4. Pre-step audit (RUNNING).
            emit_step_transition(
                db,
                scope=scope,
                iteration_id=ctx.iteration_id,
                step_name=step.value,
                status=LoopStepStatus.RUNNING.value,
            )

            # 5. Execute. NotImplementedYet propagates; other
            #    exceptions become FAILED step result.
            current_observe = next(
                (prior for prior in reversed(step_results) if prior.step == LoopStepName.OBSERVE),
                None,
            )
            try:
                if step == LoopStepName.VERIFY:
                    # VERIFY derives its verifier signals from the trusted ACT
                    # evidence the runner admitted this iteration — never from
                    # caller-seeded goal_context. Pass the ACT step result (which
                    # carries the admission stamp + trusted-ACT bundle) explicitly.
                    act_result = next(
                        (
                            prior
                            for prior in reversed(step_results)
                            if prior.step == LoopStepName.ACT
                        ),
                        None,
                    )
                    execute_from_act = getattr(interceptor, "execute_from_act_evidence", None)
                    if callable(execute_from_act):
                        result = execute_from_act(ctx, scope, act_result)
                    else:
                        result = interceptor.execute(ctx, scope)
                elif step == LoopStepName.REFLECT:
                    execute_from_observation = getattr(
                        interceptor, "execute_from_observation", None
                    )
                    if current_observe is not None and callable(execute_from_observation):
                        result = execute_from_observation(ctx, scope, current_observe)
                    else:
                        result = interceptor.execute(ctx, scope)
                else:
                    result = interceptor.execute(ctx, scope)
            except NotImplementedYet:
                raise
            except Exception as exc:
                result = LoopStepResult(
                    iteration_id=ctx.iteration_id,
                    step=step,
                    status=LoopStepStatus.FAILED,
                    output_summary=f"step_exception: {type(exc).__name__}",
                    started_at=ctx.started_at,
                    completed_at=None,
                    metadata={"exception_class": type(exc).__name__},
                )

            if result.iteration_id != ctx.iteration_id or result.step != step:
                result = LoopStepResult(
                    iteration_id=ctx.iteration_id,
                    step=step,
                    status=LoopStepStatus.FAILED,
                    output_summary="step_failed: stale_or_substituted_result",
                    rationale="interceptor result identity does not match the active transition",
                    started_at=result.started_at,
                    completed_at=result.completed_at,
                    metadata={"failure_reason": "step_result_identity_mismatch"},
                )

            if step == LoopStepName.ACT and result.status in {
                LoopStepStatus.SUCCEEDED,
                LoopStepStatus.SKIPPED,
                LoopStepStatus.PENDING,
                LoopStepStatus.RUNNING,
            }:
                # Two-path admission at the aggregation boundary. Path 1: a fully
                # validated, receipt-bearing, durably-bound trusted-ACT bundle is
                # admitted (the decision is re-made here over evidence, never over
                # a caller-supplied boolean). Path 2 (default, fail-closed): the
                # legacy quarantine — a caller-supplied SUCCEEDED/SKIPPED cannot
                # prove success or no-effect.
                from app.cognitive.loop.wp11_act_admission import evaluate_act_admission

                # Bind admission to THIS iteration so a verbatim cross-run replay
                # of a valid, durably-backed bundle cannot be admitted here.
                admission = evaluate_act_admission(
                    db, result.metadata, expected_iteration_id=ctx.iteration_id
                )
                if admission.admitted:
                    admitted_meta = dict(result.metadata)
                    admitted_meta["wp11_act_admission"] = "trusted"
                    admitted_meta["wp11_receipt_digests"] = list(admission.receipt_digests)
                    result = LoopStepResult(
                        iteration_id=ctx.iteration_id,
                        step=LoopStepName.ACT,
                        status=result.status,
                        output_summary="act_admitted: wp11_trusted_effect_verified",
                        rationale=(
                            "trusted WP-11 ACT admitted: validated evidence bundle bound to "
                            "durable dispatch + independent postcondition receipts"
                        ),
                        started_at=result.started_at,
                        completed_at=result.completed_at,
                        metadata=admitted_meta,
                    )
                    emit_step_transition(
                        db,
                        scope=scope,
                        iteration_id=ctx.iteration_id,
                        step_name=LoopStepName.ACT.value,
                        status=LoopStepStatus.SUCCEEDED.value,
                        output_summary="act_admitted: wp11_trusted_effect_verified",
                    )
                else:
                    claimed_status = result.status.value
                    reason_status = (
                        "success" if result.status == LoopStepStatus.SUCCEEDED else claimed_status
                    )
                    result = LoopStepResult(
                        iteration_id=ctx.iteration_id,
                        step=LoopStepName.ACT,
                        status=LoopStepStatus.FAILED,
                        output_summary=f"act_failed: legacy_{claimed_status}_quarantined",
                        rationale=(
                            f"legacy ACT {claimed_status} cannot prove success or no-effect; "
                            "canonical WP-11 admission and separately authorized "
                            "dispatch/verification or no-effect classification are required"
                        ),
                        started_at=result.started_at,
                        completed_at=result.completed_at,
                        metadata={
                            "failure_reason": f"legacy_act_{reason_status}_quarantined",
                            "wp11_act_admission": admission.reason,
                        },
                    )

            if step == LoopStepName.OBSERVE and result.status == LoopStepStatus.SUCCEEDED:
                observed = result.metadata.get("observed_outcome")
                if isinstance(observed, dict) and bool(observed.get("succeeded")):
                    result = LoopStepResult(
                        iteration_id=ctx.iteration_id,
                        step=LoopStepName.OBSERVE,
                        status=LoopStepStatus.FAILED,
                        output_summary="observe_failed: legacy_positive_outcome_quarantined",
                        rationale=(
                            "legacy Observe cannot establish current effect success for learning"
                        ),
                        started_at=result.started_at,
                        completed_at=result.completed_at,
                        metadata={"failure_reason": "legacy_positive_observation_quarantined"},
                    )

            if step == LoopStepName.REFLECT and result.status == LoopStepStatus.SUCCEEDED:
                reflection = result.metadata.get("reflection_row_intent")
                expected_observed = (
                    current_observe.metadata.get("observed_outcome")
                    if current_observe is not None
                    else None
                )
                reflected_observed = (
                    reflection.get("metadata", {}).get("observed_outcome")
                    if isinstance(reflection, dict) and isinstance(reflection.get("metadata"), dict)
                    else None
                )
                reflection_is_current_negative = (
                    isinstance(expected_observed, dict)
                    and not bool(expected_observed.get("succeeded"))
                    and isinstance(reflection, dict)
                    and reflection.get("outcome") == "failed"
                    and not bool(reflection.get("would_repeat"))
                    and reflected_observed == expected_observed
                )
                if not reflection_is_current_negative:
                    result = LoopStepResult(
                        iteration_id=ctx.iteration_id,
                        step=LoopStepName.REFLECT,
                        status=LoopStepStatus.FAILED,
                        output_summary="reflect_failed: current_observation_unverified",
                        rationale=(
                            "legacy reflection must exactly bind a failed learning intent "
                            "to the current runner-produced Observe result"
                        ),
                        started_at=result.started_at,
                        completed_at=result.completed_at,
                        metadata={
                            "failure_reason": ("legacy_reflection_not_bound_to_current_observe")
                        },
                    )

            step_results.append(result)

            # 6. Final-status audit.
            emit_step_transition(
                db,
                scope=scope,
                iteration_id=ctx.iteration_id,
                step_name=step.value,
                status=result.status.value,
                output_summary=result.output_summary,
            )

            # 7. Decision short-circuits.
            if result.status == LoopStepStatus.AWAITING_APPROVAL:
                return LoopIterationDecision.ESCALATE, "step_awaiting_approval"
            if result.status == LoopStepStatus.FAILED:
                # Emit the exit-side stall audit before returning, mirroring
                # the budget / wall-clock / missing-interceptor STALL paths
                # above. exception_class is sourced from the caught-exception
                # metadata at line ~321 when applicable; explicit FAILED
                # returns from a step interceptor leave it None.
                reason = "step_failed"
                exc_class = None
                if result.metadata:
                    exc_class = result.metadata.get("exception_class")
                checkpoint_id = write_interrupt_checkpoint(
                    scope=scope,
                    iteration_id=ctx.iteration_id,
                    current_step=step,
                    # The failing step is excluded from completed_steps by
                    # _completed_step_names, so a resume re-runs it rather
                    # than skipping past the thing that broke.
                    completed_steps=_completed_step_names(step_results),
                    reason=reason,
                )
                emit_iteration_stalled(
                    db,
                    scope=scope,
                    iteration_id=ctx.iteration_id,
                    reason=reason,
                    exception_class=exc_class,
                    extra={
                        "step_name": step.value,
                        "checkpoint_id": checkpoint_id,
                    },
                )
                return LoopIterationDecision.STALL, reason

        # 8. Governed VERIFY→completion transition. All steps SUCCEEDED, so the
        #    proposed decision is COMPLETE — but completion may not bypass the
        #    VERIFY verdict. Consult the durable verdict the VERIFY step recorded
        #    (via VerifyPhase→Verifier Mesh→ledger); a non-PASS verdict, or a
        #    PASS marker not backed by a persisted verdict row, blocks completion.
        return self._gate_completion(db=db, ctx=ctx, scope=scope, step_results=step_results)

    def _gate_completion(
        self,
        *,
        db: Session,
        ctx: LoopContext,
        scope: TenantScope,
        step_results: list[LoopStepResult],
    ) -> tuple[LoopIterationDecision, str]:
        """Downgrade a proposed COMPLETE per the VERIFY verdict (governed transition).

        This is the runner's single consultation of the VERIFY completion gate
        (:func:`app.cognitive.loop.verify_phase.gate_completion_from_marker`). It
        also fail-closed binds a permitted PASS to a durable
        ``cognitive_verifier_verdict`` row, so a forged ``may_complete`` marker
        that no ``VerifyPhase`` ever persisted cannot complete the loop.
        """
        from app.cognitive.loop.steps.verify import VERIFY_MARKER_KEY
        from app.cognitive.loop.verify_phase import (
            gate_completion_from_marker,
            marker_requires_durable_verdict,
        )
        from app.cognitive.loop.wp11_verify_signals import act_effect_reached

        # ``evidence_required`` is derived from the ACT step OUTCOME the runner
        # produced — never from a marker a step supplied. A run that reached a
        # completed (trusted) ACT effect is evidence-gated: "verification not
        # exercised" (a missing marker, or required=False) can never complete it.
        act_result = next((r for r in reversed(step_results) if r.step == LoopStepName.ACT), None)
        evidence_required = act_effect_reached(act_result)

        verify_result = next(
            (r for r in reversed(step_results) if r.step == LoopStepName.VERIFY), None
        )
        marker = None
        if verify_result is not None and isinstance(verify_result.metadata, dict):
            candidate = verify_result.metadata.get(VERIFY_MARKER_KEY)
            if isinstance(candidate, dict):
                marker = candidate

        gated = gate_completion_from_marker(
            LoopIterationDecision.COMPLETE, marker, evidence_required=evidence_required
        )
        if gated.decision is not LoopIterationDecision.COMPLETE:
            return self._continue_iteration(
                db=db,
                ctx=ctx,
                scope=scope,
                step_results=step_results,
                reason=f"verify_gate:{gated.reason}",
                marker=marker,
            )

        # Durable binding: a permitted PASS marker must correspond to a persisted,
        # content-addressed verdict that (a) is an actual PASS and (b) belongs to
        # THIS run. Confirming only existence-by-id would let a forged marker cite
        # any existing verdict_id — a FAIL/UNCERTAIN row's id (VerifyPhase persists
        # every verdict), or a PASS from a different run in the same tenant (which
        # matters acutely under a shared tenant like ``_public``). Binding the
        # verdict value and run_id closes both.
        required_verdict_id = marker_requires_durable_verdict(marker)
        if required_verdict_id is not None:
            from app.db.verifier_models import VerifierVerdictRow
            from sqlalchemy import select

            persisted = db.execute(
                select(VerifierVerdictRow.verdict_id).where(
                    VerifierVerdictRow.tenant_id == scope.tenant_id,
                    VerifierVerdictRow.verdict_id == required_verdict_id,
                    VerifierVerdictRow.verdict == "pass",
                    VerifierVerdictRow.run_id == ctx.iteration_id,
                )
            ).first()
            if persisted is None:
                return self._continue_iteration(
                    db=db,
                    ctx=ctx,
                    scope=scope,
                    step_results=step_results,
                    reason="verify_gate:completion_pass_not_backed_by_durable_pass_verdict_for_run",
                    marker=marker,
                )

        return LoopIterationDecision.COMPLETE, "all_steps_succeeded"

    def _continue_iteration(
        self,
        *,
        db: Session,
        ctx: LoopContext,
        scope: TenantScope,
        step_results: list[LoopStepResult],
        reason: str,
        marker: dict | None,
    ) -> tuple[LoopIterationDecision, str]:
        """Governed VERIFY→CONTINUE lifecycle (WP-11).

        A CONTINUE means every step SUCCEEDED but VERIFY withheld completion. This
        must be durable, resumable and observable — never a silent success or an
        unobservable stall:

        * a resumable ``loop_checkpoint`` is written at ``current_step='verify'``
          with the steps *before* VERIFY marked done, so a resume re-runs VERIFY
          (idempotent, content-addressed verdict) and NEVER re-applies the already
          durable ACT effect (crash-safe, non-idempotent effect protected);
        * an append-only ``cognitive_loop_iteration_continued`` audit records the
          reason and the bound verdict/marker identity (no payloads);
        * stale workers are fenced from overwriting the iteration by VerifyPhase's
          lease/fence generation (the durable verdict a resume reconstructs).
        """
        verify_idx = ALL_LOOP_STEPS.index(LoopStepName.VERIFY)
        steps_before_verify = set(ALL_LOOP_STEPS[:verify_idx])
        completed = tuple(
            r.step
            for r in step_results
            if r.status in (LoopStepStatus.SUCCEEDED, LoopStepStatus.SKIPPED)
            and r.step in steps_before_verify
        )
        checkpoint_id = write_interrupt_checkpoint(
            scope=scope,
            iteration_id=ctx.iteration_id,
            current_step=LoopStepName.VERIFY,
            completed_steps=completed,
            reason=reason,
        )
        verdict_id = marker.get("verdict_id") if isinstance(marker, dict) else None
        verify_verdict = marker.get("verdict") if isinstance(marker, dict) else None
        emit_iteration_continued(
            db,
            scope=scope,
            iteration_id=ctx.iteration_id,
            reason=reason,
            checkpoint_id=checkpoint_id,
            verdict_id=verdict_id,
            verify_verdict=verify_verdict,
            resumable=checkpoint_id is not None,
        )
        return LoopIterationDecision.CONTINUE, reason

    def _emit_exit_audit(
        self,
        *,
        db,
        scope: TenantScope,
        iteration_id: str,
        decision: LoopIterationDecision,
        step_count: int,
        wall_clock_seconds: float,
        summary: str,
    ) -> None:
        """Emit the correct exit-side audit kind for the iteration's
        final decision.

        STALL exit-side audits are emitted INSIDE :meth:`_drive_steps`
        at the point of detection so the exception_class field can
        carry the precise stall reason. CONTINUE exit-side audits are
        emitted inside :meth:`_continue_iteration` (with the resumable
        checkpoint id + bound verdict identity). The COMPLETE / ESCALATE
        paths emit here.
        """
        if decision == LoopIterationDecision.COMPLETE:
            emit_iteration_completed(
                db,
                scope=scope,
                iteration_id=iteration_id,
                step_count=step_count,
                wall_clock_seconds=wall_clock_seconds,
                summary=summary,
            )
        elif decision == LoopIterationDecision.ESCALATE:
            emit_iteration_escalated(
                db,
                scope=scope,
                iteration_id=iteration_id,
                reason=summary,
                checkpoint_id=None,  # Phase 6.4.4 fills.
            )
        # decision == STALL: already emitted inside _drive_steps.


__all__ = ["LoopRunner"]
