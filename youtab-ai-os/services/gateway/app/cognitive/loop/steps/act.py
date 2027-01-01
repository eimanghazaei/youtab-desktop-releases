"""Phase 6.4.4 ★ — ActStepImpl production wiring.

Executes the single plan step produced by Phase 6.4.3's
:class:`PlanStepImpl` under :class:`ConstraintEnvelope` enforcement
via :class:`ConstraintAwareExecutor`.

**Approval-gate placement** (operator-locked PHASE_06_4_DESIGN.md §8,
Q2 default for 6.4.4): the step transitions to
:class:`LoopStepStatus.AWAITING_APPROVAL` if EITHER of the
following is true:

* ``ConstraintCheckResult.violations`` contains any entry with
  ``severity="violation"`` (overridable; no ``hard_block`` present).
* ``PlanStep.reversibility == IRREVERSIBLE`` (naturally
  approval-gated regardless of constraint check).

When ``AWAITING_APPROVAL`` is reached, the step writes one
``loop_checkpoint`` row via :func:`write_approval_checkpoint` AND
returns ``LoopStepResult(AWAITING_APPROVAL)``. The
:class:`LoopRunner` driver short-circuits to ``ESCALATE`` and emits
``cognitive_loop_iteration_escalated`` carrying the checkpoint_id.
Phase 6.7 approval workflow polls these checkpoints.

**Hard-block escalation:** when any violation has
``severity="hard_block"``, the step returns
``LoopStepResult(FAILED)`` — never overridable.

An executor return is only a claim.  ``succeeded=True`` becomes a successful
act step only after the immutable effect intent, applied dispatch receipt and
independent postcondition receipt have been resolved and canonical-hash checked
against this exact action, tenant, principal and policy epoch.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING

from app.cognitive.constraint_aware_execution.models import (
    ConstraintEnvelope,
    ExecutableAction,
)
from app.cognitive.loop.models import (
    FAIL_CLOSED_MARKER_KEY,
    FAIL_CLOSED_RESERVATION_PHASE_TOOL_ACL,
    FAIL_CLOSED_TRIGGER_TOOL_ACL_DENIED,
    FailClosedMarker,
    LoopStepName,
    LoopStepResult,
    LoopStepStatus,
    attach_fail_closed_marker,
)
from app.cognitive.planning.models import (
    Plan,
    PlanStep,
    StepReversibility,
)

if TYPE_CHECKING:
    from app.cognitive.constraint_aware_execution.protocols import (
        ConstraintAwareExecutor,
        ConstraintChecker,
    )
    from app.cognitive.loop.models import LoopContext
    from app.cognitive.protocols.tenant_scope import TenantScope


class ActStepImpl:
    """Production act-step interceptor.

    Constructor takes optional executor + checker; defaults to the
    Phase 6.4.4 pass-through implementations in
    :mod:`app.cognitive.constraint_aware_execution.protocols`.
    """

    step_name: str = "act"

    def __init__(
        self,
        *,
        executor: "ConstraintAwareExecutor | None" = None,
        checker: "ConstraintChecker | None" = None,
    ) -> None:
        if executor is None or checker is None:
            from app.cognitive.constraint_aware_execution.protocols import (
                DefaultConstraintAwareExecutor,
                DefaultConstraintChecker,
            )

            executor = executor or DefaultConstraintAwareExecutor()
            checker = checker or DefaultConstraintChecker()
        self._executor = executor
        self._checker = checker

    def execute(
        self,
        ctx: "LoopContext",
        scope: "TenantScope",
    ) -> LoopStepResult:
        from app.cognitive.constraint_aware_execution.models import (
            PlanOrActionRef,
        )

        started_at = datetime.now(timezone.utc)

        # ----------------------------------------------------------------
        # Tenancy ironclad: cross-check ctx tenant == scope tenant before
        # any DB mutation (OWASP A01 defence; matches timeline/writer.py).
        # ----------------------------------------------------------------
        if ctx.tenant_id != scope.tenant_id:
            return self._failed_result(
                ctx=ctx,
                started_at=started_at,
                reason="cross_tenant_blocked",
                rationale=(
                    f"ctx.tenant_id={ctx.tenant_id} != " f"scope.tenant_id={scope.tenant_id}"
                ),
            )

        # ----------------------------------------------------------------
        # Resolve plan + lone PlanStep from the 6.4.3 plan-step metadata
        # carried in ctx (the LoopRunner threads prior step_results into
        # ctx for the next step). v1 single-step plan: take steps[0].
        # ----------------------------------------------------------------
        plan_dict = self._read_plan_dict(ctx)
        if plan_dict is None:
            return self._failed_result(
                ctx=ctx,
                started_at=started_at,
                reason="plan_missing",
                rationale=(
                    "act-step found no plan in ctx metadata; " "plan-step must run before act-step"
                ),
            )

        try:
            plan = Plan.model_validate(plan_dict)
        except Exception as exc:  # noqa: BLE001
            return self._failed_result(
                ctx=ctx,
                started_at=started_at,
                reason="plan_invalid",
                rationale=f"plan deserialization failed: {type(exc).__name__}",
            )

        if plan.tenant_id != scope.tenant_id:
            return self._failed_result(
                ctx=ctx,
                started_at=started_at,
                reason="plan_tenant_mismatch",
                rationale="the durable plan tenant does not match authenticated scope",
            )

        if not plan.steps:
            return self._failed_result(
                ctx=ctx,
                started_at=started_at,
                reason="plan_empty",
                rationale="v1 act-step requires single-step plan with >=1 step",
            )

        plan_step = plan.steps[0]

        # ----------------------------------------------------------------
        # Phase 6.6.4 ★ — tool-call ACL enforcement.
        #
        # Structural refusal: when ctx.tool_context carries a resolved
        # role_id and the attempted plan_step.action_kind is NOT in the
        # role's tool_acl.allowed_tools (already filtered into the
        # tool_context.tools list by Phase 6.5.4 PrepareContextStepImpl),
        # the act-step returns FAILED with fail_closed_marker.trigger=
        # "tool_acl_denied" + emits cognitive_role_tool_not_in_acl_blocked.
        #
        # Dormant-by-flag preserved: empty tool_context (flag off, no
        # role resolved) → SKIP enforcement transparently. The check
        # only fires when the Phase 6.5 substrate has actually populated
        # the tool_context with a role_id.
        #
        # Per ADR 0013 (Agent permission engine) + ADR 0014 (Strict
        # accuracy + fail-closed honesty) + Operating Principle 11.
        # ----------------------------------------------------------------
        acl_block = self._check_tool_acl(
            ctx=ctx, plan_step=plan_step, scope=scope, started_at=started_at
        )
        if acl_block is not None:
            return acl_block

        # ----------------------------------------------------------------
        # Resolve envelope. v1 prefers ctx.constraint_envelope; falls
        # back to a minimal default tied to the iteration.
        # ----------------------------------------------------------------
        envelope = self._resolve_envelope(ctx=ctx, plan_step=plan_step)

        # ----------------------------------------------------------------
        # Build the ExecutableAction.
        # ----------------------------------------------------------------
        action = ExecutableAction(
            action_id=plan_step.step_id,
            tenant_id=scope.tenant_id,
            action_kind=plan_step.action_kind,
            payload={
                "plan_id": plan.plan_id,
                "iteration_id": ctx.iteration_id,
                "description": plan_step.description,
            },
        )

        # ----------------------------------------------------------------
        # 1) Run constraint check.
        # ----------------------------------------------------------------
        try:
            check_result = self._checker.check(
                PlanOrActionRef(
                    kind="action",
                    ref_id=action.action_id,
                    tenant_id=action.tenant_id,
                ),
                envelope,
                scope,
            )
        except Exception as exc:  # noqa: BLE001
            return self._failed_result(
                ctx=ctx,
                started_at=started_at,
                reason="checker_failed",
                rationale=f"{type(exc).__name__}: {exc}",
            )

        hard_blocks = [v for v in check_result.violations if v.severity == "hard_block"]
        if hard_blocks:
            return self._failed_result(
                ctx=ctx,
                started_at=started_at,
                reason="hard_block_violation",
                rationale=hard_blocks[0].rationale,
                metadata={
                    "violation_count": len(check_result.violations),
                    "hard_block_count": len(hard_blocks),
                    "plan_id": plan.plan_id,
                    "plan_step_id": plan_step.step_id,
                },
            )

        # ----------------------------------------------------------------
        # 2) Decide AWAITING_APPROVAL (Q2 default OR-logic).
        # ----------------------------------------------------------------
        has_overridable_violation = any(v.severity == "violation" for v in check_result.violations)
        is_irreversible = plan_step.reversibility == StepReversibility.IRREVERSIBLE

        if has_overridable_violation or is_irreversible:
            return self._awaiting_approval(
                ctx=ctx,
                scope=scope,
                started_at=started_at,
                plan=plan,
                plan_step=plan_step,
                envelope=envelope,
                check_result=check_result,
                has_overridable_violation=has_overridable_violation,
                is_irreversible=is_irreversible,
            )

        # ----------------------------------------------------------------
        # 3) All-clear: invoke the legacy executor, but quarantine every
        # success claim.  The executor and its database rows share one trust
        # domain, so neither can independently prove effect completion.
        # ----------------------------------------------------------------
        try:
            execution = self._executor.execute_with_envelope(action, envelope, scope)
        except Exception as exc:  # noqa: BLE001
            return self._failed_result(
                ctx=ctx,
                started_at=started_at,
                reason="executor_failed",
                rationale=f"{type(exc).__name__}: {exc}",
            )

        if not execution.succeeded:
            return self._failed_result(
                ctx=ctx,
                started_at=started_at,
                reason="execution_not_succeeded",
                rationale="executor returned a non-success result",
                metadata={"execution_result": execution.model_dump(mode="json")},
            )

        marker = FailClosedMarker(
            trigger="legacy_execution_success_quarantined",
            role_id=ctx.role_id,
            subject_id=action.action_id,
            reservation_phase="WP-11",
        )
        return self._failed_result(
            ctx=ctx,
            started_at=started_at,
            reason="legacy_execution_success_quarantined",
            rationale=(
                "legacy executor success is not independent proof of effect execution; "
                "canonical admission plus separately authorized dispatch and verification "
                "are required"
            ),
            metadata=attach_fail_closed_marker(
                {
                    "plan_id": plan.plan_id,
                    "plan_step_id": plan_step.step_id,
                    "action_kind": action.action_kind,
                    "envelope_id": envelope.envelope_id,
                    "execution_result": execution.model_dump(mode="json"),
                    "violations_observed": len(check_result.violations),
                },
                marker,
            ),
        )

    # -----------------------------------------------------------------
    # Helpers.
    # -----------------------------------------------------------------

    def _read_plan_dict(self, ctx: "LoopContext") -> dict | None:
        """Pull the plan dict that the 6.4.3 plan-step stashed in
        prior step metadata.

        The LoopRunner doesn't thread prior step_results into ctx
        explicitly — for 6.4.4 we look in ``ctx.goal_context`` (one
        of the 7 contextual dicts) which the prepare_context step
        (Phase 6.4.5) will populate from the plan-step result.

        For 6.4.4 testability, callers can pre-populate
        ``ctx.goal_context["plan"]`` directly.
        """
        plan_dict = ctx.goal_context.get("plan") if ctx.goal_context else None
        if isinstance(plan_dict, dict):
            return plan_dict
        return None

    def _resolve_envelope(
        self,
        *,
        ctx: "LoopContext",
        plan_step: PlanStep,
    ) -> ConstraintEnvelope:
        """Pick the most specific envelope available.

        Order of precedence:
        1. ``plan_step.constraint_envelope`` (per-step override).
        2. ``ctx.constraint_envelope`` (per-iteration envelope).
        3. Synthesized minimal envelope (empty constraints,
           traceable_to=iteration_id).
        """
        if plan_step.constraint_envelope is not None:
            return plan_step.constraint_envelope
        if ctx.constraint_envelope is not None:
            return ctx.constraint_envelope
        return ConstraintEnvelope(
            envelope_id=f"env-{ctx.iteration_id}",
            tenant_id=ctx.tenant_id,
            constraints=(),
            traceable_to=f"iteration:{ctx.iteration_id}",
        )

    def _awaiting_approval(
        self,
        *,
        ctx: "LoopContext",
        scope: "TenantScope",
        started_at: datetime,
        plan: Plan,
        plan_step: PlanStep,
        envelope: ConstraintEnvelope,
        check_result,
        has_overridable_violation: bool,
        is_irreversible: bool,
    ) -> LoopStepResult:
        """Write the loop_checkpoint row + return AWAITING_APPROVAL."""
        from app.cognitive.loop._checkpoint import write_approval_checkpoint
        from app.db.database import SessionLocal

        try:
            with SessionLocal() as db:
                checkpoint_id = write_approval_checkpoint(
                    db,
                    scope=scope,
                    iteration_id=ctx.iteration_id,
                    current_step=LoopStepName.ACT,
                    completed_steps=(
                        LoopStepName.PREPARE_CONTEXT,
                        LoopStepName.RETRIEVE,
                        LoopStepName.REASON,
                        LoopStepName.PLAN,
                    ),
                    approval_timeout_hours=envelope.approval_timeout_hours,
                    action=ExecutableAction(
                        action_id=plan_step.step_id,
                        tenant_id=scope.tenant_id,
                        action_kind=plan_step.action_kind,
                        payload={
                            "plan_id": plan.plan_id,
                            "iteration_id": ctx.iteration_id,
                            "description": plan_step.description,
                        },
                    ),
                    envelope=envelope,
                )
                db.commit()
        except Exception as exc:  # noqa: BLE001
            # Checkpoint write failure is a hard fault — without the
            # checkpoint Phase 6.7 has no resume anchor. Degrade to
            # FAILED so the driver emits STALLED (not ESCALATED).
            return self._failed_result(
                ctx=ctx,
                started_at=started_at,
                reason="checkpoint_write_failed",
                rationale=f"{type(exc).__name__}: {exc}",
            )

        approval_reason = (
            "overridable_violation"
            if has_overridable_violation and not is_irreversible
            else "irreversible_step"
            if is_irreversible and not has_overridable_violation
            else "overridable_violation_and_irreversible"
        )

        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=LoopStepName.ACT,
            status=LoopStepStatus.AWAITING_APPROVAL,
            output_summary=f"awaiting_approval: {approval_reason}",
            rationale=(
                f"violations={len(check_result.violations)} "
                f"reversibility={plan_step.reversibility.value}"
            ),
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
            metadata={
                "plan_id": plan.plan_id,
                "plan_step_id": plan_step.step_id,
                "envelope_id": envelope.envelope_id,
                "checkpoint_id": checkpoint_id,
                "approval_reason": approval_reason,
                "violations_count": len(check_result.violations),
                "reversibility": plan_step.reversibility.value,
            },
        )

    def _check_tool_acl(
        self,
        *,
        ctx: "LoopContext",
        plan_step: PlanStep,
        scope: "TenantScope",
        started_at: datetime,
    ) -> LoopStepResult | None:
        """Phase 6.6.4 ★ — structural tool-call ACL gate.

        Returns the BLOCK :class:`LoopStepResult` when the attempted
        ``plan_step.action_kind`` is NOT in the role's allowed-tool
        set (already filtered into ``ctx.tool_context.tools`` by
        Phase 6.5.4 PrepareContextStepImpl). Returns ``None`` when:

        * ``tool_context`` is empty or missing — dormant-by-flag
          (cognitive_roles_enabled off OR role not yet resolved).
        * ``role_id`` is None — no per-role ACL surface to enforce.
        * The attempted tool IS in the allowed set.

        The block path:

        1. Build :class:`FailClosedMarker` with
           ``trigger="tool_acl_denied"``.
        2. Emit ``cognitive_role_tool_not_in_acl_blocked`` audit
           (best-effort; never raises).
        3. Return ``LoopStepResult(status=FAILED)`` with the marker
           attached to metadata via ``attach_fail_closed_marker``.
        """
        tool_context = ctx.tool_context or {}
        if not tool_context:
            return None
        role_id = tool_context.get("role_id")
        if not role_id:
            return None

        tools = tool_context.get("tools") or []
        allowed_tool_names = {
            t.get("tool_name") for t in tools if isinstance(t, dict) and t.get("tool_name")
        }
        if plan_step.action_kind in allowed_tool_names:
            return None

        # Tool not allowed — fail-closed.
        marker = FailClosedMarker(
            trigger=FAIL_CLOSED_TRIGGER_TOOL_ACL_DENIED,
            role_id=role_id,
            subject_id=plan_step.action_kind,
            reservation_phase=FAIL_CLOSED_RESERVATION_PHASE_TOOL_ACL,
        )

        role_kind_value = tool_context.get("role_kind")
        self._emit_tool_acl_block_audit(
            scope=scope,
            iteration_id=ctx.iteration_id,
            role_id=role_id,
            role_kind=role_kind_value,
            tool_id=plan_step.action_kind,
            allowed_count=len(allowed_tool_names),
        )

        base_metadata = {
            "failure_reason": "tool_acl_denied",
            "role_id": role_id,
            "role_kind": role_kind_value,
            "attempted_tool": plan_step.action_kind,
            "plan_step_id": plan_step.step_id,
            "allowed_tool_count": len(allowed_tool_names),
        }
        metadata_with_marker = attach_fail_closed_marker(base_metadata, marker)

        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=LoopStepName.ACT,
            status=LoopStepStatus.FAILED,
            output_summary=(f"act_blocked: tool_acl_denied tool={plan_step.action_kind}"),
            rationale=(
                f"role_id={role_id} attempted_tool={plan_step.action_kind} "
                f"not in tool_acl.allowed_tools (allowed_count="
                f"{len(allowed_tool_names)})"
            ),
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
            metadata=metadata_with_marker,
        )

    def _emit_tool_acl_block_audit(
        self,
        *,
        scope: "TenantScope",
        iteration_id: str,
        role_id: str,
        role_kind: str | None,
        tool_id: str,
        allowed_count: int,
    ) -> None:
        """Best-effort audit emission for
        ``cognitive_role_tool_not_in_acl_blocked``.

        Fresh :data:`SessionLocal`. ``try/except`` wraps the entire
        write — audit failure must never fail the caller's
        fail-closed return (the FailClosedMarker on the result is
        the load-bearing signal; audit is observability only).
        """
        try:
            from app.admin.safety_controls.audit_kinds import (
                COGNITIVE_ROLE_TOOL_NOT_IN_ACL_BLOCKED,
            )
            from app.db.database import SessionLocal
            from app.memory.models import MemoryAudit

            with SessionLocal() as audit_db:
                audit_db.add(
                    MemoryAudit(
                        tenant_id=scope.tenant_id,
                        actor=scope.user_id or "system",
                        action=COGNITIVE_ROLE_TOOL_NOT_IN_ACL_BLOCKED,
                        target_kind="cognitive_loop_act_tool_call",
                        target_id=tool_id,
                        details={
                            "tenant_id": scope.tenant_id,
                            "iteration_id": iteration_id,
                            "role_id": role_id,
                            "role_kind": role_kind,
                            "tool_id": tool_id,
                            "allowed_tool_count": allowed_count,
                        },
                    )
                )
                audit_db.commit()
        except Exception:  # noqa: BLE001
            # Audit emission is best-effort — never fail the
            # fail-closed return.
            pass

    def _failed_result(
        self,
        *,
        ctx: "LoopContext",
        started_at: datetime,
        reason: str,
        rationale: str,
        metadata: dict | None = None,
    ) -> LoopStepResult:
        meta = {"failure_reason": reason}
        if metadata:
            meta.update(metadata)
        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=LoopStepName.ACT,
            status=LoopStepStatus.FAILED,
            output_summary=f"act_failed: {reason}",
            rationale=rationale,
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
            metadata=meta,
        )


__all__ = ["ActStepImpl"]
