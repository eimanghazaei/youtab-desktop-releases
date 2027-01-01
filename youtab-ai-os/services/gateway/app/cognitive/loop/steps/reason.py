"""Phase 6.4.3 — ReasonStep production wiring.

The reason step composes the loop context into a
:class:`RoutingContext`, calls :class:`ModelSelector.select()` to
get a :class:`RoutingDecision`, and returns a
:class:`LoopStepResult` whose metadata carries the decision +
identity of the chosen model.

**This step does NOT invoke an LLM provider.** Per the operator-
locked Phase 6.4.3 scope (Q1 default), real provider invocation
is Phase 6.8's responsibility (the cost-aware router). The reason
step's job is to PICK a model + record the decision so downstream
steps (act / observe / reflect) and dashboards have the routing
trail; Phase 6.8 fills in real LLM content transparently when its
provider integration lands.

**Reflection-context source (Q4 default):** the reason step reads
``ctx.reflection_context`` as-is. The ``prepare_context`` step
(Phase 6.4.5) owns populating it; for 6.4.3 the dict is typically
empty, and a synthetic marker
``"reflection_context_populator_pending_6_4_5"`` is included in the
RoutingContext request payload to make the staging visible in
audit / timeline downstream.

**Timeline event (Q2 default):** when both ``cognitive_loop_enabled``
AND ``cognitive_timeline_enabled`` are on for the tenant, the
reason step writes one ``timeline_event`` row via the existing
:class:`TimelineWriter` with ``kind="agent_action"``. The
``parent_event_id`` chains back to a synthetic iteration-level
event keyed off ``ctx.iteration_id``.

**ADR 0014 claim gate (strict accuracy + fail-closed honesty).**
Because this step is the model-router invocation boundary, it is the
boundary ADR 0014 ``:7-15`` names when it requires every claim surfaced
through *"a model-router invocation"* to be search-backed,
knowledge-base-backed, or explicitly flagged as unverified. The claim
this step surfaces is ``metadata["intermediate_thought"]``.
:meth:`ReasonStepImpl._check_claim_verification` applies the test and is
the first production consumer of the ``verification_required`` role
marker, the first populator of
``fail_closed_marker.trigger="claim_unverified_pending_6_8"``, and the
first emitter of ``cognitive_claim_unverified_blocked`` — all three had
been declared in Phase 6.6 and left inert.

**Failure modes:**

* Unverified claim from a ``verification_required`` role → returns
  ``LoopStepResult(status=FAILED)`` with ``fail_closed_marker`` and an
  emitted audit row. The claim content is withheld from metadata.
* :class:`IncompleteRoutingContext` from the selector → returns
  ``LoopStepResult(status=FAILED)`` with structured exception info
  in metadata. The driver short-circuits to STALL.
* :class:`CloudRouteBlocked` (sovereignty refusal) → returns
  ``LoopStepResult(status=FAILED)``. The act-step never runs.
* Any other selector exception → caught by the
  :class:`LoopRunner` driver (Phase 6.4.2) and converted to FAILED.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING

from app.cognitive.loop.models import (
    LoopStepName,
    LoopStepResult,
    LoopStepStatus,
)
from app.cognitive.model_router.errors import CognitiveModelRouterError
from app.cognitive.model_router.models import (
    BudgetEnvelope,
    RoutingContext,
    SovereigntyPreference,
    TaskClass,
)

if TYPE_CHECKING:
    from app.cognitive.loop.models import LoopContext
    from app.cognitive.model_router.protocols import ModelSelector
    from app.cognitive.protocols.tenant_scope import TenantScope


class ReasonStepImpl:
    """Production reason-step interceptor.

    Constructor takes an optional :class:`ModelSelector`; defaults
    to :class:`DefaultModelSelector` which encodes the Phase 6.0.4
    structural invariants (sovereignty gate + cost sink + telemetry)
    around a seed capability matrix.
    """

    step_name: str = "reason"

    def __init__(
        self,
        *,
        model_selector: "ModelSelector | None" = None,
    ) -> None:
        if model_selector is None:
            from app.cognitive.model_router.protocols import (
                DefaultModelSelector,
            )

            model_selector = DefaultModelSelector()
        self._model_selector = model_selector

    def execute(
        self,
        ctx: "LoopContext",
        scope: "TenantScope",
    ) -> LoopStepResult:
        from app.cognitive.loop.limits import MAX_REASON_TOKENS_PER_STEP

        started_at = datetime.now(timezone.utc)

        # ----------------------------------------------------------------
        # Build the RoutingContext five-tuple.
        # ----------------------------------------------------------------
        routing_ctx = RoutingContext(
            tenant_id=scope.tenant_id,
            task_class=TaskClass.CHAT,
            sovereignty_preference=SovereigntyPreference.LOCAL_PREFERRED,
            budget_envelope=BudgetEnvelope(
                token_max=MAX_REASON_TOKENS_PER_STEP,
            ),
            capability_required=(),
            provider_health=(),
            request={
                "goal_summary": ctx.goal_summary,
                "iteration_id": ctx.iteration_id,
                # Phase 6.4.5 fills this with real recall content.
                "reflection_context": ctx.reflection_context
                or "reflection_context_populator_pending_6_4_5",
                "temporal_context": ctx.temporal_context,
            },
        )

        # ----------------------------------------------------------------
        # Call the selector. Failures degrade to FAILED step result.
        # ----------------------------------------------------------------
        try:
            decision = self._model_selector.select(routing_ctx)
        except CognitiveModelRouterError as exc:
            return LoopStepResult(
                iteration_id=ctx.iteration_id,
                step=LoopStepName.REASON,
                status=LoopStepStatus.FAILED,
                output_summary=f"router_refused: {type(exc).__name__}",
                rationale=str(exc),
                started_at=started_at,
                completed_at=datetime.now(timezone.utc),
                metadata={
                    "exception_class": type(exc).__name__,
                    "error_code": getattr(exc, "error_code", None),
                },
            )

        # ----------------------------------------------------------------
        # Emit a timeline event (Q2 default — dormant-by-both-flags).
        # ----------------------------------------------------------------
        self._maybe_emit_timeline_event(
            scope=scope,
            ctx=ctx,
            decision_summary=decision.decision_reason,
            model_family=decision.model_identity.family.value,
        )

        base_metadata: dict = {
            "provider": decision.provider,
            "model_family": decision.model_identity.family.value,
            "sovereignty_class": decision.sovereignty_class.value,
            "estimated_cost_minor_units": decision.estimated_cost_minor_units,
            "decision_reason": decision.decision_reason,
            "max_reason_tokens_per_step": MAX_REASON_TOKENS_PER_STEP,
        }

        # ----------------------------------------------------------------
        # ADR 0014 claim gate. Runs before the claim is surfaced, so a
        # blocked claim never reaches metadata at all.
        # ----------------------------------------------------------------
        gated = self._check_claim_verification(
            ctx=ctx,
            scope=scope,
            started_at=started_at,
            base_metadata=base_metadata,
        )
        if gated is not None:
            return gated

        # ----------------------------------------------------------------
        # Return success. Real LLM content is filled by Phase 6.8.
        # ----------------------------------------------------------------
        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=LoopStepName.REASON,
            status=LoopStepStatus.SUCCEEDED,
            output_summary=(
                f"model={decision.provider}/"
                f"{decision.model_identity.family.value} "
                f"reason={decision.decision_reason}"
            ),
            rationale="phase_6_4_3_routing_decision_captured",
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
            metadata={
                **base_metadata,
                # LLM content placeholder — Phase 6.8 fills.
                "intermediate_thought": "phase_6_8_will_populate_this",
            },
        )

    # ---------------------------------------------------------------------
    # ADR 0014 — strict accuracy + fail-closed honesty claim gate.
    # ---------------------------------------------------------------------

    def _claim_id(self, ctx: "LoopContext") -> str:
        """Stable identity for the claim this step surfaces.

        The reason step surfaces exactly one claim per iteration — the
        model-router-derived ``intermediate_thought``. Deriving the id
        from ``iteration_id`` rather than minting a uuid keeps the audit
        row joinable to the iteration and keeps the gate deterministic,
        which is what lets a test assert the exact ``subject_id``.
        """
        return f"{ctx.iteration_id}:reason:intermediate_thought"

    def _check_claim_verification(
        self,
        *,
        ctx: "LoopContext",
        scope: "TenantScope",
        started_at: datetime,
        base_metadata: dict,
    ) -> LoopStepResult | None:
        """Enforce ADR 0014 on the claim this step is about to surface.

        ADR 0014 (Accepted 2026-05-21, operator-locked, non-negotiable)
        ``:7-15`` requires every claim the cognitive substrate surfaces
        — *"whether through a tool call, a **model-router invocation**,
        a memory recall, a concept inference, or a reflection
        summary"* — to be search-backed, knowledge-base-backed, or
        explicitly flagged as unverified. This step **is** the
        model-router invocation boundary (see this module's header), so
        it is where the claim gate belongs; ADR 0014 ``:52`` assigns
        enforcement to the cost-aware router for the same reason.

        Returns ``None`` to let the caller proceed unchanged. Returns a
        :class:`LoopStepResult` when ADR 0014 requires a marker — either
        a ``FAILED`` block or a ``SUCCEEDED``-with-marker disclosure.

        Three ways this returns ``None``, all of them *"the gate does
        not apply"* rather than *"the gate was bypassed"*:

        1. ``tool_context`` empty — ``cognitive_roles_enabled`` is off
           for the tenant, so :class:`PrepareContextStepImpl` produced
           no role context. This is the single dormancy path ADR 0014
           ``:39-44`` sanctions.
        2. No ``role_id`` — no role drove this iteration, so there is no
           producing role whose marker could apply.
        3. The role does not carry ``verification_required``.

        There is deliberately **no** fourth way. No env var, no feature
        flag of its own, no per-tenant override, no admin escape —
        ADR 0014 ``:39`` forbids all four by name.
        """
        from app.cognitive.agents.verification import (
            ClaimVerificationOutcome,
            evaluate_claim,
        )
        from app.cognitive.loop.models import (
            FAIL_CLOSED_RESERVATION_PHASE_CLAIM,
            FAIL_CLOSED_TRIGGER_CLAIM_UNVERIFIED,
            FailClosedMarker,
            attach_fail_closed_marker,
        )

        tool_context = ctx.tool_context or {}
        if not tool_context:
            return None
        role_id = tool_context.get("role_id")
        if not role_id:
            return None

        claim_id = self._claim_id(ctx)
        verdict = evaluate_claim(
            claim_id=claim_id,
            verification_required=(tool_context.get("verification_required") is True),
            # reflection_context is the loop's evidence-bearing block —
            # the reason step already reads it as the grounding for its
            # routing request (see the Q4 note in the module header), so
            # it is where a producing step records how a claim was
            # grounded.
            evidence=ctx.reflection_context,
        )

        if verdict.outcome in (
            ClaimVerificationOutcome.NOT_REQUIRED,
            ClaimVerificationOutcome.SUBSTANTIATED,
        ):
            return None

        marker = FailClosedMarker(
            trigger=FAIL_CLOSED_TRIGGER_CLAIM_UNVERIFIED,
            role_id=role_id,
            subject_id=claim_id,
            reservation_phase=FAIL_CLOSED_RESERVATION_PHASE_CLAIM,
        )
        role_kind = tool_context.get("role_kind")

        if verdict.outcome is ClaimVerificationOutcome.FLAGGED_UNVERIFIED:
            # ADR 0014 :11 option (c) — the claim may surface, but the
            # uncertainty must surface with it. Not an audit event: the
            # audit kind is *_claim_unverified_BLOCKED, and this claim
            # is disclosed, not blocked.
            return LoopStepResult(
                iteration_id=ctx.iteration_id,
                step=LoopStepName.REASON,
                status=LoopStepStatus.SUCCEEDED,
                output_summary=f"claim_unverified_disclosed claim={claim_id}",
                rationale=verdict.reason,
                started_at=started_at,
                completed_at=datetime.now(timezone.utc),
                metadata=attach_fail_closed_marker(
                    {
                        **base_metadata,
                        "claim_id": claim_id,
                        "role_id": role_id,
                        "role_kind": role_kind,
                        "claim_verification_outcome": verdict.outcome.value,
                        "intermediate_thought": "phase_6_8_will_populate_this",
                    },
                    marker,
                ),
            )

        # BLOCKED. "Speculative output presented as fact is forbidden."
        # The claim content is deliberately absent from metadata — this
        # is the one path that must not carry intermediate_thought.
        self._emit_claim_unverified_audit(
            scope=scope,
            iteration_id=ctx.iteration_id,
            role_id=role_id,
            role_kind=role_kind,
            claim_id=claim_id,
            claim_reason=verdict.reason,
        )
        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=LoopStepName.REASON,
            status=LoopStepStatus.FAILED,
            output_summary=f"reason_blocked: claim_unverified claim={claim_id}",
            rationale=(
                f"role_id={role_id} claim={claim_id} {verdict.reason} "
                "(ADR 0014 strict accuracy + fail-closed honesty)"
            ),
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
            metadata=attach_fail_closed_marker(
                {
                    **base_metadata,
                    "failure_reason": "claim_unverified",
                    "claim_id": claim_id,
                    "role_id": role_id,
                    "role_kind": role_kind,
                    "claim_verification_outcome": verdict.outcome.value,
                },
                marker,
            ),
        )

    def _emit_claim_unverified_audit(
        self,
        *,
        scope: "TenantScope",
        iteration_id: str,
        role_id: str,
        role_kind: str | None,
        claim_id: str,
        claim_reason: str,
    ) -> None:
        """Emit ``cognitive_claim_unverified_blocked``.

        First emitter this audit kind has ever had: it was registered
        at :mod:`app.admin.safety_controls.audit_kinds` ``:758`` in
        Phase 6.6.1 with emission deferred to a Phase 6.8 that does not
        exist, so ADR 0014 component 2 was a named-but-silent surface.

        Best-effort with a fresh :data:`SessionLocal`, mirroring
        :meth:`app.cognitive.loop.steps.act.ActStepImpl._emit_tool_acl_block_audit`
        exactly: the ``FailClosedMarker`` on the returned result is the
        load-bearing refusal signal, and an audit-write failure must
        never convert a fail-closed block into a pass. Swallowing here
        is fail-*closed*, not fail-open — the caller has already
        decided to block.
        """
        try:
            from app.admin.safety_controls.audit_kinds import (
                COGNITIVE_CLAIM_UNVERIFIED_BLOCKED,
            )
            from app.db.database import SessionLocal
            from app.memory.models import MemoryAudit

            with SessionLocal() as audit_db:
                audit_db.add(
                    MemoryAudit(
                        tenant_id=scope.tenant_id,
                        actor=scope.user_id or "system",
                        action=COGNITIVE_CLAIM_UNVERIFIED_BLOCKED,
                        target_kind="cognitive_loop_reason_claim",
                        target_id=claim_id,
                        details={
                            "tenant_id": scope.tenant_id,
                            "iteration_id": iteration_id,
                            "role_id": role_id,
                            "role_kind": role_kind,
                            "claim_id": claim_id,
                            "verification_path": None,
                            "claim_summary": claim_reason,
                        },
                    )
                )
                audit_db.commit()
        except Exception:  # noqa: BLE001
            # Audit emission is best-effort — never fail the
            # fail-closed return.
            pass

    def _maybe_emit_timeline_event(
        self,
        *,
        scope: "TenantScope",
        ctx: "LoopContext",
        decision_summary: str,
        model_family: str,
    ) -> None:
        """Emit one timeline_event row when both flags are on.

        Phase 6.4.3 Q2: agent_action kind, parent_event_id chains
        back to the iteration-level synthetic event keyed off
        iteration_id. The TimelineWriter itself enforces its own
        cognitive_timeline_enabled flag; we additionally short-
        circuit at our flag boundary so reason-step never imports
        the writer when loops are dormant.
        """
        try:
            from app.cognitive.feature_flags import is_flag_enabled
            from app.cognitive.timeline.models import (
                TimelineEvent,
                TimelineEventKind,
            )
            from app.cognitive.timeline.protocols import DefaultTimelineWriter
        except ImportError:
            return

        if not is_flag_enabled(scope.tenant_id, "cognitive_loop_enabled"):
            return
        if not is_flag_enabled(scope.tenant_id, "cognitive_timeline_enabled"):
            return

        event = TimelineEvent(
            event_id=f"{ctx.iteration_id}:reason",
            tenant_id=scope.tenant_id,
            user_id=scope.user_id,
            kind=TimelineEventKind.AGENT_ACTION,
            occurred_at=datetime.now(timezone.utc),
            payload={
                "step": "reason",
                "model_family": model_family,
                "decision_summary": decision_summary,
            },
            actor=scope.user_id or "cognitive_loop",
            parent_event_id=f"{ctx.iteration_id}:iteration",
        )
        # Best-effort: writer handles its own session + dormant-by-flag.
        # If timeline DB connectivity fails, we don't fail the reason
        # step — timeline traceability is observability, not correctness.
        try:
            DefaultTimelineWriter().append(event, scope=scope)
        except Exception:  # noqa: BLE001
            pass


__all__ = ["ReasonStepImpl"]
