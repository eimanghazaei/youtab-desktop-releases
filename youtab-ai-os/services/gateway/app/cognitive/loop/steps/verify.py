"""Phase 6.4.6 — VerifyStepImpl: the canonical VERIFY phase interceptor.

Sits between OBSERVE and UPDATE_MEMORY (observe→plan→reason→act→verify→reflect).
It delegates to :class:`app.cognitive.loop.verify_phase.VerifyPhase` (which
consumes the Verifier Mesh — no fusion is re-implemented here), records the fused
verdict durably, and surfaces the evidence-gated decision on
``LoopStepResult.metadata`` so the completion gate can refuse completion on
anything but a proven PASS backed by a durable verdict.

**Signal provenance (WP-11 remediation).** The verifier signals VERIFY fuses are
derived *exclusively* from the trusted-ACT evidence the runner admitted this
iteration (:func:`app.cognitive.loop.wp11_verify_signals.derive_verify_signals_from_act`),
never from caller- or test-seeded ``goal_context``. The runner drives VERIFY via
:meth:`execute_from_act_evidence`, passing the ACT :class:`LoopStepResult`:

* a trusted ACT (durably-admitted, re-validated evidence bundle) yields a
  ``required`` STATE PASS signal whose ``evidence_ref`` is the durable
  postcondition receipt digest → VerifyPhase fuses it and persists the verdict;
* a resumed (SKIPPED) ACT reconstructs its already-committed verdict from the
  durable fence via :meth:`VerifyPhase.resume` — idempotent, crash-safe;
* an ACT that produced an effect but yields no derivable/durable verdict emits a
  ``required`` marker with ``may_complete=False`` (fail-closed — an effect
  happened with no proof, so completion is withheld);
* only a run that produced **no** effect emits ``required=False``
  (``verify_not_required``), the sole legitimate not-required case.

There is no path by which caller input authorises completion: the completion gate
additionally re-checks ``evidence_required`` from the ACT outcome the runner
produced (see :func:`app.cognitive.loop.verify_phase.gate_completion_from_marker`).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from app.cognitive.loop.models import LoopStepName, LoopStepResult, LoopStepStatus

if TYPE_CHECKING:
    from app.cognitive.loop.models import LoopContext
    from app.cognitive.protocols.tenant_scope import TenantScope

VERIFY_MARKER_KEY = "verify_verdict"
# Retained only for optional inputs (lease/policy) that are NOT verification
# authority; the verdict signals themselves are derived from trusted ACT evidence.
VERIFY_ACT_RESULT_KEY = "act_result"
VERIFY_POLICY_VERSION_KEY = "verify_policy_version"
VERIFY_LEASE_KEY = "verify_lease_seq"
VERIFY_POLICY_KEY = "verify_policy"


def _now() -> datetime:
    return datetime.now(UTC)


class VerifyStepImpl:
    """Production VERIFY-step interceptor. Invokes the real VerifyPhase over
    signals derived from trusted ACT evidence — never caller-seeded input."""

    step_name: str = "verify"

    def __init__(self, *, verify_phase: Any = None) -> None:
        self._phase = verify_phase

    def _phase_or_default(self) -> Any:
        if self._phase is not None:
            return self._phase
        from app.cognitive.loop.verify_phase import VerifyPhase

        return VerifyPhase()

    def _vscope(self, ctx: LoopContext, scope: TenantScope) -> Any:
        from app.cognitive.verifier_mesh import VerdictScope

        return VerdictScope(
            tenant_id=scope.tenant_id,
            subject_ref=ctx.goal_summary[:256],
            user_id=getattr(scope, "user_id", None),
            run_id=ctx.iteration_id,
        )

    def _not_required(self, ctx: LoopContext, started: datetime) -> LoopStepResult:
        """No effect was produced — nothing to verify. The completion gate still
        independently confirms ``evidence_required`` is False from the ACT outcome."""
        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=LoopStepName.VERIFY,
            status=LoopStepStatus.SUCCEEDED,
            output_summary="verify_not_required",
            started_at=started,
            completed_at=_now(),
            metadata={VERIFY_MARKER_KEY: {"required": False, "may_complete": None}},
        )

    def _required_unproven(
        self, ctx: LoopContext, started: datetime, reason: str
    ) -> LoopStepResult:
        """An effect was produced but no fresh/durable PASS verdict backs it —
        fail-closed: verification is required and completion is withheld."""
        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=LoopStepName.VERIFY,
            status=LoopStepStatus.SUCCEEDED,
            output_summary="verify_required_unproven",
            rationale=reason[:4096],
            started_at=started,
            completed_at=_now(),
            metadata={
                VERIFY_MARKER_KEY: {
                    "required": True,
                    "verdict": None,
                    "may_complete": False,
                }
            },
        )

    def _marker_from_decision(
        self, ctx: LoopContext, started: datetime, decision: Any
    ) -> LoopStepResult:
        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=LoopStepName.VERIFY,
            status=LoopStepStatus.SUCCEEDED,
            output_summary=f"verify:{decision.verdict.value}",
            rationale=decision.reason[:4096],
            started_at=started,
            completed_at=_now(),
            metadata={
                VERIFY_MARKER_KEY: {
                    "required": True,
                    "verdict": decision.verdict.value,
                    "route": decision.route.value,
                    "may_complete": decision.may_complete,
                    "verdict_id": decision.verdict_id,
                    "conflicts": list(decision.conflicts),
                    "action_outcome": decision.action_outcome,
                }
            },
        )

    def execute_from_act_evidence(
        self, ctx: LoopContext, scope: TenantScope, act_result: Any
    ) -> LoopStepResult:
        """Production entrypoint: verify over signals derived from the trusted ACT.

        The runner passes the ACT :class:`LoopStepResult`. Verification authority
        comes only from that trusted, durably-admitted evidence — no caller-seeded
        signal is ever consulted.
        """
        started = _now()
        from app.cognitive.loop.verify_phase import VerifyFenced
        from app.cognitive.loop.wp11_verify_signals import (
            act_effect_reached,
            derive_verify_signals_from_act,
        )
        from app.cognitive.verifier_mesh import (
            FusionPolicy,
            Verdict,
            VerifierKind,
            VerifierSignal,
        )

        effect_reached = act_effect_reached(act_result)
        derived = derive_verify_signals_from_act(act_result)

        if derived is None:
            # No fresh trusted evidence on the ACT result. Either the effect was
            # applied in a prior attempt this iteration resumes (reconstruct the
            # durable verdict), or no effect was produced at all.
            if not effect_reached:
                return self._not_required(ctx, started)
            resumed = self._phase_or_default().resume(scope=self._vscope(ctx, scope))
            if resumed is not None:
                return self._marker_from_decision(ctx, started, resumed)
            return self._required_unproven(
                ctx, started, "effect produced but no durable verdict to resume"
            )

        parsed = [
            VerifierSignal(
                kind=VerifierKind(s["kind"]),
                verdict=Verdict(s["verdict"]),
                confidence=float(s.get("confidence", 1.0)),
                required=bool(s.get("required", False)),
                evidence_ref=s.get("evidence_ref"),
            )
            for s in derived
        ]
        # Optional non-authoritative inputs: a fusion policy that only ever makes
        # PASS *harder* (required kinds / evidence / confidence floor), and the
        # fence lease. Neither can manufacture a PASS.
        policy_raw = ctx.goal_context.get(VERIFY_POLICY_KEY)
        policy = None
        if isinstance(policy_raw, dict):
            policy = FusionPolicy(
                required_kinds=tuple(VerifierKind(k) for k in policy_raw.get("required_kinds", ())),
                require_evidence_for_pass=bool(policy_raw.get("require_evidence_for_pass", True)),
                min_pass_confidence=float(policy_raw.get("min_pass_confidence", 0.0)),
            )
        lease_seq = int(ctx.goal_context.get(VERIFY_LEASE_KEY, 0))
        action_outcome = _trusted_action_outcome(act_result)
        try:
            decision = self._phase_or_default().verify(
                scope=self._vscope(ctx, scope),
                signals=parsed,
                action_outcome=action_outcome,
                policy=policy,
                lease_seq=lease_seq,
            )
        except VerifyFenced as exc:
            return LoopStepResult(
                iteration_id=ctx.iteration_id,
                step=LoopStepName.VERIFY,
                status=LoopStepStatus.FAILED,
                output_summary="verify_fenced",
                rationale=str(exc)[:4096],
                started_at=started,
                completed_at=_now(),
                metadata={
                    VERIFY_MARKER_KEY: {"required": True, "may_complete": False, "fenced": True}
                },
            )
        return self._marker_from_decision(ctx, started, decision)

    def execute(self, ctx: LoopContext, scope: TenantScope) -> LoopStepResult:
        """Fallback with no ACT result available (isolated/protocol call). Emits a
        fail-closed ``verify_not_required`` marker; the runner's completion gate
        still enforces ``evidence_required`` from the real ACT outcome, so this can
        never authorise completion for a run that produced an effect."""
        return self._not_required(ctx, _now())


def _trusted_action_outcome(act_result: Any) -> dict[str, object]:
    """A compact, non-secret provenance summary of the trusted ACT, preserved on
    the verdict. Derived from the durable evidence, not caller input."""
    from app.cognitive.loop.wp11_act_evidence import TRUSTED_ACT_MARKER_KEY, TrustedActEvidence
    from app.cognitive.loop.wp11_verify_signals import RECEIPT_DIGESTS_KEY

    metadata = getattr(act_result, "metadata", None) or {}
    evidence = metadata.get(TRUSTED_ACT_MARKER_KEY)
    outcome: dict[str, object] = {"wp11_trusted_act": True}
    if isinstance(evidence, TrustedActEvidence):
        outcome["outcome"] = evidence.outcome
        outcome["intent_id"] = evidence.scope.intent_id
    digests = metadata.get(RECEIPT_DIGESTS_KEY)
    if isinstance(digests, list):
        outcome["receipt_digests"] = list(digests)
    return outcome


__all__ = [
    "VERIFY_ACT_RESULT_KEY",
    "VERIFY_LEASE_KEY",
    "VERIFY_MARKER_KEY",
    "VERIFY_POLICY_KEY",
    "VERIFY_POLICY_VERSION_KEY",
    "VerifyStepImpl",
]
