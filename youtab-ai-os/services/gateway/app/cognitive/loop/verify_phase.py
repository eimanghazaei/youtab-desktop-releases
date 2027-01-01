"""VERIFY phase — evidence-gated completion authority for the cognitive loop.

Extends the loop lifecycle from ``observe → plan → reason → act → reflect`` to
``observe → plan → reason → act → verify → reflect``. VERIFY consumes the
Verifier Mesh (``app.cognitive.verifier_mesh``) — it does NOT re-implement fusion
— persists the fused verdict durably, and maps the *authoritative* verdict to a
deterministic loop decision:

* ``PASS``      → completion is permitted (only when required evidence is present);
* ``FAIL``      → completion blocked; route to correction/replanning;
* ``UNCERTAIN`` → completion blocked; keep going (never silently treated as PASS).

Separation of concerns: VERIFY decides whether the action/claim is *supported*;
REFLECT (a distinct step) interprets the verified outcome. VERIFY never rewrites
the action result, evidence, provenance or prior state; a failed verification
preserves everything and only withholds completion.

Durable structured fencing (proven on real PostgreSQL):

* fencing authority is a **typed row** in ``verify_phase_fence`` — one per
  ``(tenant_id, run_id, subject_ref)`` — holding the highest lease *generation*
  and the id/value/reason of the verdict authoritative at that generation. It is
  NOT encoded in free-form ``evidence_refs``, and verifier-supplied evidence is
  never parsed as fence metadata (the two namespaces are fully separate);
* the stale-worker check and verdict persistence happen in ONE database
  transaction under ``SELECT ... FOR UPDATE`` on the fence row — no in-memory lock
  is ever the authority, so two overlapping workers are serialized by PostgreSQL;
* a newer lease always becomes durable and advances the fence even when the fused
  verdict content is byte-identical to an older one (the fence generation is
  separate from the content-addressed verdict id, which stays idempotent);
* an older lease is rejected once a newer lease has been acquired; and at a single
  fence generation the authoritative verdict is resolved by a deterministic,
  commutative severity order **FAIL > UNCERTAIN > PASS** (a PASS never replaces a
  FAIL/UNCERTAIN; a FAIL always replaces an UNCERTAIN or PASS), so arrival order
  never changes the completion result;
* reads are tenant-scoped (scope-before-load): tenant A can neither observe nor
  advance tenant B's fence.

Code + one additive migration (``0115_verify_phase_fence``). Rule 4a of the mesh
(a required verifier must itself pass with evidence) is consumed unchanged.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from app.cognitive.verifier_mesh import (
    FusionPolicy,
    Verdict,
    VerdictScope,
    VerifierSignal,
    fuse,
)
from app.cognitive.verifier_mesh.store import derive_verdict_id

#: Largest lease a monotonic generation may take (signed 64-bit ceiling).
MAX_LEASE = (1 << 63) - 1

#: Deterministic conflict priority when two verdicts share one fence
#: generation: FAIL > UNCERTAIN > PASS. The authoritative verdict is always
#: the highest-severity one, independent of arrival order.
_SEVERITY = {Verdict.FAIL: 2, Verdict.UNCERTAIN: 1, Verdict.PASS: 0}


def _severity(verdict: Verdict) -> int:
    return _SEVERITY[verdict]


class VerifyRoute(StrEnum):
    """Where the loop goes after a verdict."""

    COMPLETE = "complete"  # PASS — completion permitted
    CORRECT = "correct"  # FAIL — route to correction/replanning
    CONTINUE = "continue"  # UNCERTAIN — keep going, do not complete


class VerifyFenced(RuntimeError):  # noqa: N818 - domain term (a fenced stale worker)
    """A stale worker attempted to record a verdict / complete out of order, or
    tried to change the authoritative verdict already fixed at its generation."""


@dataclass(frozen=True)
class VerifyDecision:
    """The durable, evidence-gated outcome of the VERIFY phase.

    Every field reflects the **authoritative** fence state (the highest valid
    generation), not merely the calling worker's own fusion — so a fenced or
    superseded worker can never report a completion the fence does not hold.
    """

    verdict: Verdict
    route: VerifyRoute
    may_complete: bool
    verdict_id: str
    reason: str
    conflicts: tuple[str, ...]
    lease_seq: int
    #: The action outcome is carried through untouched — verification never
    #: erases the result, its evidence or provenance.
    action_outcome: dict[str, object]

    @property
    def blocks_completion(self) -> bool:
        return not self.may_complete


def _route_for(verdict: Verdict) -> VerifyRoute:
    if verdict is Verdict.PASS:
        return VerifyRoute.COMPLETE
    if verdict is Verdict.FAIL:
        return VerifyRoute.CORRECT
    return VerifyRoute.CONTINUE


def _validate_lease(lease_seq: object) -> int:
    """A lease is an explicit, validated non-negative bounded integer — never a
    string parsed out of evidence. Rejects bool, non-int, negative and overflow."""
    if isinstance(lease_seq, bool) or not isinstance(lease_seq, int):
        raise ValueError(f"lease_seq must be an int, got {type(lease_seq).__name__}")
    if lease_seq < 0:
        raise ValueError(f"lease_seq must be non-negative, got {lease_seq}")
    if lease_seq > MAX_LEASE:
        raise ValueError(f"lease_seq exceeds MAX_LEASE ({MAX_LEASE}), got {lease_seq}")
    return lease_seq


class VerifyPhase:
    """The evidence-gated completion authority. Stateless except for its store.

    The durable authority is PostgreSQL (the ``verify_phase_fence`` row and the
    ``cognitive_verifier_verdict`` ledger). ``ledger`` is retained for API
    compatibility; the atomic fence+persist path uses ``session_factory``.
    """

    def __init__(
        self,
        *,
        ledger: Any | None = None,
        session_factory: Callable[[], Any] | None = None,
    ) -> None:
        if session_factory is not None:
            self._sf = session_factory
        elif ledger is not None and getattr(ledger, "_sf", None) is not None:
            self._sf = ledger._sf
        else:
            from app.db.database import SessionLocal

            self._sf = SessionLocal

    # -- durable fence helpers -------------------------------------------------

    def _insert_verdict_row(self, db: Any, scope: VerdictScope, fused: Any, vid: str) -> None:
        """Idempotently persist the fused verdict (append-only, by verdict_id).

        ``evidence_refs`` is stored EXACTLY as the mesh produced it — the fence
        lease is never mixed into it."""
        from app.db.verifier_models import VerifierVerdictRow
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        stmt = (
            pg_insert(VerifierVerdictRow)
            .values(
                verdict_id=vid,
                tenant_id=scope.tenant_id,
                user_id=scope.user_id,
                agent_id=scope.agent_id,
                run_id=scope.run_id,
                subject_ref=scope.subject_ref,
                verdict=fused.verdict.value,
                confidence=f"{fused.confidence:.6f}",
                reason=fused.reason,
                signal_count=fused.signal_count,
                conflict_count=len(fused.conflicts),
                signals=list(fused.contributing),
                conflicts=list(fused.conflicts),
                evidence_refs=list(fused.evidence_refs),
            )
            .on_conflict_do_nothing()
        )
        db.execute(stmt)

    def verify(
        self,
        *,
        scope: VerdictScope,
        signals: list[VerifierSignal],
        action_outcome: dict[str, object],
        policy: FusionPolicy | None = None,
        lease_seq: int = 0,
        _fence_locked_hook: Callable[[], None] | None = None,
    ) -> VerifyDecision:
        """Fuse verifier signals, then atomically fence + persist + decide.

        One transaction: bootstrap-and-lock the fence row (``SELECT ... FOR
        UPDATE``), reject a stale lease, persist the verdict idempotently, advance
        the fence generation, and read back the authoritative verdict. Fails
        closed at every step. ``_fence_locked_hook`` is a test-only barrier fired
        while the fence row lock is held (to make concurrency deterministic).
        """
        lease = _validate_lease(lease_seq)
        if scope.run_id is None:
            raise ValueError("verify() requires scope.run_id: fencing needs a run")

        from app.db.verify_fence_models import VerifyPhaseFenceRow
        from sqlalchemy import select
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        fused = fuse(signals, policy)
        vid = derive_verdict_id(scope, fused)
        this_verdict = fused.verdict

        with self._sf() as db:
            # 1) ensure the fence row exists (idempotent), then LOCK it.
            db.execute(
                pg_insert(VerifyPhaseFenceRow)
                .values(
                    tenant_id=scope.tenant_id,
                    run_id=scope.run_id,
                    subject_ref=scope.subject_ref,
                    fence_generation=-1,
                )
                .on_conflict_do_nothing(index_elements=["tenant_id", "run_id", "subject_ref"])
            )
            row = db.execute(
                select(VerifyPhaseFenceRow)
                .where(
                    VerifyPhaseFenceRow.tenant_id == scope.tenant_id,
                    VerifyPhaseFenceRow.run_id == scope.run_id,
                    VerifyPhaseFenceRow.subject_ref == scope.subject_ref,
                )
                .with_for_update()
            ).scalar_one()

            if _fence_locked_hook is not None:
                _fence_locked_hook()

            gen = int(row.fence_generation)

            # 2) fail closed: a lease older than the acquired generation is rejected.
            if lease < gen:
                db.rollback()
                raise VerifyFenced(
                    f"stale worker fenced: lease {lease} < fence generation {gen} "
                    f"for subject {scope.subject_ref!r} on run {scope.run_id!r}"
                )

            # 3) persist this worker's verdict (idempotent, append-only, in-txn).
            self._insert_verdict_row(db, scope, fused, vid)

            if lease > gen:
                # advance: this generation's authoritative verdict is this verdict.
                row.fence_generation = lease
                row.verdict_id = vid
                row.verdict = this_verdict.value
                row.reason = fused.reason
            elif lease == gen and row.verdict_id != vid:
                # same generation, different verdict — deterministic severity
                # ordering FAIL > UNCERTAIN > PASS decides the single authoritative
                # verdict, independent of arrival order. A strictly higher severity
                # replaces; an equal severity (same verdict kind, different content)
                # breaks the tie by the smaller verdict_id so the outcome is
                # commutative; a lower severity is discarded WITHOUT touching any
                # authoritative field (no partial overwrite of the winner).
                stored_v = Verdict(row.verdict)
                wins = _severity(this_verdict) > _severity(stored_v) or (
                    _severity(this_verdict) == _severity(stored_v) and vid < str(row.verdict_id)
                )
                if wins:
                    row.verdict_id = vid
                    row.verdict = this_verdict.value
                    row.reason = fused.reason
            # (lease == gen and same verdict_id) → pure idempotent retry, no change.

            authoritative_verdict = Verdict(row.verdict)
            authoritative_id = row.verdict_id or vid
            authoritative_reason = row.reason or fused.reason
            authoritative_gen = int(row.fence_generation)
            db.commit()

        conflicts = fused.conflicts if authoritative_id == vid else ()
        return VerifyDecision(
            verdict=authoritative_verdict,
            route=_route_for(authoritative_verdict),
            may_complete=authoritative_verdict is Verdict.PASS,
            verdict_id=authoritative_id,
            reason=authoritative_reason,
            conflicts=conflicts,
            lease_seq=authoritative_gen,
            action_outcome=dict(action_outcome),  # preserved, never erased
        )

    def resume(
        self, *, scope: VerdictScope, action_outcome: dict[str, object] | None = None
    ) -> VerifyDecision | None:
        """Reconstruct the authoritative decision from the durable fence.

        Returns ``None`` when no verdict was ever durably fenced for the subject
        (the action ran but the verdict/fence did not commit — the caller must
        re-verify, which is idempotent). Reads are tenant-scoped, so a foreign
        tenant resuming the same run/subject sees nothing.
        """
        if scope.run_id is None:
            return None
        from app.db.verify_fence_models import VerifyPhaseFenceRow
        from sqlalchemy import select

        with self._sf() as db:
            row = db.execute(
                select(VerifyPhaseFenceRow).where(
                    VerifyPhaseFenceRow.tenant_id == scope.tenant_id,
                    VerifyPhaseFenceRow.run_id == scope.run_id,
                    VerifyPhaseFenceRow.subject_ref == scope.subject_ref,
                )
            ).scalar_one_or_none()
        if row is None or row.verdict_id is None or int(row.fence_generation) < 0:
            return None
        verdict = Verdict(row.verdict)
        return VerifyDecision(
            verdict=verdict,
            route=_route_for(verdict),
            may_complete=verdict is Verdict.PASS,
            verdict_id=row.verdict_id,
            reason=row.reason or "",
            conflicts=(),
            lease_seq=int(row.fence_generation),
            action_outcome=dict(action_outcome or {}),
        )


@dataclass(frozen=True)
class GatedCompletion:
    """The completion decision after the VERIFY gate is applied."""

    decision: object  # LoopIterationDecision (imported lazily to avoid a hard cycle)
    permitted: bool
    reason: str


def gate_completion(proposed: object, verify: VerifyDecision | None) -> GatedCompletion:
    """Enforce that a COMPLETE decision cannot bypass VERIFY.

    This is the single, un-bypassable completion gate the loop's ``next_step``
    decider must consult before returning ``COMPLETE``:

    * a proposed decision other than COMPLETE passes through unchanged (VERIFY
      only gates *completion*);
    * COMPLETE with **no** verdict is downgraded to CONTINUE — no completion
      without proof;
    * COMPLETE with a non-PASS verdict (FAIL/UNCERTAIN) is downgraded to
      CONTINUE — a contradiction or missing evidence never becomes completion;
    * COMPLETE with a PASS verdict is permitted.

    There is no feature flag, fallback or shortcut parameter — the only path to a
    permitted COMPLETE is a proven, authoritative PASS.
    """
    from app.cognitive.loop.models import LoopIterationDecision

    if proposed is not LoopIterationDecision.COMPLETE:
        return GatedCompletion(decision=proposed, permitted=True, reason="not a completion")
    if verify is None:
        return GatedCompletion(
            decision=LoopIterationDecision.CONTINUE,
            permitted=False,
            reason="completion requires a VERIFY verdict; none present",
        )
    if verify.may_complete:
        return GatedCompletion(
            decision=LoopIterationDecision.COMPLETE,
            permitted=True,
            reason=f"verified PASS ({verify.verdict_id})",
        )
    return GatedCompletion(
        decision=LoopIterationDecision.CONTINUE,
        permitted=False,
        reason=f"completion blocked by VERIFY verdict {verify.verdict.value}: {verify.reason}",
    )


def gate_completion_from_marker(
    proposed: object, marker: dict | None, *, evidence_required: bool = False
) -> GatedCompletion:
    """Apply :func:`gate_completion`'s policy from a VERIFY step's durable marker.

    The loop *runner* does not hold a :class:`VerifyDecision` object — steps
    communicate through ``LoopStepResult.metadata`` — so this adapts the
    ``verify_verdict`` marker (:data:`app.cognitive.loop.steps.verify.VERIFY_MARKER_KEY`)
    to the same completion policy, without duplicating or weakening it. This is the
    single place the runner consults to decide whether VERIFY permits completion.

    ``evidence_required`` is the runner's own determination — derived from the ACT
    step *outcome it produced*, never from a marker a step supplied — that this
    iteration reached an applied effect and so completion is evidence-gated
    (:func:`app.cognitive.loop.wp11_verify_signals.act_effect_reached`). It closes
    the fail-open holes at the source:

    * a proposed decision other than COMPLETE passes through unchanged;
    * **when ``evidence_required`` is True** (the run produced an effect): the ONLY
      path to COMPLETE is a ``required`` marker with ``may_complete is True`` (which
      the runner additionally binds to a durable PASS verdict row for this run, see
      :func:`marker_requires_durable_verdict`). A missing marker, a
      ``required is False`` / ``verify_not_required`` marker, a fenced marker, or a
      non-PASS verdict is downgraded to CONTINUE. "Verification not exercised" can
      never authorise completion for a run that reached ACT;
    * **when ``evidence_required`` is False** (a genuinely effect-free run — nothing
      was applied, so there is nothing to verify): a missing marker or a
      ``required is False`` marker leaves COMPLETE unchanged, and a ``required``
      marker is still gated on ``may_complete`` exactly as above. This is the only
      case in which an absent verdict may complete, and it corresponds to no effect
      having been produced.
    """
    from app.cognitive.loop.models import LoopIterationDecision

    if proposed is not LoopIterationDecision.COMPLETE:
        return GatedCompletion(decision=proposed, permitted=True, reason="not a completion")

    if marker is None:
        if evidence_required:
            return GatedCompletion(
                decision=LoopIterationDecision.CONTINUE,
                permitted=False,
                reason=(
                    "completion requires a VERIFY verdict for a run that produced an "
                    "effect; no VERIFY marker present"
                ),
            )
        return GatedCompletion(
            decision=LoopIterationDecision.COMPLETE,
            permitted=True,
            reason="no effect produced; verification not required",
        )

    if not marker.get("required", False):
        if evidence_required:
            return GatedCompletion(
                decision=LoopIterationDecision.CONTINUE,
                permitted=False,
                reason=(
                    "run produced an effect but VERIFY marked verification "
                    "not-required; completion is evidence-gated"
                ),
            )
        return GatedCompletion(
            decision=LoopIterationDecision.COMPLETE,
            permitted=True,
            reason="verification not required for this run",
        )

    if marker.get("may_complete") is True:
        return GatedCompletion(
            decision=LoopIterationDecision.COMPLETE,
            permitted=True,
            reason=f"verified PASS ({marker.get('verdict_id')})",
        )
    return GatedCompletion(
        decision=LoopIterationDecision.CONTINUE,
        permitted=False,
        reason=(
            "completion blocked by VERIFY verdict "
            f"{marker.get('verdict', 'unknown')}: not may_complete"
        ),
    )


def marker_requires_durable_verdict(marker: dict | None) -> str | None:
    """Return the ``verdict_id`` a permitted-PASS marker MUST have persisted, else
    ``None``.

    When the marker claims completion is permitted (``required`` and
    ``may_complete``), the runner must confirm a durable
    ``cognitive_verifier_verdict`` row with this exact content-addressed
    ``verdict_id`` exists before it honours COMPLETE — a forged marker that was
    never produced by :class:`VerifyPhase` (whose ledger records the verdict
    *before* returning the decision) has no such row and is blocked. Returns the
    required ``verdict_id`` when a durable check is needed, or ``None`` when no
    PASS completion is being claimed (nothing to bind).
    """
    if not isinstance(marker, dict):
        return None
    if not marker.get("required", False):
        return None
    if marker.get("may_complete") is not True:
        return None
    verdict_id = marker.get("verdict_id")
    return str(verdict_id) if verdict_id else "<<missing-verdict-id>>"


__all__ = [
    "MAX_LEASE",
    "GatedCompletion",
    "VerifyDecision",
    "VerifyFenced",
    "VerifyPhase",
    "VerifyRoute",
    "gate_completion",
    "gate_completion_from_marker",
    "marker_requires_durable_verdict",
]
