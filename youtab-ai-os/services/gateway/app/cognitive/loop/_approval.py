"""Phase 6.7 Commit 6.7.2 — ApprovalQueueReaderImpl + ApprovalDeciderImpl.

Production implementations of the two protocol surfaces declared in
:mod:`app.cognitive.loop.protocols` (substrate skeletons shipped in
6.7.1). Per PHASE_06_7_DESIGN.md §9 commit-chain row 6.7.2: this is the
load-bearing isolated-review commit. The implementations preserve every
invariant in §3 Goals + §10 verification gate + §12 RBAC:

* **Tenancy ironclad (OWASP A01).** Every read + write path runs through
  ``scope.tenant_id``. The decider raises
  :class:`CrossTenantApprovalRejected` BEFORE any ``db.add`` when
  ``reviewer_role.tenant_id != checkpoint.tenant_id``. Tests assert no
  row written + no audit emitted when the guard fires (§10 row 7).

* **Dormant-by-flag.** When ``cognitive_approval_enabled=False`` (the
  default for every tenant), :meth:`ApprovalQueueReaderImpl.list_pending`
  returns ``[]`` and :meth:`ApprovalDeciderImpl.decide` raises
  :class:`ApprovalSubstrateDormant`. The asymmetry is intentional:
  silent for reads (UI shouldn't blow up on a dormant tenant), loud
  for writes (explicit decide() against a dormant tenant is an error).

* **Atomicity.** Both methods run inside a single ``db.begin()`` block.
  All writes (decision row + audit row + optional checkpoint update on
  ``APPROVED``) are part of one transaction; partial state cannot land.
  The transaction boundary is left clean so Commit 6.7.4 can add the
  ``BehaviouralAdaptationSink.emit_approval_signal_async`` call inside
  the same block without restructuring.

* **On-read expiry concurrency guards (§11 risk table).** The
  :meth:`list_pending` expiry path uses a single Postgres-dialect
  ``INSERT ... SELECT ... WHERE EXISTS ... ON CONFLICT DO NOTHING
  RETURNING`` statement. Two layered guards:

  * **Guard 1 — expiry-vs-expiry race.** ``ON CONFLICT DO NOTHING``
    against the partial unique index
    ``ux_approval_decision_one_expired_per_checkpoint`` (migration 0029)
    enforces at-most-one ``expired`` decision per checkpoint at the DB
    level. Race-loser INSERT silently no-ops.

  * **Guard 2 — expiry-vs-decide race.** ``WHERE EXISTS (SELECT 1 FROM
    loop_checkpoint WHERE checkpoint_id = :cp_id AND awaiting_approval
    = TRUE)`` makes the expiry INSERT match 0 rows if a concurrent
    ``decide(APPROVED)`` committed first (and flipped
    ``awaiting_approval=FALSE``). Postgres evaluates the predicate at
    write time within the same statement — no application-level
    rechecks, no row locks, no race window.

  Both guards return empty ``RETURNING`` on race loss; the audit
  emission is gated on the RETURNING value, so a losing expiry
  attempt emits neither a row nor an audit. End-state invariant: at
  most one terminal ``expired`` decision per checkpoint, never an
  ``expired`` + ``approved`` pair for the same checkpoint.

**Sink call deferred to 6.7.4.** Per §9 commit-chain authority,
:class:`BehaviouralAdaptationSink` wire-through is owned by Commit
6.7.4. This module ships decision + audit + checkpoint update only
(2 writes + 1 update per decide() call, 1 write + 1 audit per expiry
in list_pending). The transaction boundary in :meth:`decide` is
explicit so 6.7.4 inserts the sink call inline without restructuring.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timedelta, timezone

from app.admin.safety_controls.audit_kinds import (
    COGNITIVE_APPROVAL_EXPIRED,
    COGNITIVE_APPROVAL_GRANTED,
    COGNITIVE_APPROVAL_REJECTED,
)
from app.cognitive.feature_flags import is_flag_enabled
from app.cognitive.loop.approval_models import (
    ApprovalCheckpointView,
    ApprovalDecision,
    ApprovalSubstrateDormant,
    CrossTenantApprovalRejected,
)
from app.cognitive.loop.limits import (
    DECISION_RATIONALE_MAX_LEN,
    MAX_PENDING_APPROVALS_PER_TENANT,
)
from app.cognitive.protocols.errors import CognitiveError, NotImplementedYet
from app.cognitive.protocols.tenant_scope import TenantScope
from app.db.cognitive_agent_models import AgentRoleDefinitionRow
from app.db.cognitive_loop_models import ApprovalDecisionRow, LoopCheckpointRow
from app.memory.models import MemoryAudit
from sqlalchemy import and_, exists, func, literal, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

# ===========================================================================
# Errors specific to the production impl (in addition to the substrate-level
# ApprovalSubstrateDormant + CrossTenantApprovalRejected shipped in 6.7.1).
# ===========================================================================


class CheckpointNotFound(CognitiveError):
    """Raised when ``decide()`` is called with a ``checkpoint_id`` that
    does not resolve to an existing ``loop_checkpoint`` row.

    Distinct from cross-tenant rejection: this fires when the checkpoint
    simply does not exist (typo, stale id, already-deleted row). The
    cross-tenant guard only fires when the checkpoint EXISTS but
    belongs to a different tenant than the reviewer's role.
    """

    error_code: str = "cognitive_approval_checkpoint_not_found"
    http_status: int | None = 404


class RoleNotFound(CognitiveError):
    """Raised when ``decide()`` is called with a ``reviewer_role_id``
    that does not resolve to an ``agent_role_definition`` row."""

    error_code: str = "cognitive_approval_role_not_found"
    http_status: int | None = 404


class InvalidDecisionForDecider(CognitiveError):
    """Raised when ``decide()`` is called with a decision kind that is
    not a valid human-decision target (e.g. ``ESCALATED`` or
    ``EXPIRED``). The decider accepts ``APPROVED`` / ``REJECTED`` in
    6.7.2; ``AUTO_APPROVED_BY_SAFETY_REVIEWER`` is owned by 6.7.3's
    ``SafetyReviewerAutoDecider``; ``EXPIRED`` is owned by the
    on-read expiry path inside ``list_pending``."""

    error_code: str = "cognitive_approval_invalid_decision_for_decider"
    http_status: int | None = 422


class DecisionRationaleTooLong(CognitiveError):
    """Raised when ``decide()`` is called with a ``justification``
    exceeding ``DECISION_RATIONALE_MAX_LEN`` (2048 chars)."""

    error_code: str = "cognitive_approval_rationale_too_long"
    http_status: int | None = 422


class ApprovalBindingInvalid(CognitiveError):
    """The checkpoint cannot authorize an effect without immutable binding."""

    error_code: str = "cognitive_approval_binding_invalid"
    http_status: int | None = 409


class ApprovalAlreadyTerminal(CognitiveError):
    """A pending checkpoint may receive exactly one terminal decision."""

    error_code: str = "cognitive_approval_already_terminal"
    http_status: int | None = 409


class ApprovalReviewerUnauthorized(CognitiveError):
    """Authenticated caller is not assigned to the claimed reviewer role."""

    error_code: str = "cognitive_approval_reviewer_unauthorized"
    http_status: int | None = 403


class ApprovalSelfReviewRejected(CognitiveError):
    """The actor proposing an effect cannot approve the same effect."""

    error_code: str = "cognitive_approval_self_review_rejected"
    http_status: int | None = 403


# ===========================================================================
# Audit-kind mapping for human-decided paths.
# ===========================================================================


_AUDIT_KIND_BY_DECISION: dict[ApprovalDecision, str] = {
    ApprovalDecision.APPROVED: COGNITIVE_APPROVAL_GRANTED,
    ApprovalDecision.REJECTED: COGNITIVE_APPROVAL_REJECTED,
    # AUTO_APPROVED_BY_SAFETY_REVIEWER -> wired in 6.7.3.
    # EXPIRED                          -> wired below in expiry path.
    # ESCALATED                        -> existing Phase 6.4 audit on the act-step.
}


_DECISIONS_VALID_FOR_DECIDER: frozenset[ApprovalDecision] = frozenset(
    {ApprovalDecision.APPROVED, ApprovalDecision.REJECTED}
)

_LOWERCASE_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _has_actionable_effect_binding(checkpoint: LoopCheckpointRow) -> bool:
    """Return whether a legacy checkpoint carries usable review authority.

    Historical domain-v1 digests remain valid evidence.  Shape and policy
    version are the compatibility boundary; unbound rows must never be shown
    as actionable or accepted by the decider.
    """

    return bool(
        checkpoint.actor_user_id
        and checkpoint.actor_user_id.strip() == checkpoint.actor_user_id
        and checkpoint.effect_digest
        and _LOWERCASE_SHA256.fullmatch(checkpoint.effect_digest)
        and checkpoint.policy_epoch
        and checkpoint.policy_epoch != "legacy-unversioned"
    )


# ===========================================================================
# ApprovalQueueReaderImpl
# ===========================================================================


class ApprovalQueueReaderImpl:
    """Production ``ApprovalQueueReader`` per Phase 6.7.2.

    Reads tenant-scoped ``loop_checkpoint`` rows awaiting human
    approval, applies lazy on-read expiry to timed-out checkpoints,
    caps the return list at ``MAX_PENDING_APPROVALS_PER_TENANT``.

    Single-session pattern (mirrors the writer / driver / timeline
    impls): the caller passes the ``db`` session; the impl runs all
    SELECTs + expiry-path INSERTs inside a single
    ``db.begin()``-scoped transaction so the expiry writes
    are atomic with the candidate query.
    """

    def __init__(self, db: Session) -> None:
        self._db = db

    def list_pending(
        self,
        scope: TenantScope,
        role_filter: str | None = None,
    ) -> list[ApprovalCheckpointView]:
        """List pending checkpoints for the tenant, with on-read expiry.

        Args:
            scope: Tenant + actor envelope. ``scope.tenant_id`` is the
                tenancy filter; cross-tenant rows are excluded by the
                ``WHERE tenant_id = :scope_tenant`` clause.
            role_filter: Optional role-id filter. **In 6.7.2, only
                ``None`` is supported.** Non-None values raise
                :class:`NotImplementedYet(phase="6.7.5")` — real
                role-filtering requires the
                iteration → role_id mapping which lands with the
                capability-layer adapter in Commit 6.7.5.

        Returns:
            List of :class:`ApprovalCheckpointView` ordered by
            ``captured_at`` ascending (oldest first), capped at
            :data:`MAX_PENDING_APPROVALS_PER_TENANT`.

        Dormant behaviour: if ``cognitive_approval_enabled=False``
        for the tenant (the default), returns ``[]`` without raising
        and without any DB writes. Asymmetric with ``decide()`` which
        raises (intentional per §10 + protocol docstring).
        """
        if role_filter is not None:
            raise NotImplementedYet(
                "ApprovalQueueReader.list_pending(role_filter=...)",
                phase="6.7.5",
            )

        if not is_flag_enabled(scope.tenant_id, "cognitive_approval_enabled", db=self._db):
            return []

        now = datetime.now(timezone.utc)

        # NOT EXISTS subquery: exclude checkpoints that already have any
        # approval_decision row (terminal or otherwise).
        no_decision_yet = ~exists().where(
            ApprovalDecisionRow.checkpoint_id == LoopCheckpointRow.checkpoint_id
        )

        candidates = (
            self._db.query(LoopCheckpointRow)
            .filter(
                LoopCheckpointRow.tenant_id == scope.tenant_id,
                LoopCheckpointRow.awaiting_approval.is_(True),
                LoopCheckpointRow.actor_user_id.is_not(None),
                LoopCheckpointRow.actor_user_id != "",
                LoopCheckpointRow.actor_user_id == func.trim(LoopCheckpointRow.actor_user_id),
                LoopCheckpointRow.effect_digest.regexp_match(r"^[0-9a-f]{64}$"),
                LoopCheckpointRow.policy_epoch.is_not(None),
                LoopCheckpointRow.policy_epoch != "legacy-unversioned",
                no_decision_yet,
            )
            .order_by(LoopCheckpointRow.captured_at.asc())
            .limit(MAX_PENDING_APPROVALS_PER_TENANT)
            .all()
        )

        result_views: list[ApprovalCheckpointView] = []
        for cp in candidates:
            # Keep an application-side check at the trust boundary as well as
            # the SQL predicate.  A dialect/compiler drift must fail closed,
            # not turn malformed historical authority into a review action.
            if not _has_actionable_effect_binding(cp):
                continue
            if cp.approval_timeout_hours is not None:
                # Normalize captured_at to UTC-aware before arithmetic.
                # SQLite returns timezone-naive datetimes (the unit-test
                # backend); PostgreSQL TIMESTAMPTZ returns aware (production).
                # Comparing now (always aware) > deadline (potentially naive)
                # raises TypeError on the SQLite path. The SQL ORM-side
                # column is TIMESTAMPTZ in both dialects (migration 0025),
                # so a naive value here is always semantically UTC — the
                # tzinfo is just lost on the SQLite round-trip. Phase F #19
                # class (dialect-specific behavior silently diverges
                # between test SQLite and production PostgreSQL).
                captured_at = (
                    cp.captured_at.replace(tzinfo=timezone.utc)
                    if cp.captured_at.tzinfo is None
                    else cp.captured_at
                )
                deadline = captured_at + timedelta(hours=cp.approval_timeout_hours)
                if now > deadline:
                    written = self._write_expired_decision(checkpoint=cp, now=now)
                    if written:
                        # Emit the matching audit only when the INSERT
                        # actually landed (winner of the race). Both
                        # the conflict-loser branch (Guard 1) and the
                        # awaiting_approval=FALSE branch (Guard 2)
                        # return False here and skip the audit.
                        self._emit_expired_audit(
                            checkpoint=cp,
                            decision_id=written,
                            now=now,
                        )
                    # Drop expired-or-conflicted checkpoint from result.
                    continue

            result_views.append(_view_from_row(cp))

        return result_views

    # ------------------------------------------------------------------
    # Expiry-path internals.
    # ------------------------------------------------------------------

    def _write_expired_decision(
        self,
        *,
        checkpoint: LoopCheckpointRow,
        now: datetime,
    ) -> str | None:
        """Try to write an ``expired`` ApprovalDecisionRow for the
        checkpoint, gated by the two concurrency guards.

        Returns the new ``decision_id`` if the INSERT landed; ``None``
        if either guard fired (race-loser path).

        Guard 1 (expiry-vs-expiry): ``ON CONFLICT DO NOTHING`` against
        the partial unique index. If another concurrent expiry already
        committed, this INSERT no-ops.

        Guard 2 (expiry-vs-decide): ``WHERE EXISTS (loop_checkpoint
        WHERE awaiting_approval = TRUE)``. If a concurrent
        ``decide(APPROVED)`` committed first and flipped
        ``awaiting_approval=FALSE``, the SELECT matches 0 rows and the
        INSERT no-ops.

        Both guards return empty RETURNING on race loss; the caller
        gates audit emission on the returned value.
        """
        new_id = str(uuid.uuid4())
        rationale = (
            f"on-read expiry: captured_at "
            f"{checkpoint.captured_at.isoformat()} + "
            f"{checkpoint.approval_timeout_hours}h < now "
            f"{now.isoformat()}"
        )

        ad_table = ApprovalDecisionRow.__table__
        lc_table = LoopCheckpointRow.__table__

        # Inner SELECT: produces one row of literal values IFF the
        # checkpoint is still awaiting_approval=TRUE at write time.
        guard_select = select(
            literal(new_id).label("decision_id"),
            literal(checkpoint.tenant_id).label("tenant_id"),
            literal(checkpoint.checkpoint_id).label("checkpoint_id"),
            literal(now).label("decided_at"),
            literal(None).label("decided_by_role_id"),
            literal(ApprovalDecision.EXPIRED.value).label("decision"),
            literal(rationale).label("decision_rationale"),
            literal(checkpoint.effect_digest).label("effect_digest"),
            literal(checkpoint.policy_epoch).label("policy_epoch"),
        ).where(
            exists().where(
                and_(
                    lc_table.c.checkpoint_id == checkpoint.checkpoint_id,
                    lc_table.c.awaiting_approval.is_(True),
                )
            )
        )

        stmt = (
            pg_insert(ad_table)
            .from_select(
                [
                    "decision_id",
                    "tenant_id",
                    "checkpoint_id",
                    "decided_at",
                    "decided_by_role_id",
                    "decision",
                    "decision_rationale",
                    "effect_digest",
                    "policy_epoch",
                ],
                guard_select,
            )
            .on_conflict_do_nothing(
                index_elements=["checkpoint_id"],
                index_where=text("decision = 'expired'"),
            )
            .returning(ad_table.c.decision_id)
        )
        returned = self._db.execute(stmt).scalar_one_or_none()
        if returned is not None:
            checkpoint.awaiting_approval = False
        # SQLAlchemy returns None when no row was inserted (either
        # Guard 1 silent conflict OR Guard 2 zero-row SELECT).
        return returned

    def _emit_expired_audit(
        self,
        *,
        checkpoint: LoopCheckpointRow,
        decision_id: str,
        now: datetime,
    ) -> None:
        """Emit the ``cognitive_approval_expired`` audit row. Called
        ONLY when the expiry INSERT actually landed (RETURNING returned
        a value). Race-losers skip this path."""
        self._db.add(
            MemoryAudit(
                tenant_id=checkpoint.tenant_id,
                actor="system",
                action=COGNITIVE_APPROVAL_EXPIRED,
                target_kind="approval_decision",
                target_id=decision_id,
                details={
                    "checkpoint_id": checkpoint.checkpoint_id,
                    "captured_at": checkpoint.captured_at.isoformat(),
                    "approval_timeout_hours": checkpoint.approval_timeout_hours,
                    "expired_at": now.isoformat(),
                },
            )
        )


# ===========================================================================
# ApprovalDeciderImpl
# ===========================================================================


class ApprovalDeciderImpl:
    """Production ``ApprovalDecider`` per Phase 6.7.2.

    Accepts ``APPROVED`` / ``REJECTED`` from a human reviewer.
    ``AUTO_APPROVED_BY_SAFETY_REVIEWER`` is owned by the 6.7.3
    ``SafetyReviewerAutoDecider`` (different write path).
    ``ESCALATED`` is owned by the Phase 6.4 act-step
    (writes the initial checkpoint). ``EXPIRED`` is owned by the
    on-read expiry path in :class:`ApprovalQueueReaderImpl`.

    **Transaction ordering** (authz-critical, non-negotiable):

    1. Dormant-flag short-circuit — raises ``ApprovalSubstrateDormant``
       BEFORE any DB read. No writes attempted.
    2. Pre-write validation (rationale length cap, decision-kind
       validity). No writes attempted.
    3. Load checkpoint + reviewer role. Two SELECTs, no writes.
    4. **CROSS-TENANT GUARD**: ``reviewer_role.tenant_id !=
       checkpoint.tenant_id`` -> raise ``CrossTenantApprovalRejected``.
       No writes have happened up to this point. Tests assert
       approval_decision count + audit count are unchanged after the
       raise.
    5. Atomic writes (all inside one ``db.begin()``):
       a. ``db.add(ApprovalDecisionRow(...))``
       b. ``db.add(MemoryAudit(action=audit_kind_for_decision))``
       c. On ``APPROVED``: ``checkpoint.awaiting_approval = False``
    6. ``db.commit()`` on context-manager exit.

    If anything raises AFTER step 5a but BEFORE commit, the transaction
    rolls back — partial state is impossible.

    **Sink call (BehaviouralAdaptationSink.emit_approval_signal_async)
    deferred to Commit 6.7.4.** The transaction block in :meth:`decide`
    is structured so 6.7.4 can insert ``self._sink.write(...)`` inline
    between step 5c and commit without restructuring.
    """

    def __init__(self, db: Session) -> None:
        self._db = db

    def decide(
        self,
        *,
        checkpoint_id: str,
        decision: ApprovalDecision,
        reviewer_role_id: str,
        justification: str,
        scope: TenantScope,
    ) -> str:
        """Decide on a pending approval.

        Returns the newly-created ``decision_id``.

        Raises:
            ApprovalSubstrateDormant: cognitive_approval_enabled is False.
            InvalidDecisionForDecider: decision is not APPROVED/REJECTED.
            DecisionRationaleTooLong: justification > 2048 chars.
            CheckpointNotFound: checkpoint_id doesn't resolve.
            RoleNotFound: reviewer_role_id doesn't resolve.
            CrossTenantApprovalRejected: reviewer role's tenant !=
                checkpoint's tenant. Fires BEFORE any write.
        """
        # 1. Dormant short-circuit — loud failure for writes.
        if not is_flag_enabled(scope.tenant_id, "cognitive_approval_enabled", db=self._db):
            raise ApprovalSubstrateDormant(
                "cognitive_approval_enabled=False for tenant "
                f"{scope.tenant_id!r}; decide() refused"
            )

        # 2. Pre-write validation (no DB I/O).
        if decision not in _DECISIONS_VALID_FOR_DECIDER:
            raise InvalidDecisionForDecider(
                f"ApprovalDeciderImpl.decide accepts "
                f"{{APPROVED, REJECTED}}; got {decision!r}. "
                f"AUTO_APPROVED_BY_SAFETY_REVIEWER is owned by 6.7.3; "
                f"EXPIRED is owned by the on-read expiry path."
            )
        if justification is not None and len(justification) > DECISION_RATIONALE_MAX_LEN:
            raise DecisionRationaleTooLong(
                f"justification length {len(justification)} exceeds "
                f"DECISION_RATIONALE_MAX_LEN ({DECISION_RATIONALE_MAX_LEN})"
            )

        # 3. Load checkpoint + reviewer role.
        checkpoint = (
            self._db.query(LoopCheckpointRow)
            .filter(
                LoopCheckpointRow.checkpoint_id == checkpoint_id,
                LoopCheckpointRow.tenant_id == scope.tenant_id,
            )
            .with_for_update()
            .one_or_none()
        )
        if checkpoint is None:
            raise CheckpointNotFound(f"loop_checkpoint not found: {checkpoint_id!r}")

        reviewer_role = (
            self._db.query(AgentRoleDefinitionRow)
            .filter(AgentRoleDefinitionRow.role_id == reviewer_role_id)
            .one_or_none()
        )
        if reviewer_role is None:
            raise RoleNotFound(f"agent_role_definition not found: {reviewer_role_id!r}")

        if reviewer_role.tenant_id != scope.tenant_id:
            raise CrossTenantApprovalRejected(
                checkpoint_id=checkpoint_id,
                attempted_role_tenant_id=reviewer_role.tenant_id,
                checkpoint_tenant_id=scope.tenant_id,
            )

        assigned_users = (reviewer_role.metadata_ or {}).get("assigned_user_ids", [])
        if scope.user_id is None or scope.user_id not in assigned_users:
            raise ApprovalReviewerUnauthorized(
                f"caller is not assigned to reviewer role {reviewer_role_id!r}"
            )

        if checkpoint.actor_user_id == scope.user_id:
            raise ApprovalSelfReviewRejected(
                "effect proposer and approver must be different authenticated users"
            )

        if (
            not checkpoint.awaiting_approval
            or self._db.query(ApprovalDecisionRow)
            .filter(
                ApprovalDecisionRow.checkpoint_id == checkpoint_id,
                ApprovalDecisionRow.decision.in_(
                    (
                        ApprovalDecision.APPROVED.value,
                        ApprovalDecision.REJECTED.value,
                        ApprovalDecision.EXPIRED.value,
                    )
                ),
            )
            .first()
            is not None
        ):
            raise ApprovalAlreadyTerminal(f"checkpoint {checkpoint_id!r} is no longer pending")

        if checkpoint.approval_timeout_hours is not None:
            captured_at = checkpoint.captured_at
            if captured_at.tzinfo is None:
                captured_at = captured_at.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) > captured_at + timedelta(
                hours=checkpoint.approval_timeout_hours
            ):
                raise ApprovalAlreadyTerminal(f"checkpoint {checkpoint_id!r} approval has expired")

        if not _has_actionable_effect_binding(checkpoint):
            raise ApprovalBindingInvalid(
                f"checkpoint {checkpoint_id!r} lacks an approvable effect binding"
            )

        # 4. CROSS-TENANT GUARD — must fire BEFORE any db.add.
        if reviewer_role.tenant_id != checkpoint.tenant_id:
            raise CrossTenantApprovalRejected(
                checkpoint_id=checkpoint_id,
                attempted_role_tenant_id=reviewer_role.tenant_id,
                checkpoint_tenant_id=checkpoint.tenant_id,
            )
        # NO db.add / db.execute has happened up to this point. Tests
        # assert approval_decision count == 0 + audit count == 0 after
        # the raise in the cross-tenant negative test.

        # 5. Atomic writes — all inside the caller's transaction.
        new_decision_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        self._db.add(
            ApprovalDecisionRow(
                decision_id=new_decision_id,
                tenant_id=scope.tenant_id,
                checkpoint_id=checkpoint_id,
                decided_at=now,
                decided_by_role_id=reviewer_role_id,
                decided_by_user_id=scope.user_id,
                decision=decision.value,
                decision_rationale=justification,
                effect_digest=checkpoint.effect_digest,
                policy_epoch=checkpoint.policy_epoch,
            )
        )

        audit_kind = _AUDIT_KIND_BY_DECISION[decision]
        self._db.add(
            MemoryAudit(
                tenant_id=scope.tenant_id,
                actor=scope.user_id or "system",
                action=audit_kind,
                target_kind="approval_decision",
                target_id=new_decision_id,
                details={
                    "checkpoint_id": checkpoint_id,
                    "decision": decision.value,
                    "decided_by_role_id": reviewer_role_id,
                    "decided_by_user_id": scope.user_id,
                    # Truncated for audit-payload size discipline;
                    # full rationale is on the approval_decision row.
                    "rationale_truncated": (justification or "")[:200],
                },
            )
        )

        checkpoint.awaiting_approval = False
        # No explicit db.add needed — SQLAlchemy tracks the change.

        # Phase 6.7.4 will add:
        #   self._sink.emit_approval_signal_async(...)
        # here, inside this same transaction block. The 6.7.2 decider
        # does NOT call the sink (§9 commit-chain authority).

        # Commit is the caller's responsibility (single-session pattern
        # mirrors Phase 6.2 timeline / Phase 6.4 driver). The caller
        # invokes db.commit() / db.rollback() in their session-manager.
        return new_decision_id


# ===========================================================================
# Helpers
# ===========================================================================


def _view_from_row(cp: LoopCheckpointRow) -> ApprovalCheckpointView:
    """Materialise an :class:`ApprovalCheckpointView` from a
    :class:`LoopCheckpointRow`. The view's ``latest_decision`` field
    is ``None`` here — by construction the candidate query excludes
    rows with any decision (NOT EXISTS subquery). ``latest_decision``
    becomes meaningful only after multi-decision history accumulates
    (escalated -> approved/rejected), which is a Phase 7.K UI concern.
    """
    return ApprovalCheckpointView(
        checkpoint_id=cp.checkpoint_id,
        tenant_id=cp.tenant_id,
        iteration_id=cp.iteration_id,
        current_step=cp.current_step,
        captured_at=cp.captured_at,
        approval_timeout_hours=cp.approval_timeout_hours,
        latest_decision=None,
    )


__all__ = [
    "ApprovalAlreadyTerminal",
    "ApprovalBindingInvalid",
    "ApprovalReviewerUnauthorized",
    "ApprovalSelfReviewRejected",
    "ApprovalDeciderImpl",
    "ApprovalQueueReaderImpl",
    "CheckpointNotFound",
    "DecisionRationaleTooLong",
    "InvalidDecisionForDecider",
    "RoleNotFound",
]
