"""Phase 6.4 Commit 6.4.1 — ORM for the Cognitive Loop substrate.

Mirrors migration 0025. A property test in
``tests/cognitive/test_loop_schema.py`` keeps this module, the
migration, and :class:`app.cognitive.loop.models.LoopStepName` in
three-way lockstep:

* The 9-value ``current_step`` set is identical across migration
  constant ``_LOOP_STEP_NAMES``, this module's ``LOOP_STEP_NAMES``,
  and ``LoopStepName`` enum.

Composition discipline (ADR 0010): ``loop_checkpoint`` is the
canonical substrate for Phase 6.7 approval-gate resumption. The
captured payload travels back into
:meth:`CognitiveLoop.resume_from_checkpoint`. Phase 6.4 ships the
schema + dormant-by-flag skeleton; Phase 6.4.4 wires the act-step
approval-gate writer; Phase 6.7 wires the operator-facing resume UI.
"""

from __future__ import annotations

from app.db.database import Base
from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    UniqueConstraint,
    and_,
    false,
    func,
    or_,
    text,
)

LOOP_STEP_NAMES: tuple[str, ...] = (
    "prepare_context",
    "retrieve",
    "reason",
    "plan",
    "act",
    "observe",
    "verify",
    "update_memory",
    "reflect",
    "next_step",
)
"""The 10 canonical loop step names (Phase 6.0.8 enum, schema-locked at 6.4.1;
VERIFY appended between OBSERVE and UPDATE_MEMORY, DB-registered by migration
0116_verify_loop_step)."""


def _check_in(column: str, values: tuple[str, ...], name: str) -> CheckConstraint:
    quoted = ", ".join(f"'{v}'" for v in sorted(values))
    return CheckConstraint(f"{column} IN ({quoted})", name=name)


class LoopCheckpointRow(Base):
    """Captured state of a single cognitive-loop iteration.

    Written at approval-gate transitions (Phase 6.4.4 act-step,
    ConstraintCheckResult.requires_approval=True) and read at
    :meth:`CognitiveLoop.resume_from_checkpoint` (Phase 6.4.5).
    """

    __tablename__ = "loop_checkpoint"

    checkpoint_id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    iteration_id = Column(String(64), nullable=False)
    current_step = Column(String(32), nullable=False)
    completed_steps = Column(JSON, nullable=False, server_default="[]")
    awaiting_approval = Column(Boolean, nullable=False, server_default=false())
    captured_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    # Phase 6.7 Commit 6.7.2 — populated from
    # ConstraintEnvelope.approval_timeout_hours by
    # write_approval_checkpoint(). None = no timeout (existing
    # indefinite-pending behaviour). Bounds [1, 720] enforced at
    # the Pydantic layer; the DB column accepts any positive int.
    approval_timeout_hours = Column(Integer, nullable=True)
    effect_digest = Column(String(64), nullable=True)
    policy_epoch = Column(String(128), nullable=True)
    authority_epoch = Column(String(128), nullable=True)
    approval_expires_at = Column(DateTime(timezone=True), nullable=True)
    actor_user_id = Column(String(64), nullable=True)

    __table_args__ = (
        _check_in("current_step", LOOP_STEP_NAMES, "ck_loop_checkpoint_current_step"),
        CheckConstraint(
            or_(
                and_(effect_digest.is_(None), policy_epoch.is_(None)),
                and_(
                    effect_digest.regexp_match(r"^[0-9a-f]{64}$"),
                    policy_epoch.is_not(None),
                    actor_user_id.is_not(None),
                    actor_user_id != "",
                    actor_user_id == func.trim(actor_user_id),
                ),
            ),
            name="ck_loop_checkpoint_effect_binding",
        ),
        ForeignKeyConstraint(
            ["actor_user_id", "tenant_id"],
            ["users.id", "users.org_id"],
            name="fk_loop_checkpoint_actor_tenant",
            ondelete="RESTRICT",
        ),
        Index(
            "ix_loop_checkpoint_tenant_iteration",
            "tenant_id",
            "iteration_id",
        ),
        Index(
            "ix_loop_checkpoint_tenant_awaiting",
            "tenant_id",
            "awaiting_approval",
        ),
        Index(
            "ix_loop_checkpoint_tenant_captured",
            "tenant_id",
            "captured_at",
        ),
        UniqueConstraint("checkpoint_id", "tenant_id", name="uq_loop_checkpoint_tenant_identity"),
    )


# ---------------------------------------------------------------------------
# Phase 6.7 Commit 6.7.1 — approval_decision substrate (migration 0028).
# ---------------------------------------------------------------------------


APPROVAL_DECISION_KINDS: tuple[str, ...] = (
    "approved",
    "rejected",
    "escalated",
    "expired",
    "auto_approved_by_safety_reviewer",
)
"""The 5 canonical decision kinds. Three-way lockstep with migration
0028's ``_APPROVAL_DECISION_KINDS`` + the ``ApprovalDecision`` enum at
``app.cognitive.loop.approval_models``. Drift detected by
``tests/cognitive/test_approval_models.py``."""


class ApprovalDecisionRow(Base):
    """Append-only history row for ``approval_decision``.

    Mirrors migration 0028. The ``ApprovalDecider`` (production impl
    in Phase 6.7.2) is the only writer; reads happen via
    ``ApprovalQueueReader`` joining against ``loop_checkpoint``.

    FK type-match (re-verified at commit time):
    ``checkpoint_id`` is ``String(64)`` matching
    ``LoopCheckpointRow.checkpoint_id``. The Phase 6.7.1 read-pass
    verified both ends; ``test_approval_models.py`` asserts the
    migration-side declaration as a guard against future drift.
    """

    __tablename__ = "approval_decision"

    decision_id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    checkpoint_id = Column(String(64), nullable=False)
    decided_at = Column(DateTime(timezone=True), nullable=False)
    decided_by_role_id = Column(String(64), nullable=True)
    decided_by_user_id = Column(String(64), nullable=True)
    decision = Column(String(32), nullable=False)
    decision_rationale = Column(String(2048), nullable=True)
    effect_digest = Column(String(64), nullable=True)
    policy_epoch = Column(String(128), nullable=True)
    authority_epoch = Column(String(128), nullable=True)
    approval_expires_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["checkpoint_id", "tenant_id"],
            ["loop_checkpoint.checkpoint_id", "loop_checkpoint.tenant_id"],
            name="fk_approval_decision_checkpoint_tenant",
            ondelete="RESTRICT",
        ),
        _check_in(
            "decision",
            APPROVAL_DECISION_KINDS,
            "ck_approval_decision_kind",
        ),
        CheckConstraint(
            or_(
                and_(
                    effect_digest.is_(None),
                    policy_epoch.is_(None),
                    authority_epoch.is_(None),
                    approval_expires_at.is_(None),
                ),
                and_(
                    effect_digest.regexp_match(r"^[0-9a-f]{64}$"),
                    policy_epoch.is_not(None),
                    or_(
                        and_(authority_epoch.is_(None), approval_expires_at.is_(None)),
                        and_(
                            authority_epoch.is_not(None),
                            approval_expires_at.is_not(None),
                            decision == "approved",
                        ),
                    ),
                ),
            ),
            name="ck_approval_decision_effect_binding",
        ),
        UniqueConstraint(
            "decision_id",
            "tenant_id",
            "checkpoint_id",
            "decision",
            "decided_by_user_id",
            "effect_digest",
            "policy_epoch",
            "authority_epoch",
            "approval_expires_at",
            name="uq_approval_decision_effect_authority",
        ),
        Index(
            "ix_approval_decision_checkpoint_decided",
            "checkpoint_id",
            "decided_at",
        ),
        Index(
            "ix_approval_decision_tenant_decided",
            "tenant_id",
            "decided_at",
        ),
        Index(
            "ix_approval_decision_tenant_kind_decided",
            "tenant_id",
            "decision",
            "decided_at",
        ),
        # Phase 6.7 Commit 6.7.2 — partial unique index enforcing
        # at most one 'expired' decision per checkpoint. Guards
        # the expiry-vs-expiry race in list_pending. The
        # _approval.py expiry path uses ON CONFLICT DO NOTHING
        # against this index target.
        Index(
            "ux_approval_decision_one_expired_per_checkpoint",
            "checkpoint_id",
            unique=True,
            postgresql_where=text("decision = 'expired'"),
            # Issue #30 fix: dialect-specific kwarg companion. Without
            # sqlite_where, SQLAlchemy silently drops the WHERE clause on
            # SQLite while preserving unique=True, producing a FULL
            # UNIQUE on checkpoint_id that breaks the multi-decision
            # history contract (PHASE_06_7_DESIGN.md:158-160,198-202;
            # ADR 0015:39-40; operator-locked Q2-B). PostgreSQL behavior
            # unchanged. See docs/progress/PHASE_C_PR30_APPROVAL_DECISION_SQLITE_PARTIAL_INDEX_MINI.md
            # and Phase F #19 (dialect-only-kwarg portability discipline).
            sqlite_where=text("decision = 'expired'"),
        ),
        Index(
            "ux_approval_decision_one_terminal_per_checkpoint",
            "checkpoint_id",
            unique=True,
            postgresql_where=text("decision IN ('approved','rejected','expired')"),
            sqlite_where=text("decision IN ('approved','rejected','expired')"),
        ),
    )


__all__ = [
    "APPROVAL_DECISION_KINDS",
    "ApprovalDecisionRow",
    "LOOP_STEP_NAMES",
    "LoopCheckpointRow",
]
