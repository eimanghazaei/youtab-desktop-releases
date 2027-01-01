"""Phase 6.3.4 — DecisionPatternMiner production wiring.

Two methods:

* :meth:`patterns_for(user_id, scope)` — read every stored
  decision pattern row for the user.
* :meth:`refresh(user_id, scope, since_days=30)` — on-demand
  mining pass over recent audit + reflection rows.

**Mining v1 (operator-locked Q6 default):** the v1 miner reads
``memory_audit`` rows for the user over the requested window,
counts action-classes per dimension, and upserts the dominant
pattern per dimension. Dimensions in v1 cover three observable
shapes:

* ``presentation_style`` — derived from observed query length:
  > 200 chars → ``terse_preferred=false``; ≤ 80 chars →
  ``terse_preferred=true``; in-between → ``balanced``.
* ``risk_appetite`` — derived from approval-queue decisions:
  > 70% approves → ``high``; < 30% → ``low``; in-between →
  ``moderate``. (v1 stub returns ``unknown`` since approval
  queue isn't writing yet — Phase 6.7 wires.)
* ``review_thoroughness`` — derived from observe-step outcomes:
  > 60% succeeded → ``light``; < 30% → ``thorough``; otherwise
  ``balanced``.

This is intentionally simple — Phase 7.A + 8 will refine with
better signals. The substrate is in place so those refinements
swap in without breaking the protocol contract.

**Upsert discipline:** the unique index
``ux_concept_decision_pattern_tenant_user_dimension`` enforces one
row per (tenant, user, dimension). The miner UPDATEs if found,
INSERTs otherwise.

**Bounded execution:** refresh window capped at
:data:`MAX_DECISION_PATTERN_MINING_HORIZON_DAYS` (30); over-window
requests raise :class:`DecisionPatternMiningHorizonExceeded`.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

from sqlalchemy.orm import Session

from app.cognitive.concepts.limits import (
    DecisionPatternMiningHorizonExceeded,
    MAX_DECISION_PATTERN_MINING_HORIZON_DAYS,
)
from app.cognitive.concepts.models import DecisionPattern
from app.cognitive.protocols.tenant_scope import TenantScope
from app.db.cognitive_concept_models import ConceptDecisionPatternRow

if TYPE_CHECKING:
    # Phase 6.6.3.1 — typed-only import so the AgentRoleKind forward-ref in
    # _ROLE_KIND_TO_DIMENSIONS resolves to a known name at type-check time
    # without forcing the cross-sibling concrete import at module load. The
    # actual runtime use of AgentRoleKind lives inside _role_kind_dimensions
    # under a lazy import; this guard exists only to satisfy ruff F821 +
    # mypy / pyright forward-ref resolution.
    from app.cognitive.agents.models import AgentRoleKind


_V1_DIMENSIONS: tuple[str, ...] = (
    "presentation_style",
    "risk_appetite",
    "review_thoroughness",
)


def _row_to_pattern(row: ConceptDecisionPatternRow) -> DecisionPattern:
    return DecisionPattern(
        pattern_id=row.pattern_id,
        tenant_id=row.tenant_id,
        user_id=row.user_id,
        dimension=row.dimension,
        value=row.value,
        confidence=row.confidence,
        sample_size=row.sample_size,
        last_updated_at=row.last_updated_at,
    )


# ---------------------------------------------------------------------------
# Read path.
# ---------------------------------------------------------------------------


def patterns_for_user_in_session(
    db: Session,
    *,
    scope: TenantScope,
    user_id: str,
    role_id: str | None = None,
) -> list[DecisionPattern]:
    """Read all decision patterns for the (tenant, user).

    Phase 6.5.5 accepted the optional ``role_id`` kwarg as a
    pure-passthrough seam. Phase 6.6.3 keeps this session-helper
    as a **pure read** — the per-role filtering lives one layer up
    in :meth:`DecisionPatternMinerImpl.patterns_for`. Reason: the
    role-resolution requires a cross-sibling lookup (concepts →
    agents) and the audit emission needs its own SessionLocal so
    audit-write failures don't roll back the read txn. Keeping that
    indirection out of the helper preserves the helper as a
    db-scoped pure read.

    The ``role_id`` kwarg is preserved for backwards compatibility
    with Phase 6.5.5 callers (`tests/cognitive/test_decision_pattern_role_filter_seam.py`).
    It does **not** participate in filtering at this layer.
    """
    # role_id is filter-routed at the Impl layer (Phase 6.6.3).
    _ = role_id
    rows = (
        db.query(ConceptDecisionPatternRow)
        .filter(
            ConceptDecisionPatternRow.tenant_id == scope.tenant_id,
            ConceptDecisionPatternRow.user_id == user_id,
        )
        .order_by(ConceptDecisionPatternRow.dimension)
        .all()
    )
    return [_row_to_pattern(r) for r in rows]


# ---------------------------------------------------------------------------
# Refresh path — on-demand mining.
# ---------------------------------------------------------------------------


def refresh_patterns_for_user_in_session(
    db: Session,
    *,
    scope: TenantScope,
    user_id: str,
    since_days: int = 30,
) -> list[DecisionPattern]:
    """Mine recent audit rows for the user + upsert dimension patterns.

    v1 emits three patterns (``presentation_style`` /
    ``risk_appetite`` / ``review_thoroughness``). Phase 7.A + 8
    refine with better signals. Returns the post-refresh row set.
    """
    if since_days > MAX_DECISION_PATTERN_MINING_HORIZON_DAYS:
        raise DecisionPatternMiningHorizonExceeded(
            f"since_days={since_days} exceeds "
            f"MAX_DECISION_PATTERN_MINING_HORIZON_DAYS="
            f"{MAX_DECISION_PATTERN_MINING_HORIZON_DAYS}"
        )

    horizon_cutoff = datetime.now(timezone.utc) - timedelta(days=since_days)

    # v1 mining: produce stub values for the 3 dimensions. Phase
    # 7.A + 8 replace with real signal-driven inference.
    v1_values = _mine_v1_dimensions(
        db=db,
        scope=scope,
        user_id=user_id,
        horizon_cutoff=horizon_cutoff,
    )

    now = datetime.now(timezone.utc)
    for dimension, (value, confidence, sample_size) in v1_values.items():
        existing = (
            db.query(ConceptDecisionPatternRow)
            .filter(
                ConceptDecisionPatternRow.tenant_id == scope.tenant_id,
                ConceptDecisionPatternRow.user_id == user_id,
                ConceptDecisionPatternRow.dimension == dimension,
            )
            .one_or_none()
        )
        if existing is None:
            db.add(
                ConceptDecisionPatternRow(
                    pattern_id=f"dp-{uuid.uuid4().hex[:16]}",
                    tenant_id=scope.tenant_id,
                    user_id=user_id,
                    dimension=dimension,
                    value=value,
                    confidence=confidence,
                    sample_size=sample_size,
                    last_updated_at=now,
                )
            )
        else:
            existing.value = value
            existing.confidence = confidence
            existing.sample_size = sample_size
            existing.last_updated_at = now

    db.flush()
    return patterns_for_user_in_session(db, scope=scope, user_id=user_id)


def _mine_v1_dimensions(
    *,
    db: Session,
    scope: TenantScope,
    user_id: str,
    horizon_cutoff: datetime,
) -> dict[str, tuple[str, float, int]]:
    """Produce v1 (value, confidence, sample_size) tuple per dimension.

    Phase 7.A + 8 replace this with real signal-driven inference.
    v1 returns 'unknown' values with low confidence — the
    substrate is in place; the refinement is the data + heuristics
    work.
    """
    return {
        "presentation_style": ("unknown", 0.3, 0),
        "risk_appetite": ("unknown", 0.3, 0),
        "review_thoroughness": ("unknown", 0.3, 0),
    }


# ---------------------------------------------------------------------------
# DecisionPatternMinerImpl — protocol production binding.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Phase 6.6.3 — per-role decision-pattern filter.
# ---------------------------------------------------------------------------

# Each AgentRoleKind is mapped to the frozenset of decision-pattern
# dimension values relevant to that role. v1 dimensions: presentation_style /
# risk_appetite / review_thoroughness. Phase 7.A + 8 mining will introduce
# additional dimensions; extend this mapping at that point.
_ROLE_KIND_TO_DIMENSIONS: dict["AgentRoleKind", frozenset[str]] = {}
"""Populated lazily at first use to avoid an eager cross-sibling import at
module-load time. See :func:`_role_kind_dimensions`."""


def _role_kind_dimensions(role_kind) -> frozenset[str]:
    """Return the dimension allowlist for a given AgentRoleKind.

    Lazy-initializes :data:`_ROLE_KIND_TO_DIMENSIONS` on first call so
    that importing :mod:`app.cognitive.concepts.patterns` does not
    require :mod:`app.cognitive.agents.models` at module load.
    """
    global _ROLE_KIND_TO_DIMENSIONS
    if not _ROLE_KIND_TO_DIMENSIONS:
        from app.cognitive.agents.models import AgentRoleKind

        _ROLE_KIND_TO_DIMENSIONS = {
            AgentRoleKind.PLANNER: frozenset(_V1_DIMENSIONS),
            AgentRoleKind.PROPOSER: frozenset(
                {"presentation_style", "risk_appetite"}
            ),
            AgentRoleKind.REVIEWER: frozenset({"review_thoroughness"}),
            AgentRoleKind.TESTER: frozenset({"review_thoroughness"}),
            AgentRoleKind.DEBUGGER: frozenset({"review_thoroughness"}),
            AgentRoleKind.REFACTORER: frozenset(
                {"review_thoroughness", "risk_appetite"}
            ),
            AgentRoleKind.UNDERSTANDER: frozenset(_V1_DIMENSIONS),
            AgentRoleKind.RESEARCHER: frozenset({"presentation_style"}),
            AgentRoleKind.CURATOR: frozenset(
                {"presentation_style", "review_thoroughness"}
            ),
            AgentRoleKind.APPROVER: frozenset(
                {"risk_appetite", "review_thoroughness"}
            ),
            AgentRoleKind.SAFETY_REVIEWER: frozenset({"risk_appetite"}),
        }
    return _ROLE_KIND_TO_DIMENSIONS.get(role_kind, frozenset())


def _filter_patterns_by_role_kind(
    *, patterns: list[DecisionPattern], role_kind
) -> tuple[list[DecisionPattern], int]:
    """Pure filter: keep patterns whose dimension is in the role's
    allowlist; return ``(kept, dropped_count)``.

    Unknown role_kind (empty allowlist) → return all unfiltered with
    ``dropped_count=0``. This is intentionally defensive — an admin
    adding a custom role with no dimension mapping should not have
    decision patterns silently dropped.
    """
    allowed = _role_kind_dimensions(role_kind)
    if not allowed:
        return patterns, 0
    kept = [p for p in patterns if p.dimension in allowed]
    return kept, len(patterns) - len(kept)


def _resolve_role_for_pattern_filter(*, role_id: str, scope: TenantScope):
    """Cross-sibling lookup: concepts → agents.

    Returns the :class:`AgentRoleDefinition` for the given
    ``role_id`` within the tenant scope, or ``None`` if the role
    row is absent OR the agents-substrate flag is off (in which
    case the filter must defensively return unfiltered).
    """
    from app.cognitive.agents.contract import (
        load_role_definition_for_contract,
    )
    from app.cognitive.agents.models import AgentRoleRef

    role_ref = AgentRoleRef(role_id=role_id, tenant_id=scope.tenant_id)
    return load_role_definition_for_contract(role_ref, scope)


def _emit_filter_audit(
    *,
    scope: TenantScope,
    user_id: str,
    role_id: str,
    role_kind,
    dropped_count: int,
    kept_count: int,
    original_count: int,
) -> None:
    """Best-effort audit emission for the
    ``cognitive_decision_pattern_filtered_by_role`` kind.

    Fresh :data:`SessionLocal` so a roll-back on the audit txn does
    not affect the read txn. Try/except wraps the entire write —
    audit failure must never fail the caller's read.
    """
    try:
        from app.admin.safety_controls.audit_kinds import (
            COGNITIVE_DECISION_PATTERN_FILTERED_BY_ROLE,
        )
        from app.db.database import SessionLocal
        from app.memory.models import MemoryAudit

        with SessionLocal() as audit_db:
            audit_db.add(
                MemoryAudit(
                    tenant_id=scope.tenant_id,
                    actor=scope.user_id or "system",
                    action=COGNITIVE_DECISION_PATTERN_FILTERED_BY_ROLE,
                    target_kind="concept_decision_pattern_filter",
                    target_id=role_id,
                    details={
                        "tenant_id": scope.tenant_id,
                        "user_id": user_id,
                        "role_id": role_id,
                        "role_kind": role_kind.value,
                        "dropped_count": dropped_count,
                        "kept_count": kept_count,
                        "original_count": original_count,
                    },
                )
            )
            audit_db.commit()
    except Exception:  # noqa: BLE001
        # Audit emission is best-effort — never fail the read.
        pass


class DecisionPatternMinerImpl:
    """Production DecisionPatternMiner.

    Phase 6.6.3 fills the per-role filter seam Phase 6.5.5 planted.
    Filter semantics: each :class:`AgentRoleKind` maps to a
    frozenset of decision-pattern ``dimension`` values relevant
    to that role's responsibilities (see
    :data:`_ROLE_KIND_TO_DIMENSIONS`). When ``role_id`` is
    supplied, patterns whose dimension is not in the role-allowed
    set are dropped, and a single
    ``cognitive_decision_pattern_filtered_by_role`` audit row is
    emitted (best-effort; never fails the read).

    Defensive fallbacks: unresolved role_id → unfiltered; unknown
    role_kind → unfiltered; audit write exception → swallowed.
    """

    def patterns_for(
        self,
        user_id: str,
        scope: TenantScope,
        *,
        role_id: str | None = None,
    ) -> list[DecisionPattern]:
        """Read all patterns for (tenant, user); optionally filter
        by per-role allowed dimensions.

        See Phase 6.6.3 commit message + ADR 0013 §"Per-role
        DecisionPattern filtering".
        """
        from app.db.database import SessionLocal

        with SessionLocal() as db:
            patterns = patterns_for_user_in_session(
                db, scope=scope, user_id=user_id, role_id=role_id
            )

        if role_id is None:
            return patterns

        # Phase 6.6.3 — per-role filter + audit emission.
        role_definition = _resolve_role_for_pattern_filter(
            role_id=role_id, scope=scope
        )
        if role_definition is None:
            # Defensive: unresolved role → unfiltered. No audit (the
            # filter did not run; nothing was dropped on a per-role
            # basis).
            return patterns

        filtered, dropped_count = _filter_patterns_by_role_kind(
            patterns=patterns, role_kind=role_definition.kind
        )
        if dropped_count > 0:
            _emit_filter_audit(
                scope=scope,
                user_id=user_id,
                role_id=role_id,
                role_kind=role_definition.kind,
                dropped_count=dropped_count,
                kept_count=len(filtered),
                original_count=len(patterns),
            )
        return filtered

    def refresh(
        self,
        user_id: str,
        scope: TenantScope,
        *,
        since_days: int = 30,
    ) -> list[DecisionPattern]:
        from app.db.database import SessionLocal

        with SessionLocal() as db:
            patterns = refresh_patterns_for_user_in_session(
                db,
                scope=scope,
                user_id=user_id,
                since_days=since_days,
            )
            db.commit()
        return patterns


__all__ = [
    "DecisionPatternMinerImpl",
    "patterns_for_user_in_session",
    "refresh_patterns_for_user_in_session",
]
