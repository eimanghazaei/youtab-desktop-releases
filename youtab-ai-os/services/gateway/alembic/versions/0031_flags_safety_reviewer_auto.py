"""Phase 6.7 Commit 6.7.3.0 — add safety_reviewer_auto_approve_enabled to flags CHECK.

**Why this migration exists.** Phase 6.7.3 ships ``SafetyReviewerAutoDecider``
with operator-locked Q1-A 3-gate auto-approval (per-tenant flag + warning-only
severity + REVERSIBLE step). The first gate reads a NEW per-tenant flag
``safety_reviewer_auto_approve_enabled`` from ``cognitive_layer_flags``.
Without this migration extending the CHECK constraint to include the new
name, no tenant can ever INSERT a row with
``flag_name='safety_reviewer_auto_approve_enabled'`` → the auto-decider
ships dormant forever for every tenant.

This is the **same defect class** caught + fixed by migration 0030 for
``cognitive_approval_enabled`` (the WAVE 0 release-blocker uncovered by the
2026-05-23 maxfail-disabled survey). Landing this migration ahead of the
Phase 6.7.3 production class is the discipline that prevents replaying that
defect.

**The fix.** Drop the existing 14-name CHECK; re-create with the 15-name
list (adding ``safety_reviewer_auto_approve_enabled``). Sorted SQL text for
stability across re-runs and parity with the ORM-side
``_known_flag_check_expression`` (which also sorts).

**SQL safety:** uses only ``op.drop_constraint`` + ``op.create_check_constraint``
— NO raw ``op.execute()``. Constant flag list is hand-coded; no user input.

**Data safety:** the new CHECK is a strict SUPERSET of the old (15 ⊇ 14).
Every existing row satisfied the old CHECK and therefore satisfies the new
one. Zero rows invalidatable.

**Lock semantics:** Postgres briefly acquires ACCESS EXCLUSIVE on
``cognitive_layer_flags`` during ``drop_constraint`` + ``create_check_constraint``.
The table is small (one row per (tenant, set-flag) tuple); lock duration
sub-second. Safe to run during normal operations.

**Reversibility:** ``downgrade()`` drops the 15-name CHECK and re-creates the
14-name CHECK. If any production rows with
``flag_name='safety_reviewer_auto_approve_enabled'`` exist at downgrade time,
``create_check_constraint`` will FAIL with a check_violation. This is the
deliberate fail-loud pattern from migration 0030 — operators who need to
downgrade past 0031 must first DELETE such rows (or risk silent auto-approver
flag deletion).

Per Commit 0.1 ratchet (task #58), MUST be exercised via
``scripts/ops/dry_run_0031_on_vps.sh`` against the production-schema
sandbox before push.

Revision ID: 0031_flags_safety_reviewer_auto
Revises: 0030_flags_approval_check_add
Create Date: 2026-05-24
"""
from __future__ import annotations

from alembic import op


revision = "0031_flags_safety_reviewer_auto"
down_revision = "0030_flags_approval_check_add"
branch_labels = None
depends_on = None


# Mirrors app.cognitive.flags_registry.KNOWN_FLAG_NAMES at the time of this
# migration (15 entries — 10 Phase 6.0 + 3 addendum 6.0.0.2 + 1 Phase 6.7.2
# approval + 1 Phase 6.7.3 safety-reviewer auto-approve). Update both in
# lockstep. Property test tests/cognitive/test_flags_registry.py asserts
# equality between the registry, the ORM, and this migration.
_NEW_KNOWN_FLAG_NAMES: tuple[str, ...] = (
    # Phase 6.0 design doc §3 — original 10.
    "cognitive_memory_adapter_enabled",
    "cognitive_timeline_enabled",
    "cognitive_concepts_enabled",
    "cognitive_loop_enabled",
    "cognitive_roles_enabled",
    "cognitive_learning_capture_enabled",
    "cognitive_reflection_enabled",
    "cognitive_planning_enabled",
    "sovereignty_only",
    "cognitive_code_indexing_enabled",
    # Addendum 6.0.0.2 — 3 new Tier-1 load-bearing siblings.
    "cognitive_semantic_build_graph_enabled",
    "cognitive_architecture_intent_enabled",
    "cognitive_constraint_aware_execution_enabled",
    # Phase 6.7 Commit 6.7.2 — approval-workflow substrate.
    "cognitive_approval_enabled",
    # Phase 6.7 Commit 6.7.3 — SafetyReviewerAutoDecider per-tenant auto-approve gate.
    # Default false (dormant). When True AND warning-only-severity gate
    # passes AND REVERSIBLE-step gate passes, SafetyReviewerAutoDecider
    # writes an approval_decision row with
    # decision='auto_approved_by_safety_reviewer' instead of escalating
    # to the human queue. Operator-locked Q1-A gate-1 of 3.
    "safety_reviewer_auto_approve_enabled",
)

# The pre-0031 (migration 0030) 14-name list — used by downgrade() to restore
# the prior CHECK. Mirror of the 0030 _NEW_KNOWN_FLAG_NAMES tuple.
_OLD_KNOWN_FLAG_NAMES: tuple[str, ...] = (
    "cognitive_memory_adapter_enabled",
    "cognitive_timeline_enabled",
    "cognitive_concepts_enabled",
    "cognitive_loop_enabled",
    "cognitive_roles_enabled",
    "cognitive_learning_capture_enabled",
    "cognitive_reflection_enabled",
    "cognitive_planning_enabled",
    "sovereignty_only",
    "cognitive_code_indexing_enabled",
    "cognitive_semantic_build_graph_enabled",
    "cognitive_architecture_intent_enabled",
    "cognitive_constraint_aware_execution_enabled",
    "cognitive_approval_enabled",
)


def _check_expression(names: tuple[str, ...]) -> str:
    """Build ``flag_name IN ('a', 'b', ...)`` SQL expression.

    Sorted so generated SQL text is stable across re-runs and matches the
    ORM-side ``_known_flag_check_expression`` ordering (cognitive_models.py
    also calls ``sorted(KNOWN_FLAG_NAMES)``). Values are hand-coded constants
    in this module; no user input.
    """
    quoted = ", ".join(f"'{n}'" for n in sorted(names))
    return f"flag_name IN ({quoted})"


def upgrade() -> None:
    # 1. Drop the existing 14-name CHECK constraint (from migration 0030).
    op.drop_constraint(
        "ck_cognitive_layer_flags_known_flag",
        "cognitive_layer_flags",
        type_="check",
    )
    # 2. Re-create with the 15-name list including safety_reviewer_auto_approve_enabled.
    #    Strict superset (15 ⊇ 14) — no existing row can be invalidated.
    op.create_check_constraint(
        "ck_cognitive_layer_flags_known_flag",
        "cognitive_layer_flags",
        _check_expression(_NEW_KNOWN_FLAG_NAMES),
    )


def downgrade() -> None:
    """Reverse the upgrade.

    NOTE: if any tenant rows with
    ``flag_name='safety_reviewer_auto_approve_enabled'`` exist at downgrade
    time, ``create_check_constraint`` will FAIL because those rows would
    violate the restored 14-name CHECK. Operators must delete such rows
    BEFORE downgrading:

        DELETE FROM cognitive_layer_flags
         WHERE flag_name = 'safety_reviewer_auto_approve_enabled';

    Deliberate fail-loud (same pattern as migration 0030) — we would rather
    block the downgrade than silently delete safety-reviewer-auto-approve
    flag rows.
    """
    op.drop_constraint(
        "ck_cognitive_layer_flags_known_flag",
        "cognitive_layer_flags",
        type_="check",
    )
    op.create_check_constraint(
        "ck_cognitive_layer_flags_known_flag",
        "cognitive_layer_flags",
        _check_expression(_OLD_KNOWN_FLAG_NAMES),
    )
