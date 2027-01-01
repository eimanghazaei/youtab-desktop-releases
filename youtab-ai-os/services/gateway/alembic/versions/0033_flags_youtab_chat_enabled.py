"""Phase 7.U Commit 7.U.1 — add youtab_chat_enabled to flags CHECK.

Phase 7.U.1 ships the youtab_chat Layer 1 substrate (migration 0032 +
ORM + flag registration + module skeleton). The flag
``youtab_chat_enabled`` gates the dormant-by-flag behavior of the
endpoint that lands in 7.U.3: when False, the endpoint short-circuits
with HTTP 503 + ``type_slug: youtab_chat/disabled``; when True, the
endpoint constructs RoutingContext + calls DefaultModelSelector.select()
+ dispatches to the EXECUTORS registry.

Without this migration extending the CHECK constraint to include the
new name, no tenant can ever INSERT a row with
``flag_name='youtab_chat_enabled'`` → the Layer-1 substrate ships
dormant forever for every tenant.

Same defect class fixed by 0030 (cognitive_approval_enabled) and 0031
(safety_reviewer_auto_approve_enabled). Landing this migration
alongside the table-creation migration 0032 in Phase 7.U.1 prevents
replaying the WAVE 0 release-blocker pattern.

**The fix.** Drop the existing 15-name CHECK (created by migration
0031); re-create with the 16-name list (adding ``youtab_chat_enabled``).
Sorted SQL text for stability across re-runs and parity with the
ORM-side ``_known_flag_check_expression`` (which also sorts).

**SQL safety:** uses only ``op.drop_constraint`` +
``op.create_check_constraint`` — NO raw ``op.execute()``. Constant flag
list is hand-coded; no user input.

**Data safety:** the new CHECK is a strict SUPERSET of the old (16 ⊇ 15).
Every existing row satisfied the old CHECK and therefore satisfies the
new one. Zero rows invalidatable.

**Lock semantics:** Postgres briefly acquires ACCESS EXCLUSIVE on
``cognitive_layer_flags`` during ``drop_constraint`` +
``create_check_constraint``. The table is small (one row per (tenant,
set-flag) tuple); lock duration sub-second.

**Reversibility:** ``downgrade()`` drops the 16-name CHECK and
re-creates the 15-name CHECK. If any production rows with
``flag_name='youtab_chat_enabled'`` exist at downgrade time,
``create_check_constraint`` will FAIL with a check_violation. This is
the deliberate fail-loud pattern from 0030/0031 — operators who need
to downgrade past 0033 must first DELETE such rows:

    DELETE FROM cognitive_layer_flags
     WHERE flag_name = 'youtab_chat_enabled';

Per Commit 0.1 ratchet (task #58), MUST be exercised via
``scripts/ops/dry_run_0033_on_vps.sh`` against the production-schema
sandbox before push.

Revision ID: 0033_flags_youtab_chat_enabled
Revises: 0032_youtab_chat_layer1_tables
Create Date: 2026-05-28
"""
from __future__ import annotations

from alembic import op


revision = "0033_flags_youtab_chat_enabled"
down_revision = "0032_youtab_chat_layer1_tables"
branch_labels = None
depends_on = None


# Mirrors app.cognitive.flags_registry.KNOWN_FLAG_NAMES at the time of
# this migration (16 entries — 15 from 0031 + 1 new Phase 7.U.1
# youtab_chat). Property test tests/cognitive/test_flags_registry.py
# asserts equality between the registry, the ORM, and this migration
# (via discovery-based loader that finds the latest migration
# containing _NEW_KNOWN_FLAG_NAMES + the CHECK constraint marker).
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
    # Phase 6.7 Commit 6.7.3 — SafetyReviewerAutoDecider Q1-A gate-1 of 3.
    "safety_reviewer_auto_approve_enabled",
    # Phase 7.U Commit 7.U.1 — youtab_chat Layer 1 substrate gate.
    # Default False (dormant). Gates POST /v1/youtab_chat (lands 7.U.3):
    # when False, short-circuits with HTTP 503 + type_slug='youtab_chat/disabled'.
    # When True, the endpoint runs the six-tuple RoutingContext +
    # DefaultModelSelector.select() + EXECUTORS-registry dispatch path.
    "youtab_chat_enabled",
)

# The pre-0033 (migration 0031) 15-name list — used by downgrade() to
# restore the prior CHECK. Mirror of the 0031 _NEW_KNOWN_FLAG_NAMES.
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
    "safety_reviewer_auto_approve_enabled",
)


def _check_expression(names: tuple[str, ...]) -> str:
    """Build ``flag_name IN ('a', 'b', ...)`` SQL expression.

    Sorted so generated SQL text is stable across re-runs and matches
    the ORM-side ``_known_flag_check_expression`` ordering. Values are
    hand-coded constants in this module; no user input.
    """
    quoted = ", ".join(f"'{n}'" for n in sorted(names))
    return f"flag_name IN ({quoted})"


def upgrade() -> None:
    # 1. Drop the existing 15-name CHECK constraint (from migration 0031).
    op.drop_constraint(
        "ck_cognitive_layer_flags_known_flag",
        "cognitive_layer_flags",
        type_="check",
    )
    # 2. Re-create with the 16-name list including youtab_chat_enabled.
    #    Strict superset (16 ⊇ 15) — no existing row can be invalidated.
    op.create_check_constraint(
        "ck_cognitive_layer_flags_known_flag",
        "cognitive_layer_flags",
        _check_expression(_NEW_KNOWN_FLAG_NAMES),
    )


def downgrade() -> None:
    """Reverse the upgrade.

    NOTE: if any tenant rows with ``flag_name='youtab_chat_enabled'``
    exist at downgrade time, ``create_check_constraint`` will FAIL
    because those rows would violate the restored 15-name CHECK.
    Operators must delete such rows BEFORE downgrading:

        DELETE FROM cognitive_layer_flags
         WHERE flag_name = 'youtab_chat_enabled';

    Deliberate fail-loud (same pattern as 0030/0031) — we would rather
    block the downgrade than silently delete youtab_chat_enabled flag
    rows.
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
