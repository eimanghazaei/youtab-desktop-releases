"""Phase 6.7 Commit 6.7.2 Hotfix 6.7.2.4 — add cognitive_approval_enabled to flags CHECK.

**Why this migration exists.** The 2026-05-23 maxfail-disabled survey
caught real drift: ``app/cognitive/flags_registry.py:KNOWN_FLAG_NAMES``
has 14 entries (the Phase 6.7.2 commit added ``cognitive_approval_enabled``)
but migration 0022's CHECK constraint ``ck_cognitive_layer_flags_known_flag``
only allows the original 13 names. Concretely: any INSERT with
``flag_name='cognitive_approval_enabled'`` is rejected by the DB CHECK
constraint → no tenant can enable the approval workflow → the entire
Phase 6.7.2 feature ships dormant and undeployable.

Detected by ``tests/cognitive/test_flags_registry.py::test_registry_and_migration_agree``
(which was masked behind ``--maxfail=3`` until the survey).

**The fix.** Drop the 13-name CHECK; re-create with the 14-name list
(including ``cognitive_approval_enabled``). The list is sorted so the
SQL expression text is stable across re-runs and matches the ORM-side
constraint built by ``app.db.cognitive_models._known_flag_check_expression``
(which reads the same 14-name registry at import time, also sorted).

**SQL safety:** uses only ``op.drop_constraint`` + ``op.create_check_constraint``
— NO raw ``op.execute()``. The constant flag list is hand-coded in this
module from :data:`app.cognitive.flags_registry.KNOWN_FLAG_NAMES`,
never user input.

**Data safety:** the new CHECK is a strict SUPERSET of the old (14 ⊇ 13).
Every existing row satisfied the old CHECK and therefore satisfies the
new one. Zero rows can be invalidated by this migration.

**Lock semantics:** Postgres briefly acquires ACCESS EXCLUSIVE on
``cognitive_layer_flags`` during ``drop_constraint`` + ``create_check_constraint``.
The table is small (one row per (tenant, set-flag) tuple — production
size measured in tens to low hundreds across all tenants); the lock
duration is sub-second. Safe to run during normal operations.

**Reversibility:** ``downgrade()`` drops the 14-name CHECK and re-creates
the 13-name CHECK. If any production rows with
``flag_name='cognitive_approval_enabled'`` exist at downgrade time,
``create_check_constraint`` will FAIL with a check_violation because those
rows would violate the restored CHECK. This is deliberate fail-loud:
operators who need to downgrade past 0030 must first DELETE such rows
(or risk silent approval-workflow flag deletion). Documented in
``downgrade()`` itself.

Per Commit 0.1 ratchet (task #58), MUST be exercised via
``scripts/ops/dry_run_0030_on_vps.sh`` against the production-schema
sandbox before push.

Revision ID: 0030_flags_approval_check_add
Revises: 0029_checkpoint_timeout
Create Date: 2026-05-23
"""
from __future__ import annotations

from alembic import op


revision = "0030_flags_approval_check_add"
down_revision = "0029_checkpoint_timeout"
branch_labels = None
depends_on = None


# Mirrors app.cognitive.flags_registry.KNOWN_FLAG_NAMES at the time of
# this migration (14 entries — 10 Phase 6.0 + 3 addendum 6.0.0.2 + 1
# Phase 6.7.2 approval). Update both in lockstep.
# Property test tests/cognitive/test_flags_registry.py asserts equality
# between the registry, the ORM, and this migration.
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
)

# The pre-0030 (migration 0022) 13-name list — used by downgrade() to
# restore the prior CHECK. Mirror of the original 0022 tuple.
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
)


def _check_expression(names: tuple[str, ...]) -> str:
    """Build ``flag_name IN ('a', 'b', ...)`` SQL expression.

    Sorted so the generated SQL text is stable across re-runs and
    matches the ORM-side ``_known_flag_check_expression`` ordering
    (cognitive_models.py:44 also calls ``sorted(KNOWN_FLAG_NAMES)``).
    Values are hand-coded constants in this module; no user input.
    """
    quoted = ", ".join(f"'{n}'" for n in sorted(names))
    return f"flag_name IN ({quoted})"


def upgrade() -> None:
    # 1. Drop the existing 13-name CHECK constraint (from migration 0022).
    op.drop_constraint(
        "ck_cognitive_layer_flags_known_flag",
        "cognitive_layer_flags",
        type_="check",
    )
    # 2. Re-create with the 14-name list including cognitive_approval_enabled.
    #    Strict superset (14 ⊇ 13) — no existing row can be invalidated.
    op.create_check_constraint(
        "ck_cognitive_layer_flags_known_flag",
        "cognitive_layer_flags",
        _check_expression(_NEW_KNOWN_FLAG_NAMES),
    )


def downgrade() -> None:
    """Reverse the upgrade.

    NOTE: if any tenant rows with ``flag_name='cognitive_approval_enabled'``
    exist at downgrade time, ``create_check_constraint`` will FAIL because
    those rows would violate the restored 13-name CHECK. Operators must
    delete such rows BEFORE downgrading. The expected pre-downgrade cleanup is:

        DELETE FROM cognitive_layer_flags
         WHERE flag_name = 'cognitive_approval_enabled';

    This is a deliberate fail-loud — we would rather block the downgrade
    than silently delete approval-workflow flag rows. Operators who
    actually need to downgrade past 0030 must plan the row deletion
    explicitly.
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
