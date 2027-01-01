"""Add the independently reversible WP-08 EP0 feature flag.

Revision ID: 0071_youtab_chat_ep0_flag
Revises: 0070_simorgh_brain_runtime
"""

from alembic import op

revision = "0071_youtab_chat_ep0_flag"
down_revision = "0070_simorgh_brain_runtime"
branch_labels = None
depends_on = None

_OLD_KNOWN_FLAG_NAMES: tuple[str, ...] = (
    "cognitive_architecture_intent_enabled",
    "cognitive_approval_enabled",
    "cognitive_code_indexing_enabled",
    "cognitive_concepts_enabled",
    "cognitive_constraint_aware_execution_enabled",
    "cognitive_learning_capture_enabled",
    "cognitive_loop_enabled",
    "cognitive_memory_adapter_enabled",
    "cognitive_planning_enabled",
    "cognitive_reflection_enabled",
    "cognitive_roles_enabled",
    "cognitive_semantic_build_graph_enabled",
    "cognitive_timeline_enabled",
    "safety_reviewer_auto_approve_enabled",
    "sovereignty_only",
    "youtab_chat_enabled",
)
_NEW_KNOWN_FLAG_NAMES: tuple[str, ...] = (
    *_OLD_KNOWN_FLAG_NAMES,
    "youtab_chat_ep0_enabled",
)


def _check_expression(names: tuple[str, ...]) -> str:
    quoted = ", ".join(f"'{name}'" for name in sorted(names))
    return f"flag_name IN ({quoted})"


def _replace_check(names: tuple[str, ...]) -> None:
    op.drop_constraint(
        "ck_cognitive_layer_flags_known_flag",
        "cognitive_layer_flags",
        type_="check",
    )
    op.create_check_constraint(
        "ck_cognitive_layer_flags_known_flag",
        "cognitive_layer_flags",
        _check_expression(names),
    )


def upgrade() -> None:
    _replace_check(_NEW_KNOWN_FLAG_NAMES)


def downgrade() -> None:
    # Refuse a rollback that would strand an enabled or disabled row outside
    # the restored CHECK; operators must remove the flag row deliberately.
    connection = op.get_bind()
    count = connection.exec_driver_sql(
        "SELECT COUNT(*) FROM cognitive_layer_flags " "WHERE flag_name = 'youtab_chat_ep0_enabled'"
    ).scalar_one()
    if count:
        raise RuntimeError("remove youtab_chat_ep0_enabled rows before downgrading 0071")
    _replace_check(_OLD_KNOWN_FLAG_NAMES)
