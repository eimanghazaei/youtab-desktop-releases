"""Permit the default-off canonical inference flag; activate no tenant."""

from alembic import op

revision = "0120_simorgh_inference_profile"
down_revision = "0119_contribution_sequence"
branch_labels = None
depends_on = None

_OLD = (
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
    "youtab_chat_ep0_enabled",
)
_NEW_KNOWN_FLAG_NAMES = (*_OLD, "simorgh_inference_enabled")


def _replace(names):
    expression = "flag_name IN (" + ", ".join(f"'{name}'" for name in sorted(names)) + ")"
    with op.batch_alter_table("cognitive_layer_flags") as batch:
        batch.drop_constraint("ck_cognitive_layer_flags_known_flag", type_="check")
        batch.create_check_constraint("ck_cognitive_layer_flags_known_flag", expression)


def upgrade():
    _replace(_NEW_KNOWN_FLAG_NAMES)


def downgrade():
    count = (
        op.get_bind()
        .exec_driver_sql(
            "SELECT COUNT(*) FROM cognitive_layer_flags WHERE flag_name = 'simorgh_inference_enabled'"
        )
        .scalar_one()
    )
    if count:
        raise RuntimeError("Remove simorgh_inference_enabled rows explicitly before downgrade")
    _replace(_OLD)
