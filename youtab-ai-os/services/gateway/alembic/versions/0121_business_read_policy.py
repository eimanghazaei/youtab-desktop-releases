"""Default-off, version-bound Office business-read policy and tenant flag."""

import sqlalchemy as sa
from alembic import op

revision = "0121_business_read_policy"
down_revision = "0120_simorgh_inference_profile"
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
    "simorgh_inference_enabled",
    "sovereignty_only",
    "youtab_chat_enabled",
    "youtab_chat_ep0_enabled",
)
_NEW_KNOWN_FLAG_NAMES = (*_OLD, "simorgh_business_read_enabled")


def _replace_flags(names):
    expression = "flag_name IN (" + ", ".join(f"'{name}'" for name in sorted(names)) + ")"
    with op.batch_alter_table("cognitive_layer_flags") as batch:
        batch.drop_constraint("ck_cognitive_layer_flags_known_flag", type_="check")
        batch.create_check_constraint("ck_cognitive_layer_flags_known_flag", expression)


def upgrade():
    with op.batch_alter_table("workspaces") as batch:
        batch.add_column(
            sa.Column("business_read_enabled", sa.Boolean(), nullable=False, server_default=sa.false())
        )
        batch.add_column(sa.Column("business_read_policy_version", sa.Integer(), nullable=True))
        batch.create_check_constraint(
            "ck_workspaces_business_read_policy_version",
            "business_read_enabled = false OR business_read_policy_version >= 1",
        )
    _replace_flags(_NEW_KNOWN_FLAG_NAMES)


def downgrade():
    bind = op.get_bind()
    if bind.exec_driver_sql(
        "SELECT COUNT(*) FROM workspaces WHERE business_read_enabled = true "
        "OR business_read_policy_version IS NOT NULL"
    ).scalar_one() or bind.exec_driver_sql(
        "SELECT COUNT(*) FROM cognitive_layer_flags "
        "WHERE flag_name = 'simorgh_business_read_enabled'"
    ).scalar_one():
        raise RuntimeError("Revoke business-read policies and flag rows before downgrade")
    _replace_flags(_OLD)
    with op.batch_alter_table("workspaces") as batch:
        batch.drop_constraint("ck_workspaces_business_read_policy_version", type_="check")
        batch.drop_column("business_read_policy_version")
        batch.drop_column("business_read_enabled")
