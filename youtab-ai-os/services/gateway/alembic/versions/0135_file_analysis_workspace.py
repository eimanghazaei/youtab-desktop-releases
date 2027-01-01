"""Explicit owner assignment of uploaded file versions to workspaces."""

import sqlalchemy as sa
from alembic import op

revision = "0135_file_analysis_workspace"
down_revision = "0134_simorgh_reversal_observation"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("file_records", sa.Column("analysis_workspace_id", sa.String(128), nullable=True))
    op.add_column("file_records", sa.Column("analysis_sha256", sa.String(64), nullable=True))
    op.add_column("file_records", sa.Column("analysis_query", sa.String(2048), nullable=True))


def downgrade():
    op.drop_column("file_records", "analysis_query")
    op.drop_column("file_records", "analysis_sha256")
    op.drop_column("file_records", "analysis_workspace_id")
