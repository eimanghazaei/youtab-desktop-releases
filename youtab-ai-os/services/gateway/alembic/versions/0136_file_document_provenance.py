"""Bind existing uploads to derived parse versions and governed RAG sources."""

import sqlalchemy as sa
from alembic import op

revision = "0136_file_document_provenance"
down_revision = "0135_file_analysis_workspace"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("file_records", sa.Column("document_extraction", sa.JSON(), nullable=True))
    op.add_column("file_records", sa.Column("analysis_extraction_sha256", sa.String(64), nullable=True))
    op.add_column("file_records", sa.Column("rag_memory_id", sa.String(64), nullable=True))


def downgrade():
    # Downgrade requires the owning report's export/retention procedure first.
    op.drop_column("file_records", "rag_memory_id")
    op.drop_column("file_records", "analysis_extraction_sha256")
    op.drop_column("file_records", "document_extraction")
