"""WP-13 knowledge fabric: domains, grants, operational graph (nodes/edges).

Revision ID: 0103_knowledge_fabric
Revises: 0102_drop_agent_replay_log

Creates the four WP-13 tables (all namespace/isolation-scoped):
* ``knowledge_domain`` — WP-13A domain registry.
* ``knowledge_sharing_grant`` — WP-13F explicit federated-read grants.
* ``knowledge_graph_node`` / ``knowledge_graph_edge`` — WP-13C PostgreSQL-backed
  operational graph.

Additive only: the existing governed PostgreSQL Memory + Qdrant projection are
untouched, so owner-scoped cross-surface continuity is preserved.

Fail-closed downgrade: refuses to drop the graph tables while any node/edge
exists — an Agent's or Simorgh's knowledge is never silently destroyed by a
rollback. Remove the rows explicitly first if a downgrade is truly intended.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0103_knowledge_fabric"
down_revision = "0102_drop_agent_replay_log"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "knowledge_domain",
        sa.Column("domain_id", sa.String(96), primary_key=True),
        sa.Column("owner_type", sa.String(16), nullable=False),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("organization_id", sa.String(64), nullable=True),
        sa.Column("user_id", sa.String(64), nullable=True),
        sa.Column("project_id", sa.String(64), nullable=True),
        sa.Column("agent_id", sa.String(64), nullable=True),
        sa.Column("label", sa.String(128), nullable=False),
        sa.Column("graph_namespace", sa.String(256), nullable=False),
        sa.Column("vector_namespace", sa.String(256), nullable=False),
        sa.Column("embedding_space", sa.String(64), nullable=False),
        sa.Column("embedding_version", sa.Integer, nullable=False, server_default="1"),
        sa.Column("sharing_scope", sa.String(32), nullable=False),
        sa.Column("retention_class", sa.String(32), nullable=False),
        sa.Column("lifecycle_state", sa.String(16), nullable=False, server_default="active"),
        sa.Column("placement", sa.String(64), nullable=False, server_default="local"),
        sa.Column("sync_cursor", sa.String(128), nullable=True),
        sa.Column("provenance", sa.JSON, nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index("ix_knowledge_domain_tenant", "knowledge_domain", ["tenant_id"])
    op.create_index("ix_knowledge_domain_agent", "knowledge_domain", ["tenant_id", "agent_id"])
    op.create_index(
        "ux_knowledge_domain_graph_ns", "knowledge_domain", ["graph_namespace"], unique=True
    )
    op.create_index(
        "ux_knowledge_domain_vector_ns", "knowledge_domain", ["vector_namespace"], unique=True
    )

    op.create_table(
        "knowledge_sharing_grant",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("grant_id", sa.String(96), nullable=False),
        sa.Column(
            "source_domain_id",
            sa.String(96),
            sa.ForeignKey("knowledge_domain.domain_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("scope", sa.String(32), nullable=False),
        sa.Column("grantee_agent_id", sa.String(64), nullable=True),
        sa.Column("grantee_project_id", sa.String(64), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index("ux_knowledge_grant_id", "knowledge_sharing_grant", ["grant_id"], unique=True)
    op.create_index("ix_knowledge_grant_source", "knowledge_sharing_grant", ["source_domain_id"])
    op.create_index("ix_knowledge_grant_tenant", "knowledge_sharing_grant", ["tenant_id"])

    op.create_table(
        "knowledge_graph_node",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("graph_namespace", sa.String(256), nullable=False),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("domain_id", sa.String(96), nullable=False),
        sa.Column("node_key", sa.String(256), nullable=False),
        sa.Column("kind", sa.String(64), nullable=False),
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("attributes", sa.JSON, nullable=False),
        sa.Column("provenance", sa.JSON, nullable=False),
        sa.Column("claim_version", sa.Integer, nullable=False, server_default="1"),
        sa.Column("superseded_by_id", sa.Integer, nullable=True),
        sa.Column("confidence", sa.String(16), nullable=True),
        sa.Column("embedding_version", sa.Integer, nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index(
        "ux_knowledge_node_ns_key_ver",
        "knowledge_graph_node",
        ["graph_namespace", "node_key", "claim_version"],
        unique=True,
    )
    op.create_index("ix_knowledge_node_ns", "knowledge_graph_node", ["graph_namespace"])
    op.create_index(
        "ix_knowledge_node_ns_kind", "knowledge_graph_node", ["graph_namespace", "kind"]
    )
    op.create_index("ix_knowledge_node_tenant", "knowledge_graph_node", ["tenant_id"])

    op.create_table(
        "knowledge_graph_edge",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("graph_namespace", sa.String(256), nullable=False),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("domain_id", sa.String(96), nullable=False),
        sa.Column("edge_key", sa.String(256), nullable=False),
        sa.Column("src_node_key", sa.String(256), nullable=False),
        sa.Column("dst_node_key", sa.String(256), nullable=False),
        sa.Column("relation", sa.String(96), nullable=False),
        sa.Column("attributes", sa.JSON, nullable=False),
        sa.Column("provenance", sa.JSON, nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index(
        "ux_knowledge_edge_ns_key",
        "knowledge_graph_edge",
        ["graph_namespace", "edge_key"],
        unique=True,
    )
    op.create_index(
        "ix_knowledge_edge_src", "knowledge_graph_edge", ["graph_namespace", "src_node_key"]
    )
    op.create_index(
        "ix_knowledge_edge_dst", "knowledge_graph_edge", ["graph_namespace", "dst_node_key"]
    )
    op.create_index("ix_knowledge_edge_tenant", "knowledge_graph_edge", ["tenant_id"])


def downgrade() -> None:
    bind = op.get_bind()
    for tbl in ("knowledge_graph_node", "knowledge_graph_edge"):
        if sa.inspect(bind).has_table(tbl):
            n = bind.execute(sa.text(f"SELECT COUNT(*) FROM {tbl}")).scalar()  # noqa: S608 (fixed table names)
            if n:
                raise RuntimeError(
                    f"refusing to downgrade 0103: {n} row(s) in {tbl}; dropping it would "
                    "destroy Agent/Simorgh knowledge. Remove them explicitly first."
                )
    op.drop_table("knowledge_graph_edge")
    op.drop_table("knowledge_graph_node")
    op.drop_table("knowledge_sharing_grant")
    op.drop_table("knowledge_domain")
