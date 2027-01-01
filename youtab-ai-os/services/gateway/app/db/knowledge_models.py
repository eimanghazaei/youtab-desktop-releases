"""Persistence for the WP-13 knowledge fabric.

Four tables, all scoped by the WP-13A isolation keys so every Agent and Simorgh
domain is independently owned, queryable, exportable and deletable while sharing
one PostgreSQL deployment (independence is structural, not one-DB-per-agent):

* ``knowledge_domain`` — the domain registry (WP-13A persistence).
* ``knowledge_sharing_grant`` — explicit, revocable federated-read grants.
* ``knowledge_graph_node`` — operational graph nodes (WP-13C), namespace-scoped.
* ``knowledge_graph_edge`` — operational graph edges (WP-13C), namespace-scoped.

The graph backend is PostgreSQL adjacency (constraint-driven: CI provides
PostgreSQL; there is no graph service and Microsoft GraphRAG is banned). It sits
behind the provider-neutral ``app.knowledge.graph_store.GraphStore`` interface so
the backend can later be replaced without touching business logic.

Idempotency + dedup: ``(graph_namespace, node_key)`` is unique; re-ingesting the
same logical node updates in place, and ``content_hash`` lets a caller detect an
unchanged payload. Conflicting knowledge is preserved as *versioned claims*
(``claim_version`` + ``superseded_by_id``), never destructively overwritten.
"""

from __future__ import annotations

from app.db.database import Base
from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)


class KnowledgeDomainRow(Base):
    """WP-13A domain registry row. One per independently-owned knowledge domain."""

    __tablename__ = "knowledge_domain"

    domain_id = Column(String(96), primary_key=True)
    owner_type = Column(String(16), nullable=False)  # simorgh|agent|owner_memory
    tenant_id = Column(String(64), nullable=False)
    organization_id = Column(String(64), nullable=True)
    user_id = Column(String(64), nullable=True)
    project_id = Column(String(64), nullable=True)
    agent_id = Column(String(64), nullable=True)
    label = Column(String(128), nullable=False)
    graph_namespace = Column(String(256), nullable=False)
    vector_namespace = Column(String(256), nullable=False)
    embedding_space = Column(String(64), nullable=False)
    embedding_version = Column(Integer, nullable=False, server_default="1")
    sharing_scope = Column(String(32), nullable=False)
    retention_class = Column(String(32), nullable=False)
    lifecycle_state = Column(String(16), nullable=False, server_default="active")
    placement = Column(String(64), nullable=False, server_default="local")
    sync_cursor = Column(String(128), nullable=True)
    provenance = Column(JSON, default=dict, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    __table_args__ = (
        Index("ix_knowledge_domain_tenant", "tenant_id"),
        Index("ix_knowledge_domain_agent", "tenant_id", "agent_id"),
        Index("ux_knowledge_domain_graph_ns", "graph_namespace", unique=True),
        Index("ux_knowledge_domain_vector_ns", "vector_namespace", unique=True),
    )


class KnowledgeSharingGrantRow(Base):
    """An explicit, revocable authorization for a reader to federate-read a domain."""

    __tablename__ = "knowledge_sharing_grant"

    id = Column(Integer, primary_key=True, autoincrement=True)
    grant_id = Column(String(96), nullable=False)
    source_domain_id = Column(
        String(96), ForeignKey("knowledge_domain.domain_id", ondelete="CASCADE"), nullable=False
    )
    tenant_id = Column(String(64), nullable=False)
    scope = Column(String(32), nullable=False)  # SharingScope value
    grantee_agent_id = Column(String(64), nullable=True)
    grantee_project_id = Column(String(64), nullable=True)
    expires_at = Column(DateTime(timezone=True), nullable=True)
    # Trigger-maintained projection of the canonical source-domain authority.
    # Application code never supplies these values; 0109 binds them before
    # RLS evaluates the inserted grant.
    source_owner_type = Column(String(16), nullable=False)
    source_organization_id = Column(String(64), nullable=True)
    source_user_id = Column(String(64), nullable=True)
    source_project_id = Column(String(64), nullable=True)
    source_agent_id = Column(String(64), nullable=True)
    revoked_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        Index("ux_knowledge_grant_id", "grant_id", unique=True),
        Index("ix_knowledge_grant_source", "source_domain_id"),
        Index("ix_knowledge_grant_tenant", "tenant_id"),
    )


class KnowledgeGraphNodeRow(Base):
    """A node in an Agent's or Simorgh's operational graph (WP-13C).

    Namespace-scoped: every read filters ``graph_namespace`` (+ tenant) before
    loading. ``node_key`` is the caller's stable logical id; ``(graph_namespace,
    node_key, claim_version)`` is unique so re-ingest is idempotent and a
    conflicting claim is a new version rather than an overwrite.
    """

    __tablename__ = "knowledge_graph_node"

    id = Column(Integer, primary_key=True, autoincrement=True)
    graph_namespace = Column(String(256), nullable=False)
    tenant_id = Column(String(64), nullable=False)
    domain_id = Column(String(96), nullable=False)
    node_key = Column(String(256), nullable=False)
    kind = Column(String(64), nullable=False)
    content = Column(Text, nullable=False)
    content_hash = Column(String(64), nullable=False)
    attributes = Column(JSON, default=dict, nullable=False)
    provenance = Column(JSON, default=dict, nullable=False)
    claim_version = Column(Integer, nullable=False, server_default="1")
    superseded_by_id = Column(Integer, nullable=True)
    confidence = Column(String(16), nullable=True)
    embedding_version = Column(Integer, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        Index(
            "ux_knowledge_node_ns_key_ver",
            "graph_namespace",
            "node_key",
            "claim_version",
            unique=True,
        ),
        Index("ix_knowledge_node_ns", "graph_namespace"),
        Index("ix_knowledge_node_ns_kind", "graph_namespace", "kind"),
        Index("ix_knowledge_node_tenant", "tenant_id"),
    )


class KnowledgeGraphEdgeRow(Base):
    """A directed, provenance-carrying edge between two nodes in one namespace."""

    __tablename__ = "knowledge_graph_edge"

    id = Column(Integer, primary_key=True, autoincrement=True)
    graph_namespace = Column(String(256), nullable=False)
    tenant_id = Column(String(64), nullable=False)
    domain_id = Column(String(96), nullable=False)
    edge_key = Column(String(256), nullable=False)
    src_node_key = Column(String(256), nullable=False)
    dst_node_key = Column(String(256), nullable=False)
    relation = Column(String(96), nullable=False)
    attributes = Column(JSON, default=dict, nullable=False)
    provenance = Column(JSON, default=dict, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        Index("ux_knowledge_edge_ns_key", "graph_namespace", "edge_key", unique=True),
        Index("ix_knowledge_edge_src", "graph_namespace", "src_node_key"),
        Index("ix_knowledge_edge_dst", "graph_namespace", "dst_node_key"),
        Index("ix_knowledge_edge_tenant", "tenant_id"),
    )


class KnowledgeSyncEventRow(Base):
    """WP-13E — durable federation/sharing lineage for idempotency, crash-safe
    resume, deduplication and loop prevention.

    Loop prevention is *durable*, not an in-memory visited set: ``lineage`` records
    every domain a shared item has already traversed (origin → hops → current), so
    a propagation back into a domain already in the lineage is refused after a
    process restart too. ``idempotency_key`` is unique so re-delivering the same
    sharing effect is a no-op; ``(event_id, current_domain_id)`` is unique so the
    same logical item reaches one domain exactly once.
    """

    __tablename__ = "knowledge_sync_event"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(String(128), nullable=False)  # stable, content-derived
    idempotency_key = Column(String(160), nullable=False)
    tenant_id = Column(String(64), nullable=False)
    origin_domain_id = Column(String(96), nullable=False)
    current_domain_id = Column(String(96), nullable=False)
    source_hash = Column(String(64), nullable=False)
    lineage = Column(JSON, default=list, nullable=False)  # ordered list of domain_ids
    grant_version = Column(Integer, nullable=True)
    embedding_version = Column(Integer, nullable=True)
    claim_version = Column(Integer, nullable=False, server_default="1")
    tombstone = Column(Boolean, nullable=False, server_default="false")
    sync_cursor = Column(String(128), nullable=True)
    retry_count = Column(Integer, nullable=False, server_default="0")
    state = Column(String(16), nullable=False, server_default="applied")  # pending|applied|failed
    detail = Column(JSON, default=dict, nullable=False)  # provenance, no raw secrets
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    __table_args__ = (
        Index("ux_knowledge_sync_idem", "idempotency_key", unique=True),
        Index("ux_knowledge_sync_event_domain", "event_id", "current_domain_id", unique=True),
        Index("ix_knowledge_sync_origin", "origin_domain_id"),
        Index("ix_knowledge_sync_current", "current_domain_id"),
        Index("ix_knowledge_sync_tenant", "tenant_id"),
    )


class KnowledgeAuditEventRow(Base):
    """WP-13F — durable, structured audit of every knowledge-fabric decision.

    Records domain creation, ingestion, sharing, query, *denied* access, grant
    create/revoke, export, migration, deletion, sync failure, reconciliation and
    embedding migration. Carries no raw secrets and no unbounded source bodies —
    only bounded identifiers and a decision/reason.
    """

    __tablename__ = "knowledge_audit_event"

    id = Column(Integer, primary_key=True, autoincrement=True)
    audit_id = Column(String(96), nullable=False)
    action = Column(String(48), nullable=False)
    decision = Column(String(16), nullable=False)  # allow|deny|ok|error
    reason = Column(String(256), nullable=True)
    tenant_id = Column(String(64), nullable=False)
    actor_owner_type = Column(String(16), nullable=True)
    actor_agent_id = Column(String(64), nullable=True)
    actor_user_id = Column(String(64), nullable=True)
    source_domain_id = Column(String(96), nullable=True)
    detail = Column(JSON, default=dict, nullable=False)  # bounded, secret-free
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        Index("ux_knowledge_audit_id", "audit_id", unique=True),
        Index("ix_knowledge_audit_tenant", "tenant_id"),
        Index("ix_knowledge_audit_action", "action"),
        Index("ix_knowledge_audit_source", "source_domain_id"),
    )


__all__ = [
    "KnowledgeAuditEventRow",
    "KnowledgeDomainRow",
    "KnowledgeGraphEdgeRow",
    "KnowledgeGraphNodeRow",
    "KnowledgeSharingGrantRow",
    "KnowledgeSyncEventRow",
]
