"""WP-13C — provider-neutral operational graph interface + PostgreSQL backend.

The interface (:class:`GraphStore`) is what business logic depends on; the
PostgreSQL adjacency implementation (:class:`PostgresGraphStore`) is the initial
backend, chosen because CI/deployment already run PostgreSQL and Microsoft
GraphRAG is banned. A different backend can be dropped in later without changing
callers.

Every operation is scoped by a :class:`GraphScope` (graph_namespace + tenant_id)
and filters on it **before** loading rows, so one Agent's graph can never be read
through another's namespace. Writes are idempotent (re-ingesting an unchanged
node is a no-op), de-duplicated by content hash, and conflict-preserving
(different content for the same node_key becomes a new ``claim_version``, never a
destructive overwrite). Traversal returns a continuation cursor so large
neighbourhoods page without silent truncation.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.db.database import SessionLocal
from app.db.knowledge_models import KnowledgeGraphEdgeRow, KnowledgeGraphNodeRow
from app.knowledge.db_authority import apply_knowledge_principal
from app.knowledge.domains import KnowledgeDomainScope
from sqlalchemy import func, select


@dataclass(frozen=True)
class GraphScope:
    """The mandatory isolation coordinates for every graph operation."""

    graph_namespace: str
    tenant_id: str
    domain_id: str

    def __post_init__(self) -> None:
        if not self.graph_namespace or not self.tenant_id or not self.domain_id:
            raise ValueError("GraphScope requires graph_namespace, tenant_id and domain_id")


@dataclass(frozen=True)
class GraphNode:
    node_key: str
    kind: str
    content: str
    attributes: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    confidence: str | None = None
    embedding_version: int | None = None


@dataclass(frozen=True)
class GraphEdge:
    edge_key: str
    src_node_key: str
    dst_node_key: str
    relation: str
    attributes: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StoredNode:
    id: int
    node_key: str
    kind: str
    content: str
    content_hash: str
    claim_version: int
    attributes: dict[str, Any]
    provenance: dict[str, Any]


@dataclass(frozen=True)
class UpsertResult:
    node: StoredNode
    created: bool  # a new row was written
    new_claim: bool  # a conflicting claim version was created


@dataclass(frozen=True)
class NeighborPage:
    edges: list[GraphEdge]
    next_cursor: int | None  # None => exhausted; never a silent truncation


def content_hash(kind: str, content: str) -> str:
    return hashlib.sha256(f"{kind}\x1f{content}".encode()).hexdigest()


class GraphStore(Protocol):
    """Provider-neutral operational graph. No vendor detail leaks through here."""

    def upsert_node(self, scope: GraphScope, node: GraphNode) -> UpsertResult: ...
    def get_node(self, scope: GraphScope, node_key: str) -> StoredNode | None: ...
    def claims_for(self, scope: GraphScope, node_key: str) -> list[StoredNode]: ...
    def upsert_edge(self, scope: GraphScope, edge: GraphEdge) -> bool: ...
    def neighbors(
        self, scope: GraphScope, node_key: str, *, cursor: int | None = None, limit: int = 100
    ) -> NeighborPage: ...
    def node_count(self, scope: GraphScope) -> int: ...
    def export_domain(self, scope: GraphScope) -> dict[str, Any]: ...
    def delete_domain(self, scope: GraphScope) -> int: ...


class PostgresGraphStore:
    """PostgreSQL adjacency implementation of :class:`GraphStore`."""

    def __init__(self, *, principal: KnowledgeDomainScope, session_factory=SessionLocal) -> None:
        self._sf = session_factory
        self._principal = principal

    def _bind(self, db) -> None:
        # The authenticated actor is constructor-bound by the composition root;
        # GraphScope names the target and must never grant authority to it.
        apply_knowledge_principal(db, self._principal)

    def _latest(self, db, scope: GraphScope, node_key: str) -> KnowledgeGraphNodeRow | None:
        # scope-before-load: filter namespace + tenant, then take the max claim
        return db.execute(
            select(KnowledgeGraphNodeRow)
            .where(
                KnowledgeGraphNodeRow.graph_namespace == scope.graph_namespace,
                KnowledgeGraphNodeRow.tenant_id == scope.tenant_id,
                KnowledgeGraphNodeRow.node_key == node_key,
            )
            .order_by(KnowledgeGraphNodeRow.claim_version.desc())
            .limit(1)
        ).scalar_one_or_none()

    @staticmethod
    def _to_stored(row: KnowledgeGraphNodeRow) -> StoredNode:
        return StoredNode(
            id=row.id,
            node_key=row.node_key,
            kind=row.kind,
            content=row.content,
            content_hash=row.content_hash,
            claim_version=row.claim_version,
            attributes=dict(row.attributes or {}),
            provenance=dict(row.provenance or {}),
        )

    def upsert_node(self, scope: GraphScope, node: GraphNode) -> UpsertResult:
        ch = content_hash(node.kind, node.content)
        with self._sf() as db:
            self._bind(db)
            latest = self._latest(db, scope, node.node_key)
            if latest is not None and latest.content_hash == ch:
                # idempotent + dedup: unchanged content is a no-op
                return UpsertResult(node=self._to_stored(latest), created=False, new_claim=False)
            version = 1 if latest is None else latest.claim_version + 1
            row = KnowledgeGraphNodeRow(
                graph_namespace=scope.graph_namespace,
                tenant_id=scope.tenant_id,
                domain_id=scope.domain_id,
                node_key=node.node_key,
                kind=node.kind,
                content=node.content,
                content_hash=ch,
                attributes=dict(node.attributes),
                provenance=dict(node.provenance),
                claim_version=version,
                confidence=node.confidence,
                embedding_version=node.embedding_version,
            )
            db.add(row)
            db.commit()
            db.refresh(row)
            return UpsertResult(node=self._to_stored(row), created=True, new_claim=(version > 1))

    def get_node(self, scope: GraphScope, node_key: str) -> StoredNode | None:
        with self._sf() as db:
            self._bind(db)
            row = self._latest(db, scope, node_key)
            return self._to_stored(row) if row is not None else None

    def claims_for(self, scope: GraphScope, node_key: str) -> list[StoredNode]:
        with self._sf() as db:
            self._bind(db)
            rows = (
                db.execute(
                    select(KnowledgeGraphNodeRow)
                    .where(
                        KnowledgeGraphNodeRow.graph_namespace == scope.graph_namespace,
                        KnowledgeGraphNodeRow.tenant_id == scope.tenant_id,
                        KnowledgeGraphNodeRow.node_key == node_key,
                    )
                    .order_by(KnowledgeGraphNodeRow.claim_version.asc())
                )
                .scalars()
                .all()
            )
            return [self._to_stored(r) for r in rows]

    def upsert_edge(self, scope: GraphScope, edge: GraphEdge) -> bool:
        with self._sf() as db:
            self._bind(db)
            existing = db.execute(
                select(KnowledgeGraphEdgeRow.id).where(
                    KnowledgeGraphEdgeRow.graph_namespace == scope.graph_namespace,
                    KnowledgeGraphEdgeRow.tenant_id == scope.tenant_id,
                    KnowledgeGraphEdgeRow.edge_key == edge.edge_key,
                )
            ).scalar_one_or_none()
            if existing is not None:
                return False  # idempotent: edge already present
            db.add(
                KnowledgeGraphEdgeRow(
                    graph_namespace=scope.graph_namespace,
                    tenant_id=scope.tenant_id,
                    domain_id=scope.domain_id,
                    edge_key=edge.edge_key,
                    src_node_key=edge.src_node_key,
                    dst_node_key=edge.dst_node_key,
                    relation=edge.relation,
                    attributes=dict(edge.attributes),
                    provenance=dict(edge.provenance),
                )
            )
            db.commit()
            return True

    def neighbors(
        self, scope: GraphScope, node_key: str, *, cursor: int | None = None, limit: int = 100
    ) -> NeighborPage:
        limit = max(1, min(limit, 1000))
        with self._sf() as db:
            self._bind(db)
            q = select(KnowledgeGraphEdgeRow).where(
                KnowledgeGraphEdgeRow.graph_namespace == scope.graph_namespace,
                KnowledgeGraphEdgeRow.tenant_id == scope.tenant_id,
                KnowledgeGraphEdgeRow.src_node_key == node_key,
            )
            if cursor is not None:
                q = q.where(KnowledgeGraphEdgeRow.id > cursor)
            q = q.order_by(KnowledgeGraphEdgeRow.id.asc()).limit(limit + 1)
            rows = db.execute(q).scalars().all()
            has_more = len(rows) > limit
            rows = rows[:limit]
            edges = [
                GraphEdge(
                    edge_key=r.edge_key,
                    src_node_key=r.src_node_key,
                    dst_node_key=r.dst_node_key,
                    relation=r.relation,
                    attributes=dict(r.attributes or {}),
                    provenance=dict(r.provenance or {}),
                )
                for r in rows
            ]
            next_cursor = rows[-1].id if (has_more and rows) else None
            return NeighborPage(edges=edges, next_cursor=next_cursor)

    def node_count(self, scope: GraphScope) -> int:
        with self._sf() as db:
            self._bind(db)
            return int(
                db.execute(
                    select(func.count(KnowledgeGraphNodeRow.id)).where(
                        KnowledgeGraphNodeRow.graph_namespace == scope.graph_namespace,
                        KnowledgeGraphNodeRow.tenant_id == scope.tenant_id,
                    )
                ).scalar_one()
            )

    def export_domain(self, scope: GraphScope) -> dict[str, Any]:
        with self._sf() as db:
            self._bind(db)
            nodes = (
                db.execute(
                    select(KnowledgeGraphNodeRow)
                    .where(
                        KnowledgeGraphNodeRow.graph_namespace == scope.graph_namespace,
                        KnowledgeGraphNodeRow.tenant_id == scope.tenant_id,
                    )
                    .order_by(KnowledgeGraphNodeRow.id.asc())
                )
                .scalars()
                .all()
            )
            edges = (
                db.execute(
                    select(KnowledgeGraphEdgeRow)
                    .where(
                        KnowledgeGraphEdgeRow.graph_namespace == scope.graph_namespace,
                        KnowledgeGraphEdgeRow.tenant_id == scope.tenant_id,
                    )
                    .order_by(KnowledgeGraphEdgeRow.id.asc())
                )
                .scalars()
                .all()
            )
            return {
                "graph_namespace": scope.graph_namespace,
                "domain_id": scope.domain_id,
                "nodes": [
                    {
                        "node_key": n.node_key,
                        "kind": n.kind,
                        "content": n.content,
                        "content_hash": n.content_hash,
                        "claim_version": n.claim_version,
                        "attributes": dict(n.attributes or {}),
                        "provenance": dict(n.provenance or {}),
                    }
                    for n in nodes
                ],
                "edges": [
                    {
                        "edge_key": e.edge_key,
                        "src": e.src_node_key,
                        "dst": e.dst_node_key,
                        "relation": e.relation,
                        "attributes": dict(e.attributes or {}),
                    }
                    for e in edges
                ],
            }

    def delete_domain(self, scope: GraphScope) -> int:
        with self._sf() as db:
            self._bind(db)
            nodes = (
                db.query(KnowledgeGraphNodeRow)
                .filter(
                    KnowledgeGraphNodeRow.graph_namespace == scope.graph_namespace,
                    KnowledgeGraphNodeRow.tenant_id == scope.tenant_id,
                )
                .delete(synchronize_session=False)
            )
            db.query(KnowledgeGraphEdgeRow).filter(
                KnowledgeGraphEdgeRow.graph_namespace == scope.graph_namespace,
                KnowledgeGraphEdgeRow.tenant_id == scope.tenant_id,
            ).delete(synchronize_session=False)
            db.commit()
            return int(nodes)


__all__ = [
    "GraphEdge",
    "GraphNode",
    "GraphScope",
    "GraphStore",
    "NeighborPage",
    "PostgresGraphStore",
    "StoredNode",
    "UpsertResult",
    "content_hash",
]
