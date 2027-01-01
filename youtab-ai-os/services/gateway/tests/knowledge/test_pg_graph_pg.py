"""WP-13C real-PostgreSQL proofs for the operational graph backend.

Runs only under CI with a PostgreSQL DATABASE_URL. Proves namespace independence
(one Agent cannot read another's graph), idempotent + de-duplicated ingestion,
conflict-preserving versioned claims, traversal with continuation (no silent
truncation), and domain export/delete.
"""

from __future__ import annotations

import os
import uuid

import pytest
from app.db.database import SessionLocal, engine
from app.db.knowledge_models import KnowledgeGraphEdgeRow, KnowledgeGraphNodeRow
from app.knowledge.domains import DomainOwnerType, KnowledgeDomainScope, new_domain
from app.knowledge.graph_store import GraphEdge, GraphNode, GraphScope, PostgresGraphStore
from sqlalchemy import delete

pytestmark = pytest.mark.skipif(
    engine.dialect.name != "postgresql" or os.environ.get("CI", "").lower() != "true",
    reason="WP-13C graph proofs require real PostgreSQL under CI",
)


def _scope_for_agent(tenant: str, agent: str) -> GraphScope:
    d = new_domain(
        KnowledgeDomainScope(owner_type=DomainOwnerType.AGENT, tenant_id=tenant, agent_id=agent)
    )
    return GraphScope(graph_namespace=d.graph_namespace, tenant_id=tenant, domain_id=d.domain_id)


@pytest.fixture(autouse=True)
def _clean():
    KnowledgeGraphNodeRow.__table__.create(engine, checkfirst=True)
    KnowledgeGraphEdgeRow.__table__.create(engine, checkfirst=True)
    with SessionLocal() as db:
        db.execute(delete(KnowledgeGraphEdgeRow))
        db.execute(delete(KnowledgeGraphNodeRow))
        db.commit()
    yield


def _store(tenant: str, agent: str) -> PostgresGraphStore:
    return PostgresGraphStore(
        principal=KnowledgeDomainScope(
            owner_type=DomainOwnerType.AGENT, tenant_id=tenant, agent_id=agent
        ),
        session_factory=SessionLocal,
    )


def test_agent_namespaces_are_independent():
    t = "t-" + uuid.uuid4().hex[:6]
    ga = _store(t, "agentA")
    gb = _store(t, "agentB")
    a = _scope_for_agent(t, "agentA")
    b = _scope_for_agent(t, "agentB")
    ga.upsert_node(a, GraphNode(node_key="n1", kind="fact", content="A-private"))
    # B's namespace sees nothing of A
    assert gb.get_node(b, "n1") is None
    assert ga.node_count(a) == 1 and gb.node_count(b) == 0
    # B writes its own n1; the two do not collide
    gb.upsert_node(b, GraphNode(node_key="n1", kind="fact", content="B-private"))
    assert ga.get_node(a, "n1").content == "A-private"
    assert gb.get_node(b, "n1").content == "B-private"


def test_idempotent_and_deduplicated_ingestion():
    t = "t-" + uuid.uuid4().hex[:6]
    g = _store(t, "agentA")
    a = _scope_for_agent(t, "agentA")
    r1 = g.upsert_node(a, GraphNode(node_key="n1", kind="fact", content="same"))
    r2 = g.upsert_node(a, GraphNode(node_key="n1", kind="fact", content="same"))
    assert r1.created is True and r2.created is False  # dedup: no new row
    assert g.node_count(a) == 1
    assert len(g.claims_for(a, "n1")) == 1


def test_conflicting_claims_are_preserved_not_overwritten():
    t = "t-" + uuid.uuid4().hex[:6]
    g = _store(t, "agentA")
    a = _scope_for_agent(t, "agentA")
    g.upsert_node(a, GraphNode(node_key="n1", kind="fact", content="v1"))
    r2 = g.upsert_node(a, GraphNode(node_key="n1", kind="fact", content="v2-conflict"))
    assert r2.new_claim is True
    claims = g.claims_for(a, "n1")
    assert [c.content for c in claims] == ["v1", "v2-conflict"]  # original preserved
    assert g.get_node(a, "n1").content == "v2-conflict"  # latest is the newest claim


def test_traversal_with_continuation_no_silent_truncation():
    t = "t-" + uuid.uuid4().hex[:6]
    g = _store(t, "agentA")
    a = _scope_for_agent(t, "agentA")
    g.upsert_node(a, GraphNode(node_key="root", kind="e", content="r"))
    for i in range(5):
        g.upsert_node(a, GraphNode(node_key=f"c{i}", kind="e", content=str(i)))
        g.upsert_edge(
            a,
            GraphEdge(edge_key=f"e{i}", src_node_key="root", dst_node_key=f"c{i}", relation="rel"),
        )
    seen = []
    cursor = None
    pages = 0
    while True:
        page = g.neighbors(a, "root", cursor=cursor, limit=2)
        seen.extend(e.dst_node_key for e in page.edges)
        pages += 1
        if page.next_cursor is None:
            break
        cursor = page.next_cursor
    assert sorted(seen) == ["c0", "c1", "c2", "c3", "c4"]  # all 5, none silently dropped
    assert pages >= 3  # actually paginated


def test_export_and_delete_domain():
    t = "t-" + uuid.uuid4().hex[:6]
    ga = _store(t, "agentA")
    gb = _store(t, "agentB")
    a = _scope_for_agent(t, "agentA")
    b = _scope_for_agent(t, "agentB")
    ga.upsert_node(a, GraphNode(node_key="n1", kind="fact", content="A"))
    ga.upsert_edge(
        a, GraphEdge(edge_key="e1", src_node_key="n1", dst_node_key="n1", relation="self")
    )
    gb.upsert_node(b, GraphNode(node_key="n1", kind="fact", content="B"))
    export = ga.export_domain(a)
    assert len(export["nodes"]) == 1 and export["nodes"][0]["content"] == "A"
    assert len(export["edges"]) == 1
    # deleting A's domain leaves B untouched
    removed = ga.delete_domain(a)
    assert removed == 1
    assert ga.node_count(a) == 0 and gb.node_count(b) == 1
