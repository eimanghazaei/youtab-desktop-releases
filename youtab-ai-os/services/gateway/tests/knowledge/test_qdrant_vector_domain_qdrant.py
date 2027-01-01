"""WP-13B real-Qdrant proofs for independent Vector knowledge domains.

Runs in the Backend tests CI job, which provides a live Qdrant at
``QDRANT_URL``. Proves: deterministic distinct Agent/Simorgh namespaces;
Agent-private search; cross-Agent denial; cross-tenant denial; authorized shared
search; scope filtering applied before load; pagination without silent
truncation; export; deletion; namespace migration; non-destructive versioned
re-embedding + embedding-version coexistence; and that a reasoning-engine swap
does not force re-embedding.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import replace
from datetime import UTC, datetime

import pytest
from app.knowledge.authority import (
    InMemoryDomainStore,
    InMemoryGrantStore,
    KnowledgeAuthority,
    LiveGrant,
)
from app.knowledge.domains import (
    DomainOwnerType,
    KnowledgeDomainScope,
    SharingScope,
    new_domain,
)
from app.knowledge.vector_domain import (
    QdrantVectorDomainStore,
    VectorItem,
    VectorScopeError,
    canonical_vector_namespace,
    collection_name,
    hash_embedding,
    requires_reembed,
)

QDRANT_URL = os.environ.get("QDRANT_URL")

pytestmark = pytest.mark.skipif(
    not QDRANT_URL or os.environ.get("CI", "").lower() != "true",
    reason="WP-13B vector proofs require a live Qdrant (QDRANT_URL) under CI",
)

DIM = 64


def _embed(text: str):
    return hash_embedding(text, DIM)


def _store(
    *,
    domains: InMemoryDomainStore,
    grants: list[LiveGrant] | None = None,
) -> QdrantVectorDomainStore:
    from qdrant_client import QdrantClient

    authority = KnowledgeAuthority(domains=domains, grants=InMemoryGrantStore(grants))
    return QdrantVectorDomainStore(
        authority=authority,
        client=QdrantClient(url=QDRANT_URL, timeout=15.0),
    )


def _agent_domain(tenant: str, agent: str, *, space: str = "default", version: int = 1):
    return new_domain(
        KnowledgeDomainScope(owner_type=DomainOwnerType.AGENT, tenant_id=tenant, agent_id=agent),
        embedding_space=space,
        embedding_version=version,
    )


def _simorgh_domain(tenant: str):
    return new_domain(KnowledgeDomainScope(owner_type=DomainOwnerType.SIMORGH, tenant_id=tenant))


@pytest.fixture()
def domain_store():
    return InMemoryDomainStore()


@pytest.fixture()
def store(domain_store):
    s = _store(domains=domain_store)
    yield s


def test_agent_and_simorgh_namespaces_are_deterministic_and_distinct():
    t = "t-" + uuid.uuid4().hex[:6]
    a1 = _agent_domain(t, "agentA")
    a1b = _agent_domain(t, "agentA")
    a2 = _agent_domain(t, "agentB")
    sim = _simorgh_domain(t)
    assert a1.vector_namespace == a1b.vector_namespace  # deterministic
    assert a1.vector_namespace != a2.vector_namespace  # distinct agents
    assert sim.vector_namespace != a1.vector_namespace  # Simorgh distinct
    for d in (a1, a2, sim):
        canonical_vector_namespace(d.vector_namespace)


def test_agent_private_search_and_cross_agent_denial(store, domain_store):
    t = "t-" + uuid.uuid4().hex[:6]
    a = _agent_domain(t, "agentA")
    b = _agent_domain(t, "agentB")
    domain_store.register(a)
    domain_store.register(b)
    store.upsert(a.scope, a, [VectorItem("s1", "alpha private knowledge")], embed=_embed, dim=DIM)
    store.upsert(b.scope, b, [VectorItem("s1", "beta private knowledge")], embed=_embed, dim=DIM)
    qv = _embed("alpha private knowledge")
    # A reads its own domain
    hits_a = store.search(reader=a.scope, domains=[a], query_vector=qv, top_k=5)
    assert [h.content for h in hits_a] == ["alpha private knowledge"]
    # A tries to read B's domain with no grant -> denied (empty), never B's data
    hits_cross = store.search(reader=a.scope, domains=[b], query_vector=qv, top_k=5)
    assert hits_cross == []


def test_cross_tenant_denied_even_with_forged_grant(store, domain_store):
    t1 = "t-" + uuid.uuid4().hex[:6]
    t2 = "t-" + uuid.uuid4().hex[:6]
    victim = _agent_domain(t2, "victim")
    domain_store.register(victim)
    store.upsert(victim.scope, victim, [VectorItem("s1", "tenant2 secret")], embed=_embed, dim=DIM)
    attacker = _agent_domain(t1, "attacker")
    forged = LiveGrant(
        grant_id="caller-forged",
        source_domain_id=victim.domain_id,
        scope=SharingScope.GLOBAL,
        tenant_id=t1,
    )
    assert forged.is_live(datetime.now(UTC))
    # A live object manufactured by the caller is irrelevant: search has no
    # caller-grant seam and the authority store remains empty.
    hits = store.search(
        reader=attacker.scope,
        domains=[victim],
        query_vector=_embed("tenant2 secret"),
        top_k=5,
    )
    assert hits == []


def test_correctly_targeted_caller_grant_cannot_authorize_qdrant(store, domain_store):
    tenant = "t-" + uuid.uuid4().hex[:6]
    victim = new_domain(
        KnowledgeDomainScope(
            owner_type=DomainOwnerType.AGENT,
            tenant_id=tenant,
            agent_id="victim",
        ),
        sharing_scope=SharingScope.SELECTED_AGENTS,
    )
    reader = _agent_domain(tenant, "reader")
    domain_store.register(victim)
    store.upsert(
        victim.scope, victim, [VectorItem("s1", "same tenant secret")], embed=_embed, dim=DIM
    )
    forged = LiveGrant(
        grant_id="not-in-authority-store",
        source_domain_id=victim.domain_id,
        scope=SharingScope.SELECTED_AGENTS,
        tenant_id=tenant,
        grantee_agent_id="reader",
    )
    assert forged.is_live(datetime.now(UTC))
    assert (
        store.search(
            reader=reader.scope,
            domains=[victim],
            query_vector=_embed("same tenant secret"),
        )
        == []
    )


def test_forged_domain_descriptor_cannot_redirect_qdrant_read(store, domain_store, monkeypatch):
    tenant = "t-" + uuid.uuid4().hex[:6]
    victim = _agent_domain(tenant, "victim")
    attacker = _agent_domain(tenant, "attacker")
    domain_store.register(victim)
    store.upsert(
        victim.scope, victim, [VectorItem("same", "descriptor secret")], embed=_embed, dim=DIM
    )
    forged = replace(victim, scope=attacker.scope)

    def forbidden_query(**_kwargs):
        raise AssertionError("Qdrant queried before descriptor authorization")

    monkeypatch.setattr(store._client, "query_points", forbidden_query)
    assert (
        store.search(
            reader=attacker.scope,
            domains=[forged],
            query_vector=_embed("descriptor secret"),
        )
        == []
    )


def test_qdrant_mutations_require_authoritative_owner(store, domain_store):
    tenant = "t-" + uuid.uuid4().hex[:6]
    owner = _agent_domain(tenant, "owner")
    attacker = _agent_domain(tenant, "attacker")
    target = _agent_domain(tenant, "target")
    domain_store.register(owner)
    domain_store.register(target)
    with pytest.raises(VectorScopeError):
        store.upsert(
            attacker.scope,
            owner,
            [VectorItem("forged", "unauthorized mutation")],
            embed=_embed,
            dim=DIM,
        )
    store.upsert(
        owner.scope,
        owner,
        [VectorItem("safe", "authorized content")],
        embed=_embed,
        dim=DIM,
    )
    with pytest.raises(VectorScopeError):
        store.export_domain(attacker.scope, owner)
    with pytest.raises(VectorScopeError):
        store.delete_domain(attacker.scope, owner)
    with pytest.raises(VectorScopeError):
        store.count(attacker.scope, owner)
    with pytest.raises(VectorScopeError):
        store.migrate_namespace(attacker.scope, target.scope, owner, target)
    with pytest.raises(VectorScopeError):
        store.migrate_namespace(owner.scope, attacker.scope, owner, target)
    with pytest.raises(VectorScopeError):
        store.reembed(attacker.scope, owner, new_version=2, embed=_embed, dim=DIM)
    assert store.count(owner.scope, owner) == 1


def test_same_agent_different_project_payload_is_not_loaded(store, domain_store):
    tenant = "t-" + uuid.uuid4().hex[:6]
    project_a = new_domain(
        KnowledgeDomainScope(
            owner_type=DomainOwnerType.AGENT,
            tenant_id=tenant,
            project_id="project-a",
            agent_id="same-agent",
        )
    )
    project_b = new_domain(
        KnowledgeDomainScope(
            owner_type=DomainOwnerType.AGENT,
            tenant_id=tenant,
            project_id="project-b",
            agent_id="same-agent",
        )
    )
    assert project_a.vector_namespace != project_b.vector_namespace
    domain_store.register(project_a)
    domain_store.register(project_b)
    # Reusing a source id proves point identity is also domain-scoped and one
    # project cannot overwrite the other's payload.
    store.upsert(
        project_a.scope, project_a, [VectorItem("same", "project a allowed")], embed=_embed, dim=DIM
    )
    store.upsert(
        project_b.scope, project_b, [VectorItem("same", "project b secret")], embed=_embed, dim=DIM
    )
    hits = store.search(
        reader=project_a.scope,
        domains=[project_a],
        query_vector=_embed("project"),
        top_k=10,
    )
    assert {hit.content for hit in hits} == {"project a allowed"}


def test_authorized_shared_search_returns_source_with_provenance(store, domain_store):
    t = "t-" + uuid.uuid4().hex[:6]
    owner_shared = new_domain(
        KnowledgeDomainScope(owner_type=DomainOwnerType.AGENT, tenant_id=t, agent_id="sharer"),
        sharing_scope=SharingScope.SELECTED_AGENTS,
    )
    domain_store.register(owner_shared)
    store.upsert(
        owner_shared.scope,
        owner_shared,
        [VectorItem("s1", "shared finding", provenance={"origin": "sharer"})],
        embed=_embed,
        dim=DIM,
    )
    reader = _agent_domain(t, "reader")
    grant = LiveGrant(
        grant_id="persisted-authority-grant",
        source_domain_id=owner_shared.domain_id,
        scope=SharingScope.SELECTED_AGENTS,
        grantee_agent_id="reader",
        tenant_id=t,
    )
    store = _store(domains=domain_store, grants=[grant])
    hits = store.search(
        reader=reader.scope,
        domains=[owner_shared],
        query_vector=_embed("shared finding"),
        top_k=5,
    )
    assert len(hits) == 1
    assert hits[0].provenance == {"origin": "sharer"}
    assert hits[0].content_hash


def test_idempotent_upsert_dedup_and_update(store, domain_store):
    t = "t-" + uuid.uuid4().hex[:6]
    a = _agent_domain(t, "agentA")
    domain_store.register(a)
    out1 = store.upsert(a.scope, a, [VectorItem("s1", "v1 content")], embed=_embed, dim=DIM)
    assert out1.written == 1 and out1.deduplicated == 0
    out2 = store.upsert(a.scope, a, [VectorItem("s1", "v1 content")], embed=_embed, dim=DIM)
    assert out2.written == 0 and out2.deduplicated == 1
    assert store.count(a.scope, a) == 1
    out3 = store.upsert(a.scope, a, [VectorItem("s1", "changed content")], embed=_embed, dim=DIM)
    assert out3.written == 1
    assert store.count(a.scope, a) == 1  # updated in place, not duplicated


def test_pagination_no_silent_truncation(store, domain_store):
    t = "t-" + uuid.uuid4().hex[:6]
    a = _agent_domain(t, "agentA")
    domain_store.register(a)
    items = [VectorItem(f"s{i}", f"doc number {i} about knowledge") for i in range(12)]
    store.upsert(a.scope, a, items, embed=_embed, dim=DIM)
    assert store.count(a.scope, a) == 12
    qv = _embed("doc number 3 about knowledge")
    page1 = store.search(reader=a.scope, domains=[a], query_vector=qv, top_k=5, offset=0)
    page2 = store.search(reader=a.scope, domains=[a], query_vector=qv, top_k=5, offset=5)
    page3 = store.search(reader=a.scope, domains=[a], query_vector=qv, top_k=5, offset=10)
    ids = [h.source_id for h in page1 + page2 + page3]
    assert len(ids) == 12
    assert len(set(ids)) == 12  # every point retrievable, no overlap, none dropped


def test_export_and_delete(store, domain_store):
    t = "t-" + uuid.uuid4().hex[:6]
    a = _agent_domain(t, "agentA")
    b = _agent_domain(t, "agentB")
    domain_store.register(a)
    domain_store.register(b)
    store.upsert(
        a.scope, a, [VectorItem(f"s{i}", f"a-doc {i}") for i in range(4)], embed=_embed, dim=DIM
    )
    store.upsert(b.scope, b, [VectorItem("s1", "b-doc")], embed=_embed, dim=DIM)
    exported = store.export_domain(a.scope, a)
    assert len(exported) == 4
    assert all(r["payload"]["vector_namespace"] == a.vector_namespace for r in exported)
    removed = store.delete_domain(a.scope, a)
    assert removed == 4
    assert store.count(a.scope, a) == 0
    assert store.count(b.scope, b) == 1  # deleting one domain does not touch another


def test_namespace_migration_is_nondestructive(store, domain_store):
    t = "t-" + uuid.uuid4().hex[:6]
    src = new_domain(
        KnowledgeDomainScope(
            owner_type=DomainOwnerType.AGENT,
            tenant_id=t,
            organization_id="source-org",
            user_id="source-user",
            project_id="source-project",
            agent_id="old-agent",
        )
    )
    dst = new_domain(
        KnowledgeDomainScope(
            owner_type=DomainOwnerType.AGENT,
            tenant_id=t,
            organization_id="target-org",
            project_id="target-project",
            agent_id="new-agent",
        )
    )
    domain_store.register(src)
    domain_store.register(dst)
    store.upsert(src.scope, src, [VectorItem("s1", "portable knowledge")], embed=_embed, dim=DIM)
    moved = store.migrate_namespace(src.scope, dst.scope, src, dst)
    assert moved == 1
    assert store.count(src.scope, src) == 1  # source intact
    assert store.count(dst.scope, dst) == 1  # copied to target
    migrated_payload = store.export_domain(dst.scope, dst)[0]["payload"]
    for key, expected in dst.isolation.items():
        if expected is None:
            assert key not in migrated_payload
        else:
            assert migrated_payload[key] == expected
    assert migrated_payload["organization_id"] == "target-org"
    assert "user_id" not in migrated_payload
    assert migrated_payload["project_id"] == "target-project"
    # idempotent resume: re-migrate does not multiply
    store.migrate_namespace(src.scope, dst.scope, src, dst)
    assert store.count(dst.scope, dst) == 1


def test_versioned_reembed_coexistence_and_engine_swap(store, domain_store):
    t = "t-" + uuid.uuid4().hex[:6]
    v1 = _agent_domain(t, "agentA", version=1)
    domain_store.register(v1)
    store.upsert(
        v1.scope,
        v1,
        [VectorItem(f"s{i}", f"knowledge {i}") for i in range(3)],
        embed=_embed,
        dim=DIM,
    )
    out = store.reembed(v1.scope, v1, new_version=2, embed=_embed, dim=DIM)
    assert out.reembedded == 3 and out.skipped_existing == 0
    v2 = _agent_domain(t, "agentA", version=2)
    # both versions coexist and are independently queryable
    assert store.count(v1.scope, v1) == 3
    assert store.count(v2.scope, v2) == 3
    assert collection_name("default", 1) != collection_name("default", 2)
    # resumable: re-running skips existing
    out2 = store.reembed(v1.scope, v1, new_version=2, embed=_embed, dim=DIM)
    assert out2.reembedded == 0 and out2.skipped_existing == 3
    # a reasoning-engine change (same embedding attrs) does not require re-embedding
    same_engine_new_model = _agent_domain(t, "agentA", version=1)
    assert requires_reembed(v1, same_engine_new_model) is False
    assert requires_reembed(v1, v2) is True


def test_noncanonical_namespace_refused():
    with pytest.raises(VectorScopeError):
        canonical_vector_namespace("v:tenant:agent:x; DROP TABLE")
    with pytest.raises(VectorScopeError):
        canonical_vector_namespace("evil-prefix:agent:x")
