"""WP-13A contract proofs: domain identity, namespace independence, fail-closed
federated-read authorization. Pure logic — no storage backend."""

from __future__ import annotations

from app.knowledge.domains import (
    DomainLifecycleState,
    DomainOwnerType,
    KnowledgeDomainScope,
    SharingGrant,
    SharingScope,
    authorizes_read,
    derive_domain_id,
    new_domain,
)


def _agent(tenant="t1", agent="a1", user=None, project=None, organization=None):
    return KnowledgeDomainScope(
        owner_type=DomainOwnerType.AGENT,
        tenant_id=tenant,
        agent_id=agent,
        organization_id=organization,
        user_id=user,
        project_id=project,
    )


def test_domain_id_is_deterministic_and_scope_separating():
    a = derive_domain_id(_agent(agent="a1"))
    assert a == derive_domain_id(_agent(agent="a1"))  # idempotent
    assert a != derive_domain_id(_agent(agent="a2"))  # different agent → different domain
    assert a != derive_domain_id(_agent(tenant="t2", agent="a1"))  # different tenant


def test_agent_requires_agent_id():
    try:
        KnowledgeDomainScope(owner_type=DomainOwnerType.AGENT, tenant_id="t1")
        raise AssertionError("expected ValueError for agent domain without agent_id")
    except ValueError:
        pass


def test_namespaces_are_independent_per_agent_and_simorgh():
    a1 = new_domain(_agent(agent="a1"))
    a2 = new_domain(_agent(agent="a2"))
    sim = new_domain(KnowledgeDomainScope(owner_type=DomainOwnerType.SIMORGH, tenant_id="t1"))
    ns = {a1.graph_namespace, a2.graph_namespace, sim.graph_namespace}
    vs = {a1.vector_namespace, a2.vector_namespace, sim.vector_namespace}
    assert len(ns) == 3 and len(vs) == 3  # all distinct
    assert a1.is_active and a1.isolation["agent_id"] == "a1"


def test_reader_reads_its_own_domain():
    a1 = new_domain(_agent(agent="a1"))
    assert authorizes_read(reader=_agent(agent="a1"), source=a1, grants=[]) is True


def test_cross_agent_denied_without_grant():
    a1 = new_domain(_agent(agent="a1"), sharing_scope=SharingScope.PRIVATE)
    assert authorizes_read(reader=_agent(agent="a2"), source=a1, grants=[]) is False


def test_selected_agents_grant_authorizes_named_agent_only():
    a1 = new_domain(_agent(agent="a1"))
    grant = SharingGrant(
        source_domain_id=a1.domain_id,
        scope=SharingScope.SELECTED_AGENTS,
        grantee_agent_id="a2",
        tenant_id="t1",
    )
    assert authorizes_read(reader=_agent(agent="a2"), source=a1, grants=[grant]) is True
    assert authorizes_read(reader=_agent(agent="a3"), source=a1, grants=[grant]) is False


def test_revoked_grant_denies():
    a1 = new_domain(_agent(agent="a1"))
    grant = SharingGrant(
        source_domain_id=a1.domain_id,
        scope=SharingScope.SELECTED_AGENTS,
        grantee_agent_id="a2",
        tenant_id="t1",
        revoked=True,
    )
    assert authorizes_read(reader=_agent(agent="a2"), source=a1, grants=[grant]) is False


def test_cross_tenant_never_authorized_even_with_grant():
    a1 = new_domain(_agent(tenant="t1", agent="a1"))
    # a grant that (wrongly) names a cross-tenant reader must still be denied
    grant = SharingGrant(
        source_domain_id=a1.domain_id,
        scope=SharingScope.GLOBAL,
        tenant_id="t1",
    )
    assert (
        authorizes_read(reader=_agent(tenant="t2", agent="a2"), source=a1, grants=[grant]) is False
    )


def test_simorgh_shared_grant_authorizes_simorgh_reader():
    a1 = new_domain(_agent(agent="a1"))
    grant = SharingGrant(
        source_domain_id=a1.domain_id, scope=SharingScope.SIMORGH_SHARED, tenant_id="t1"
    )
    sim_reader = KnowledgeDomainScope(owner_type=DomainOwnerType.SIMORGH, tenant_id="t1")
    assert authorizes_read(reader=sim_reader, source=a1, grants=[grant]) is True


def test_grant_for_other_domain_does_not_leak():
    a1 = new_domain(_agent(agent="a1"))
    other = new_domain(_agent(agent="zzz"))
    grant = SharingGrant(
        source_domain_id=other.domain_id,
        scope=SharingScope.SELECTED_AGENTS,
        grantee_agent_id="a2",
        tenant_id="t1",
    )
    assert authorizes_read(reader=_agent(agent="a2"), source=a1, grants=[grant]) is False


def test_lifecycle_default_active():
    assert new_domain(_agent()).lifecycle_state is DomainLifecycleState.ACTIVE


def test_selected_agent_grant_does_not_cross_project_scope():
    source = new_domain(
        _agent(agent="source", organization="org", project="project-a"),
        sharing_scope=SharingScope.SELECTED_AGENTS,
    )
    grant = SharingGrant(
        source_domain_id=source.domain_id,
        scope=SharingScope.SELECTED_AGENTS,
        tenant_id="t1",
        grantee_agent_id="reader",
    )
    reader = _agent(agent="reader", organization="org", project="project-b")
    assert authorizes_read(reader=reader, source=source, grants=[grant]) is False


def test_project_grant_does_not_cross_organization_scope():
    source = new_domain(
        _agent(agent="source", organization="org-a", project="source-project"),
        sharing_scope=SharingScope.PROJECT,
    )
    grant = SharingGrant(
        source_domain_id=source.domain_id,
        scope=SharingScope.PROJECT,
        tenant_id="t1",
        grantee_project_id="shared-project-id",
    )
    reader = _agent(agent="reader", organization="org-b", project="shared-project-id")
    assert authorizes_read(reader=reader, source=source, grants=[grant]) is False
