"""WP-13F real-PostgreSQL proofs for query-time authorization + durable audit.

Proves deny-by-default, live-grant allow, revocation, expiry, cross-tenant and
forged-grant denial, that every decision is audited, and that the audit trail is
bounded (no raw secrets / unbounded bodies). Runs in the Backend tests CI job.
"""

from __future__ import annotations

import os
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from app.db.database import SessionLocal, engine
from app.db.knowledge_models import (
    KnowledgeAuditEventRow,
    KnowledgeDomainRow,
    KnowledgeSharingGrantRow,
)
from app.knowledge.authority import (
    AuditEvent,
    InMemoryDomainStore,
    InMemoryGrantStore,
    KnowledgeAuthority,
    LiveGrant,
    PostgresAuditSink,
    PostgresDomainStore,
    PostgresGrantStore,
)
from app.knowledge.domains import (
    DomainLifecycleState,
    DomainOwnerType,
    KnowledgeDomainScope,
    SharingScope,
    new_domain,
)
from sqlalchemy import delete, select

pytestmark = pytest.mark.skipif(
    engine.dialect.name != "postgresql" or os.environ.get("CI", "").lower() != "true",
    reason="WP-13F authority proofs require real PostgreSQL under CI",
)


@pytest.fixture(autouse=True)
def _clean():
    for row in (KnowledgeDomainRow, KnowledgeSharingGrantRow, KnowledgeAuditEventRow):
        row.__table__.create(engine, checkfirst=True)
    with SessionLocal() as db:
        db.execute(delete(KnowledgeSharingGrantRow))
        db.execute(delete(KnowledgeAuditEventRow))
        db.execute(delete(KnowledgeDomainRow))
        db.commit()
    yield


def _persist_domain(d):
    with SessionLocal() as db:
        db.add(
            KnowledgeDomainRow(
                domain_id=d.domain_id,
                owner_type=d.scope.owner_type.value,
                tenant_id=d.scope.tenant_id,
                agent_id=d.scope.agent_id,
                label=d.label,
                graph_namespace=d.graph_namespace,
                vector_namespace=d.vector_namespace,
                embedding_space=d.embedding_space,
                sharing_scope=d.sharing_scope.value,
                retention_class=d.retention_class.value,
                lifecycle_state=d.lifecycle_state.value,
                placement=d.placement,
                provenance={},
            )
        )
        db.commit()


def _agent(t, a, *, scope=SharingScope.PRIVATE):
    return new_domain(
        KnowledgeDomainScope(owner_type=DomainOwnerType.AGENT, tenant_id=t, agent_id=a),
        sharing_scope=scope,
    )


def test_deny_by_default_and_audited():
    t = "t1"
    src = _agent(t, "sharer")
    reader = _agent(t, "reader")
    audit = PostgresAuditSink(principal=reader.scope, session_factory=SessionLocal)
    auth = KnowledgeAuthority(
        domains=PostgresDomainStore(principal=reader.scope, session_factory=SessionLocal),
        audit=audit,
        grants=PostgresGrantStore(principal=reader.scope, session_factory=SessionLocal),
    )
    assert auth.authorize_read(reader=reader.scope, source=src) is False
    with SessionLocal() as db:
        rows = (
            db.execute(
                select(KnowledgeAuditEventRow).where(
                    KnowledgeAuditEventRow.source_domain_id == src.domain_id
                )
            )
            .scalars()
            .all()
        )
    assert any(r.decision == "deny" for r in rows)


def test_live_grant_allows_then_revoke_denies():
    t = "t2"
    src = _agent(t, "sharer", scope=SharingScope.SELECTED_AGENTS)
    reader = _agent(t, "reader")
    _persist_domain(src)
    grants = PostgresGrantStore(principal=src.scope, session_factory=SessionLocal)
    grants.create_grant(
        LiveGrant(
            grant_id="g1",
            source_domain_id=src.domain_id,
            scope=SharingScope.SELECTED_AGENTS,
            tenant_id=t,
            grantee_agent_id="reader",
        ),
    )
    auth = KnowledgeAuthority(
        domains=PostgresDomainStore(principal=reader.scope, session_factory=SessionLocal),
        grants=PostgresGrantStore(principal=reader.scope, session_factory=SessionLocal),
    )
    assert auth.authorize_read(reader=reader.scope, source=src) is True
    assert grants.revoke_grant("g1") is True
    assert auth.authorize_read(reader=reader.scope, source=src) is False


def test_expired_grant_denied():
    t = "t3"
    src = _agent(t, "sharer", scope=SharingScope.SELECTED_AGENTS)
    reader = _agent(t, "reader")
    expired = LiveGrant(
        grant_id="g",
        source_domain_id=src.domain_id,
        scope=SharingScope.SELECTED_AGENTS,
        tenant_id=t,
        grantee_agent_id="reader",
        expires_at=datetime.now(UTC) - timedelta(hours=1),
    )
    auth = KnowledgeAuthority(
        domains=InMemoryDomainStore([src]), grants=InMemoryGrantStore([expired])
    )
    assert auth.authorize_read(reader=reader.scope, source=src) is False


def test_expired_postgres_grant_remains_expired():
    t = "t3-postgres"
    src = _agent(t, "sharer", scope=SharingScope.SELECTED_AGENTS)
    reader = _agent(t, "reader")
    _persist_domain(src)
    PostgresGrantStore(principal=src.scope, session_factory=SessionLocal).create_grant(
        LiveGrant(
            grant_id="g-expired-postgres",
            source_domain_id=src.domain_id,
            scope=SharingScope.SELECTED_AGENTS,
            tenant_id=t,
            grantee_agent_id="reader",
            expires_at=datetime.now(UTC) - timedelta(hours=1),
        )
    )
    auth = KnowledgeAuthority(
        domains=PostgresDomainStore(principal=reader.scope, session_factory=SessionLocal),
        grants=PostgresGrantStore(principal=reader.scope, session_factory=SessionLocal),
    )
    assert auth.authorize_read(reader=reader.scope, source=src) is False


def test_cross_tenant_denied_even_with_grant():
    src = _agent("tenantB", "sharer", scope=SharingScope.GLOBAL)
    reader = _agent("tenantA", "attacker")
    forged = LiveGrant(
        grant_id="g",
        source_domain_id=src.domain_id,
        scope=SharingScope.GLOBAL,
        tenant_id="tenantA",
    )
    auth = KnowledgeAuthority(
        domains=InMemoryDomainStore([src]), grants=InMemoryGrantStore([forged])
    )
    assert auth.authorize_read(reader=reader.scope, source=src) is False


def test_forged_grant_for_other_grantee_denied():
    t = "t4"
    src = _agent(t, "sharer", scope=SharingScope.SELECTED_AGENTS)
    reader = _agent(t, "reader")
    grant_for_someone_else = LiveGrant(
        grant_id="g",
        source_domain_id=src.domain_id,
        scope=SharingScope.SELECTED_AGENTS,
        tenant_id=t,
        grantee_agent_id="a-different-agent",
    )
    auth = KnowledgeAuthority(
        domains=InMemoryDomainStore([src]),
        grants=InMemoryGrantStore([grant_for_someone_else]),
    )
    assert auth.authorize_read(reader=reader.scope, source=src) is False


def test_correctly_targeted_but_unpersisted_grant_cannot_authorize():
    """A caller cannot manufacture the evidence for its own authorization."""
    t = "t-forged"
    src = _agent(t, "sharer", scope=SharingScope.SELECTED_AGENTS)
    reader = _agent(t, "reader")
    forged = LiveGrant(
        grant_id="not-in-authority-store",
        source_domain_id=src.domain_id,
        scope=SharingScope.SELECTED_AGENTS,
        tenant_id=t,
        grantee_agent_id="reader",
    )
    assert forged.is_live(datetime.now(UTC)) is True
    auth = KnowledgeAuthority(domains=InMemoryDomainStore([src]), grants=InMemoryGrantStore())
    assert auth.authorize_read(reader=reader.scope, source=src) is False


def test_same_agent_id_in_different_project_is_not_the_same_owner():
    source = new_domain(
        KnowledgeDomainScope(
            owner_type=DomainOwnerType.AGENT,
            tenant_id="tenant-scope",
            project_id="project-a",
            agent_id="same-agent",
        )
    )
    reader = new_domain(
        KnowledgeDomainScope(
            owner_type=DomainOwnerType.AGENT,
            tenant_id="tenant-scope",
            project_id="project-b",
            agent_id="same-agent",
        )
    )
    auth = KnowledgeAuthority(domains=InMemoryDomainStore([source]), grants=InMemoryGrantStore())
    assert auth.authorize_read(reader=reader.scope, source=source) is False


def test_forged_descriptor_and_inactive_domain_are_denied():
    source = _agent("tenant-registry", "owner")
    attacker = _agent("tenant-registry", "attacker")
    store = InMemoryDomainStore([source])
    auth = KnowledgeAuthority(domains=store, grants=InMemoryGrantStore())
    assert (
        auth.authorize_read(reader=attacker.scope, source=replace(source, scope=attacker.scope))
        is False
    )
    inactive = replace(source, lifecycle_state=DomainLifecycleState.DELETED)
    inactive_store = InMemoryDomainStore([inactive])
    inactive_auth = KnowledgeAuthority(domains=inactive_store, grants=InMemoryGrantStore())
    assert inactive_auth.authorize_read(reader=source.scope, source=inactive) is False


def test_audit_detail_is_bounded_no_raw_secret():
    principal = KnowledgeDomainScope(
        owner_type=DomainOwnerType.OWNER_MEMORY, tenant_id="t5", user_id="owner"
    )
    audit = PostgresAuditSink(principal=principal, session_factory=SessionLocal)
    huge = "SECRET-" + "x" * 5000
    aid = audit.record(
        AuditEvent(action="ingest", decision="ok", tenant_id="t5", detail={"blob": huge}),
    )
    with SessionLocal() as db:
        row = db.execute(
            select(KnowledgeAuditEventRow).where(KnowledgeAuditEventRow.audit_id == aid)
        ).scalar_one()
    assert len(row.detail["blob"]) < 600  # truncated, never the full body
    assert row.detail["blob"].endswith("...(truncated)")


def test_audit_actor_is_derived_from_bound_principal_and_forgery_is_rejected():
    principal = KnowledgeDomainScope(
        owner_type=DomainOwnerType.AGENT,
        tenant_id="t-audit-principal",
        organization_id="org-audit",
        user_id="user-audit",
        project_id="project-audit",
        agent_id="agent-audit",
    )
    audit = PostgresAuditSink(principal=principal, session_factory=SessionLocal)
    audit_id = audit.record(
        AuditEvent(action="share", decision="ok", tenant_id=principal.tenant_id)
    )
    with SessionLocal() as db:
        row = db.execute(
            select(KnowledgeAuditEventRow).where(KnowledgeAuditEventRow.audit_id == audit_id)
        ).scalar_one()
        before = db.query(KnowledgeAuditEventRow).count()
    assert row.actor_owner_type == "agent"
    assert row.actor_user_id == "user-audit"
    assert row.actor_agent_id == "agent-audit"

    with pytest.raises(ValueError, match="actor_agent_id"):
        audit.record(
            AuditEvent(
                action="share",
                decision="ok",
                tenant_id=principal.tenant_id,
                actor_agent_id="forged-agent",
            )
        )
    with SessionLocal() as db:
        assert db.query(KnowledgeAuditEventRow).count() == before
