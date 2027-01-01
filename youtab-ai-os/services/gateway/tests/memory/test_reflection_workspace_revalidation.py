"""Reflection revalidates workspace authority before reading durable Memory."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from app.db.user_models import User
from app.memory.authority import (
    MemoryConsentBasis,
    MemoryOperation,
    MemoryPurpose,
    MemoryRetentionClass,
    personal_write_authority,
)
from app.memory.bus import MemoryBus
from app.memory.models import MemoryEpisodic
from app.memory.pii import RegexPIIDetector
from app.memory.store import MemoryStore
from app.memory.types import EventSource, MemoryEvent, MemoryScope, RedactionState, ReflectionScope
from app.memory.workspace_authority import (
    MemoryWorkspaceAuthorityDeniedError,
    resolve_private_memory_workspace,
)
from app.office.enums import WorkspaceCapability, WorkspaceKind
from app.office.models import WorkspaceMembershipRecord, WorkspaceRecord
from app.office.scope import WorkspaceScope
from sqlalchemy import create_engine, event, select, text
from sqlalchemy.orm import sessionmaker


class _Embedding:
    name = "reflection-revalidation-test"
    dim = 8
    is_semantic = False

    def embed(self, texts):
        return [[0.0] * self.dim for _ in texts]


def _postgres_engine():
    database_url = os.getenv("MEMORY_ROUTE_TEST_DATABASE_URL", "")
    required = os.getenv("YOUTAB_REQUIRE_MEMORY_ROUTE_PG", "") == "1"
    destructive = os.getenv("YOUTAB_MEMORY_ROUTE_ALLOW_DESTRUCTIVE", "") == "1"
    if not database_url:
        if required:
            pytest.fail("required PostgreSQL reflection evidence URL is unset", pytrace=False)
        pytest.skip("set MEMORY_ROUTE_TEST_DATABASE_URL to the disposable evidence database")
    if not destructive:
        pytest.fail("destructive opt-in is required for reflection evidence", pytrace=False)

    engine = create_engine(database_url, future=True)
    with engine.connect() as connection:
        database_name = connection.execute(text("SELECT current_database()"), {}).scalar_one()
    if database_name != "youtab_memory_route_test":
        engine.dispose()
        pytest.fail(f"refusing non-evidence database {database_name!r}", pytrace=False)
    return engine


def _workspace(factory, *, tenant_id: str, user_id: str) -> WorkspaceScope:
    workspace = WorkspaceScope(
        tenant_id=tenant_id,
        workspace_id=f"workspace-{user_id}",
        user_id=user_id,
        membership_id=f"membership-{user_id}",
        membership_generation=1,
        authorization_version=1,
        workspace_epoch=1,
        workspace_kind=WorkspaceKind.PRIVATE,
        capabilities=frozenset(
            {WorkspaceCapability.READ_CONTENT, WorkspaceCapability.WRITE_CONTENT}
        ),
    )
    with factory() as db:
        db.add(
            User(
                id=user_id,
                org_id=tenant_id,
                username=user_id,
                hashed_password="test-only",
                role="viewer",
                active=True,
                locked=False,
            )
        )
        db.flush()
        db.add(
            WorkspaceRecord(
                id=workspace.workspace_id,
                tenant_id=tenant_id,
                kind=WorkspaceKind.PRIVATE.value,
                state="active",
                display_name="Reflection race workspace",
                private_owner_user_id=user_id,
                version=1,
                authority_epoch=workspace.workspace_epoch,
                created_by_user_id=user_id,
            )
        )
        db.flush()
        db.add(
            WorkspaceMembershipRecord(
                id=workspace.membership_id,
                tenant_id=tenant_id,
                workspace_id=workspace.workspace_id,
                user_id=user_id,
                generation=workspace.membership_generation,
                role="owner",
                state="active",
                authorization_version=workspace.authorization_version,
                granted_by_user_id=user_id,
                activated_at=datetime.now(UTC),
            )
        )
        db.commit()
    return resolve_private_memory_workspace(
        principal_user_id=user_id,
        required_capabilities={
            WorkspaceCapability.READ_CONTENT,
            WorkspaceCapability.WRITE_CONTENT,
        },
        session_factory=factory,
    )


@pytest.mark.asyncio
async def test_revocation_before_reflection_retrieval_prevents_fetch_and_provider_disclosure(
    monkeypatch,
):
    engine = _postgres_engine()
    factory = sessionmaker(bind=engine, future=True)
    store = MemoryStore(session_factory=factory)
    suffix = uuid4().hex
    tenant_id = f"pg-reflection-revoke-{suffix}"
    user_id = f"user-{suffix}"
    workspace = _workspace(factory, tenant_id=tenant_id, user_id=user_id)
    write_authority = personal_write_authority(
        tenant_id=tenant_id,
        user_id=user_id,
        agent_id=None,
        operation=MemoryOperation.WRITE,
        purpose=MemoryPurpose.PERSONAL_CONTINUITY,
        consent_basis=MemoryConsentBasis.EXPLICIT_USER_ACTION,
        retention_class=MemoryRetentionClass.STANDARD,
        source_surface="reflection-revalidation-test",
        correlation_id=f"source:{suffix}",
        workspace=workspace,
    )
    memory_event = MemoryEvent(
        scope=MemoryScope(tenant_id=tenant_id, user_id=user_id, workspace=workspace),
        authority=write_authority,
        source=EventSource.USER_ASSERTION,
        content="private evidence must never reach the provider after revocation",
    )
    source = store.insert_episodic(
        event=memory_event,
        embedding=None,
        importance=1.0,
        redacted_content=memory_event.content,
        redaction_state=RedactionState.NONE,
        pii_flags=[],
    )
    reflection_authority = personal_write_authority(
        tenant_id=tenant_id,
        user_id=user_id,
        agent_id=None,
        operation=MemoryOperation.REFLECT,
        purpose=MemoryPurpose.REFLECTION,
        consent_basis=MemoryConsentBasis.EXPLICIT_USER_ACTION,
        retention_class=MemoryRetentionClass.SOURCE_BOUNDED,
        source_surface="reflection-revalidation-test",
        correlation_id=f"reflect:{suffix}",
        workspace=workspace,
    )

    with factory() as db:
        membership = db.get(WorkspaceMembershipRecord, workspace.membership_id)
        assert membership is not None
        membership.state = "revoked"
        membership.authorization_version += 1
        membership.revoked_at = datetime.now(UTC)
        membership.revoked_by_user_id = user_id
        membership.revoked_reason = "reflection retrieval race evidence"
        db.commit()

    memory_selects: list[str] = []
    provider_resolutions: list[object] = []

    def observe_sql(_conn, _cursor, statement, _parameters, _context, _many):
        if "memory_episodic" in statement.lower() and statement.lstrip().lower().startswith(
            "select"
        ):
            memory_selects.append(statement)

    def provider_must_not_resolve(purpose):
        provider_resolutions.append(purpose)
        raise AssertionError("revoked Memory reached provider resolution")

    event.listen(engine, "before_cursor_execute", observe_sql)
    monkeypatch.setattr("app.core.router.get_provider", provider_must_not_resolve)
    bus = MemoryBus(
        store=store,
        embeddings=_Embedding(),
        importance=SimpleNamespace(name="test"),
        pii=RegexPIIDetector(),
        config=SimpleNamespace(reflection_candidate_pool=50, recall_top_k3=12),
    )
    scope = ReflectionScope(
        scope=MemoryScope(tenant_id=tenant_id, user_id=user_id, workspace=workspace),
        authority=reflection_authority,
        max_questions=40,
    )

    try:
        with pytest.raises(MemoryWorkspaceAuthorityDeniedError):
            await bus.reflect(scope)
        assert memory_selects == []
        assert provider_resolutions == []
        with factory() as db:
            assert db.scalar(select(MemoryEpisodic).where(MemoryEpisodic.id == str(source.id)))
    finally:
        event.remove(engine, "before_cursor_execute", observe_sql)
        with engine.begin() as connection:
            for table in (
                "memory_embedding_identity",
                "memory_outbox",
                "memory_audit",
                "memory_episodic",
                "memory_authority_decisions",
                "workspace_memberships",
                "workspaces",
            ):
                connection.execute(
                    text(f"DELETE FROM {table} WHERE tenant_id = :tenant_id"),
                    {"tenant_id": tenant_id},
                )
            connection.execute(
                text("DELETE FROM users WHERE org_id = :tenant_id"), {"tenant_id": tenant_id}
            )
        engine.dispose()
