"""WP-12 authority is enforced before effects and survives a database restart."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.memory.authority import (
    MemoryConsentBasis,
    MemoryOperation,
    MemoryPurpose,
    MemoryRetentionClass,
    MemoryWriteAuthority,
    personal_write_authority,
)
from app.memory.bus import MemoryAuthorityRefusedError, MemoryBus
from app.memory.contradiction.models import MemorySupersession
from app.memory.embedding.models import MemoryEmbeddingIdentity
from app.memory.models import (
    MemoryAudit,
    MemoryAuthorityDecision,
    MemoryEpisodic,
    MemoryOutbox,
    MemoryShortTerm,
)
from app.memory.store import MemoryStore
from app.memory.types import EventSource, MemoryEvent, MemoryKind, MemoryScope, RedactionState


TENANT = "tenant-authority"
USER = "user-authority"


def _authority(**updates):
    values = {
        "tenant_id": TENANT,
        "user_id": USER,
        "agent_id": None,
        "operation": MemoryOperation.WRITE,
        "purpose": MemoryPurpose.PERSONAL_CONTINUITY,
        "consent_basis": MemoryConsentBasis.EXPLICIT_USER_ACTION,
        "retention_class": MemoryRetentionClass.USER_MANAGED,
        "source_surface": "authority-test",
        "correlation_id": "authority-test-1",
    }
    values.update(updates)
    return personal_write_authority(**values)


def _event(**updates):
    values = {
        "scope": MemoryScope(tenant_id=TENANT, user_id=USER),
        "authority": _authority(),
        "kind": MemoryKind.EPISODIC,
        "source": EventSource.USER_ASSERTION,
        "content": "The user explicitly asked to remember this.",
    }
    values.update(updates)
    return MemoryEvent(**values)


@pytest.fixture
def authority_store():
    engine = create_engine(
        "sqlite+pysqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    with engine.begin() as connection:
        connection.execute(text("PRAGMA foreign_keys=ON"))
    tables = [
        MemoryAuthorityDecision.__table__,
        MemoryEpisodic.__table__,
        MemoryShortTerm.__table__,
        MemoryAudit.__table__,
        MemoryOutbox.__table__,
        MemoryEmbeddingIdentity.__table__,
        MemorySupersession.__table__,
    ]
    MemoryEpisodic.metadata.create_all(engine, tables=tables)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    try:
        yield MemoryStore(session_factory=factory), factory
    finally:
        MemoryEpisodic.metadata.drop_all(engine, tables=list(reversed(tables)))
        engine.dispose()


def test_write_event_without_authority_is_unrepresentable():
    with pytest.raises(ValidationError):
        MemoryEvent(
            scope=MemoryScope(tenant_id=TENANT, user_id=USER),
            source=EventSource.USER_ASSERTION,
            content="missing authority",
        )


def test_partial_workspace_evidence_is_unrepresentable():
    values = _authority().model_dump()
    values["workspace_id"] = "workspace-forged"
    with pytest.raises(ValidationError):
        MemoryWriteAuthority(**values)


@pytest.mark.asyncio
async def test_wrong_purpose_is_refused_before_pii_embedding_or_storage():
    touched: list[str] = []
    bus = MemoryBus(
        store=SimpleNamespace(),
        embeddings=SimpleNamespace(name="e", dim=1, is_semantic=False),
        importance=SimpleNamespace(name="i"),
        pii=SimpleNamespace(name="p", detect=lambda _text: touched.append("pii")),
        config=SimpleNamespace(),
    )
    forged = _event(
        authority=_authority(
            purpose=MemoryPurpose.CONVERSATION_CONTINUITY,
            consent_basis=MemoryConsentBasis.AUTHENTICATED_INTERACTION,
        )
    )

    with pytest.raises(MemoryAuthorityRefusedError):
        await bus.remember(forged)

    assert touched == []


@pytest.mark.asyncio
async def test_expired_retention_is_refused_before_effects():
    bus = MemoryBus(
        store=SimpleNamespace(),
        embeddings=SimpleNamespace(name="e", dim=1, is_semantic=False),
        importance=SimpleNamespace(name="i"),
        pii=SimpleNamespace(name="p"),
        config=SimpleNamespace(),
    )
    expired = _event(
        authority=_authority(retention_expires_at=datetime.now(UTC) - timedelta(seconds=1))
    )

    with pytest.raises(MemoryAuthorityRefusedError):
        await bus.remember(expired)


@pytest.mark.asyncio
async def test_authority_cannot_be_replayed_into_another_tenant_with_same_user_id():
    touched: list[str] = []
    bus = MemoryBus(
        store=SimpleNamespace(),
        embeddings=SimpleNamespace(name="e", dim=1, is_semantic=False),
        importance=SimpleNamespace(name="i"),
        pii=SimpleNamespace(name="p", detect=lambda _text: touched.append("pii")),
        config=SimpleNamespace(),
    )
    replay = _event(
        scope=MemoryScope(tenant_id="tenant-other", user_id=USER),
        authority=_authority(),
    )

    with pytest.raises(MemoryAuthorityRefusedError):
        await bus.remember(replay)

    assert touched == []


def test_store_revalidates_operation_and_source_instead_of_trusting_the_bus(authority_store):
    store, _factory = authority_store
    event = _event(authority=_authority(operation=MemoryOperation.REFLECT))

    with pytest.raises(ValueError, match="requires write authority"):
        store.insert_episodic(
            event=event,
            embedding=None,
            importance=0.9,
            redacted_content=event.content,
            redaction_state=RedactionState.NONE,
            pii_flags=[],
        )


def test_row_audit_outbox_and_authority_commit_as_one_durable_fact(authority_store):
    store, factory = authority_store
    ref = store.insert_episodic(
        event=_event(),
        embedding=None,
        importance=0.9,
        redacted_content="The user explicitly asked to remember this.",
        redaction_state=RedactionState.NONE,
        pii_flags=[],
    )

    # A new session is deliberate: runtime objects are not durability evidence.
    with factory() as db:
        row = db.get(MemoryEpisodic, str(ref.id))
        decision = db.get(MemoryAuthorityDecision, row.authority_decision_id)
        audit = db.scalar(select(MemoryAudit).where(MemoryAudit.target_id == str(ref.id)))
        outbox = db.scalar(select(MemoryOutbox).where(MemoryOutbox.target_id == str(ref.id)))

        assert decision.decision == "allow"
        assert decision.purpose == MemoryPurpose.PERSONAL_CONTINUITY.value
        assert decision.consent_basis == MemoryConsentBasis.EXPLICIT_USER_ACTION.value
        assert decision.actor_id == USER
        assert decision.grant_reference == "user-action:authority-test-1"
        assert row.authority_decision_id == audit.authority_decision_id
        assert row.authority_decision_id == outbox.authority_decision_id


def test_short_term_row_persists_the_exact_nullable_principal(authority_store):
    store, factory = authority_store
    event = _event(
        scope=MemoryScope(
            tenant_id=TENANT,
            user_id=USER,
            agent_id="agent-authority",
            run_id="run-authority",
        ),
        authority=_authority(agent_id="agent-authority"),
    )

    ref = store.insert_short_term(event, role="user", seq=1)

    with factory() as db:
        row = db.get(MemoryShortTerm, str(ref.id))
        decision = db.get(MemoryAuthorityDecision, row.authority_decision_id)
        assert (row.tenant_id, row.user_id, row.agent_id) == (
            decision.tenant_id,
            decision.user_id,
            decision.agent_id,
        )


def test_cross_tenant_authority_fk_cannot_commit(authority_store):
    store, factory = authority_store
    ref = store.insert_episodic(
        event=_event(),
        embedding=None,
        importance=0.9,
        redacted_content="authorized",
        redaction_state=RedactionState.NONE,
        pii_flags=[],
    )
    with factory() as db:
        original = db.get(MemoryEpisodic, str(ref.id))
        db.add(
            MemoryEpisodic(
                id="cross-tenant-row",
                tenant_id="tenant-attacker",
                user_id="user-attacker",
                authority_decision_id=original.authority_decision_id,
                source=EventSource.USER_ASSERTION.value,
                content="must not commit",
                occurred_at=datetime.now(UTC),
                importance=1.0,
                confidence=1.0,
                tags=[],
                entities=[],
                pii_flags=[],
                provenance={},
                reflected_into=[],
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()
