"""The store write path records identity, atomically and durably (ADR-0052).

ND mapping:
* ND-06 — the space id is persisted atomically with the vector and is durable
  across a fresh connection; a vector with a null space id cannot be committed.
"""

from __future__ import annotations

import uuid

import pytest
import sqlalchemy as sa
from app.memory.authority import (
    MemoryConsentBasis,
    MemoryOperation,
    MemoryPurpose,
    MemoryRetentionClass,
    personal_write_authority,
)
from app.memory.embedding.models import MemoryEmbeddingIdentity
from app.memory.embedding.registry import active_engine
from app.memory.models import MemoryAuthorityDecision, MemoryEpisodic
from app.memory.store import MemoryStore
from app.memory.types import (
    EventSource,
    MemoryEvent,
    MemoryScope,
    RedactionState,
)
from sqlalchemy.exc import IntegrityError

from .conftest import POSTGRES_ONLY

pytestmark = POSTGRES_ONLY


def _episodic_event(tenant: str) -> MemoryEvent:
    return MemoryEvent(
        scope=MemoryScope(tenant_id=tenant, user_id="u-1", agent_id="a-1", run_id="r-1"),
        authority=personal_write_authority(
            tenant_id=tenant,
            user_id="u-1",
            agent_id="a-1",
            operation=MemoryOperation.WRITE,
            purpose=MemoryPurpose.CONSOLIDATION,
            consent_basis=MemoryConsentBasis.GOVERNED_MAINTENANCE,
            retention_class=MemoryRetentionClass.SOURCE_BOUNDED,
            source_surface="embedding-test",
            correlation_id="r-1",
        ),
        source=EventSource.OBSERVATION,
        content="the launch shipped on tuesday",
    )


def test_write_path_records_full_identity_matching_the_active_engine(sessions, tenant, engine):
    store = MemoryStore(session_factory=sessions)
    text = "the launch shipped on tuesday"
    embedding = active_engine().embed([text])[0]
    expected_space = active_engine().descriptor.space_id

    ref = store.insert_episodic(
        event=_episodic_event(tenant),
        embedding=embedding,
        importance=0.5,
        redacted_content=text,
        redaction_state=RedactionState.NONE,
        pii_flags=[],
    )

    # A brand-new connection proves durability, not a live in-session object.
    with sessions() as db:
        row = db.get(MemoryEpisodic, str(ref.id))
        assert row is not None
        assert row.embedding_space_id == expected_space

        ident = db.execute(
            sa.select(MemoryEmbeddingIdentity).where(
                MemoryEmbeddingIdentity.object_id == str(ref.id)
            )
        ).scalar_one()
        d = active_engine().descriptor
        assert ident.embedding_space_id == expected_space
        assert ident.provider == d.provider
        assert ident.model == d.model
        assert ident.dim == d.dim
        assert ident.normalization == d.normalization
        assert ident.preprocess_ver == d.preprocess_ver
        assert ident.descriptor_version == d.descriptor_version
        assert ident.is_semantic == d.is_semantic
        assert ident.tenant_id == tenant
        assert ident.user_id == "u-1"
        assert ident.agent_id == "a-1"
        assert ident.vector == list(embedding)
        assert ident.source_hash  # non-empty content hash
        assert ident.generated_at is not None


def test_unembedded_write_records_no_identity_and_no_space(sessions, tenant):
    """Additive: a row without a vector carries no space and no identity row."""

    store = MemoryStore(session_factory=sessions)
    ref = store.insert_episodic(
        event=_episodic_event(tenant),
        embedding=None,
        importance=0.5,
        redacted_content="no vector here",
        redaction_state=RedactionState.NONE,
        pii_flags=[],
    )
    with sessions() as db:
        row = db.get(MemoryEpisodic, str(ref.id))
        assert row.embedding_space_id is None
        count = db.execute(
            sa.select(sa.func.count())
            .select_from(MemoryEmbeddingIdentity)
            .where(MemoryEmbeddingIdentity.object_id == str(ref.id))
        ).scalar_one()
        assert count == 0


def test_a_vector_without_a_space_id_cannot_be_committed(sessions, tenant, engine):
    """ND-06: the CheckConstraint refuses ``embedding`` set with a null space.

    This is the invariant that stops an un-attributed vector from ever entering
    the store and later being compared as if it belonged to the active space.
    """

    authority_id = f"legacy-test-{uuid.uuid4()}"
    with (
        pytest.raises(IntegrityError, match="ck_memory_episodic_vector_has_space"),
        sessions() as db,
    ):
        # The fixture is deliberately a direct invalid ORM row. Give it honest
        # legacy evidence so this test reaches the vector constraint without
        # fabricating a modern consent grant.
        db.add(
            MemoryAuthorityDecision(
                id=authority_id,
                tenant_id=tenant,
                user_id=None,
                agent_id=None,
                operation=MemoryOperation.WRITE.value,
                purpose=MemoryPurpose.LEGACY_UNRESOLVED.value,
                consent_basis=MemoryConsentBasis.LEGACY_UNRESOLVED.value,
                retention_class=MemoryRetentionClass.LEGACY_UNRESOLVED.value,
                source_surface="legacy_test_seed",
                actor_id="legacy-system",
                correlation_id=str(uuid.uuid4()),
                policy_epoch="legacy-unresolved",
                consent_epoch=0,
                decision="legacy_unresolved",
            )
        )
        db.add(
            MemoryEpisodic(
                id=str(uuid.uuid4()),
                tenant_id=tenant,
                authority_decision_id=authority_id,
                source=EventSource.OBSERVATION.value,
                content="illegal: vector without a space",
                embedding=[0.1, 0.2, 0.3],
                embedding_space_id=None,
                occurred_at=sa.func.now(),
                importance=0.0,
                confidence=1.0,
            )
        )
        db.commit()
