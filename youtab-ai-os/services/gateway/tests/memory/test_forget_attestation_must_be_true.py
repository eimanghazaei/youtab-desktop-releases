"""An audit row may not attest to an erasure that did not happen.

This suite is deliberately written in the vocabulary that existed *before* the
erasure substrate landed — ``MemoryStore.soft_forget``,
``fetch_episodic_candidates``, ``memory_audit`` — and nothing else. No tombstone
column, no ``ForgetOutcome``, no ``erase``.

That constraint is the point. ``tests/memory/test_a_forgotten_memory_is_gone.py``
proves the new behaviour, but it cannot run against the old source at all: it
imports names that did not exist, so it fails to collect rather than failing an
assertion. This file *can* run against both, which makes it the executable
statement of the defect:

    Before the fix, ``soft_forget`` wrote one ``memory_audit`` row with
    ``action="forget"`` and mutated nothing else. The memory stayed in the
    recall candidate pool with its content and embedding intact.

Both tests below fail on ``490d5f2d`` and pass after the change — and they would
fail again the moment any code path writes ``action="forget"`` over a memory it
did not actually make unrecallable.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime

import pytest
from app.memory.authority import (
    MemoryConsentBasis,
    MemoryOperation,
    MemoryPurpose,
    MemoryRetentionClass,
    personal_write_authority,
)
from app.memory.contradiction.models import MemorySupersession
from app.memory.embedding.models import MemoryEmbeddingIdentity
from app.memory.models import MemoryAudit, MemoryAuthorityDecision, MemoryEpisodic, MemoryOutbox
from app.memory.store import MemoryStore
from app.memory.types import (
    EventSource,
    MemoryEvent,
    MemoryKind,
    MemoryScope,
    RedactionState,
)
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

TENANT = "tenant-attest"
USER = "user-attest"

_TABLES = (
    MemoryAuthorityDecision.__table__,
    MemoryEpisodic.__table__,
    MemoryAudit.__table__,
    MemoryOutbox.__table__,
    # ADR-0043 (stacked): recall now conjoins a not_superseded predicate, so the
    # supersession edge table must exist wherever fetch_*_candidates runs.
    MemorySupersession.__table__,
    # ADR-0052 (integration): insert_episodic now records an embedding identity,
    # so the identity table must exist wherever the store inserts a memory.
    MemoryEmbeddingIdentity.__table__,
)


@pytest.fixture
def at_session_factory() -> Iterator[sessionmaker]:
    engine = create_engine(
        "sqlite+pysqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    MemoryEpisodic.metadata.create_all(engine, tables=list(_TABLES))
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    try:
        yield factory
    finally:
        MemoryEpisodic.metadata.drop_all(engine, tables=list(reversed(_TABLES)))
        engine.dispose()


def _remember(store: MemoryStore, content: str):
    return store.insert_episodic(
        event=MemoryEvent(
            scope=MemoryScope(tenant_id=TENANT, user_id=USER),
            authority=personal_write_authority(
                tenant_id=TENANT,
                user_id=USER,
                agent_id=None,
                operation=MemoryOperation.WRITE,
                purpose=MemoryPurpose.CONSOLIDATION,
                consent_basis=MemoryConsentBasis.GOVERNED_MAINTENANCE,
                retention_class=MemoryRetentionClass.SOURCE_BOUNDED,
                source_surface="forget-attestation-test",
                correlation_id=f"forget-attestation:{content}",
            ),
            kind=MemoryKind.EPISODIC,
            source=EventSource.OBSERVATION,
            content=content,
            occurred_at=datetime.now(UTC),
        ),
        embedding=[0.25] * 8,
        importance=0.8,
        redacted_content=content,
        redaction_state=RedactionState.NONE,
        pii_flags=[],
    )


def _recallable_ids(store: MemoryStore) -> set[str]:
    """The ids ``recall`` would score — the candidate pool it draws from."""
    rows = store.fetch_episodic_candidates(
        tenant_id=TENANT,
        user_id=USER,
        time_window_start=None,
        time_window_end=None,
        agent_id=None,
        limit=1000,
    )
    return {r.id for r in rows}


def test_a_forget_attestation_must_not_describe_a_recallable_memory(
    at_session_factory: sessionmaker,
) -> None:
    """The invariant, over the audit trail, independent of implementation.

    For every ``memory_audit`` row claiming ``action="forget"``, the memory it
    names must not be in the recall candidate pool. Whatever writes that row —
    an erasure request, a compaction sweep, a future caller — is bound by this.
    """
    store = MemoryStore(session_factory=at_session_factory)
    kept = _remember(store, "keep me")
    swept = _remember(store, "sweep me")

    store.soft_forget(swept, reason="compaction_low_signal")

    with at_session_factory() as db:
        claimed_forgotten = set(
            db.execute(select(MemoryAudit.target_id).where(MemoryAudit.action == "forget"))
            .scalars()
            .all()
        )

    recallable = _recallable_ids(store)
    liars = sorted(claimed_forgotten & recallable)
    assert not liars, (
        "memory_audit claims action='forget' for memories that are still in the "
        f"recall candidate pool: {liars}"
    )

    # Control: the untouched memory is still recallable, so the assertion above
    # cannot be passing because retrieval is broken outright.
    assert str(kept.id) in recallable


def test_soft_forget_must_remove_the_memory_from_the_recall_pool(
    at_session_factory: sessionmaker,
) -> None:
    """Whatever ``soft_forget`` means, it must stop the memory being recalled.

    Before the fix this failed: ``soft_forget`` mutated nothing, so the swept
    memory stayed in the pool and was re-swept on every subsequent pass. The
    docstring promised "the forgetting sweep job will archive cold memories on
    its weekly cadence" — a sweep that is a stub with no caller, deferring to a
    workflow engine that does not exist.
    """
    store = MemoryStore(session_factory=at_session_factory)
    ref = _remember(store, "cold memory")
    assert str(ref.id) in _recallable_ids(store), "premise: it starts recallable"

    store.soft_forget(ref, reason="compaction_low_signal")

    assert str(ref.id) not in _recallable_ids(store), (
        "soft_forget returned without error but the memory is still in the " "recall candidate pool"
    )


def test_forget_over_an_absent_memory_writes_no_success_attestation(
    at_session_factory: sessionmaker,
) -> None:
    """Nothing was removed, so nothing may claim it was.

    Before the fix, ``soft_forget`` over an id that does not exist wrote the
    same ``action="forget"`` row as a real one — the audit trail could not
    distinguish an erasure from a no-op over a typo.
    """
    from app.memory.types import MemoryRef

    store = MemoryStore(session_factory=at_session_factory)
    absent = MemoryRef(id=uuid.uuid4(), kind=MemoryKind.EPISODIC, tenant_id=TENANT)

    store.soft_forget(absent, reason="data_subject_request")

    with at_session_factory() as db:
        actions = (
            db.execute(select(MemoryAudit.action).where(MemoryAudit.target_id == str(absent.id)))
            .scalars()
            .all()
        )
    assert (
        "forget" not in actions
    ), f"an absent memory was attested as forgotten; audit actions were {actions}"
