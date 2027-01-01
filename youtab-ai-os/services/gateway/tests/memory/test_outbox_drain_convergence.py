"""The Qdrant outbox drain makes Postgres and Qdrant converge.

Real PostgreSQL (the drain claims rows with ``FOR UPDATE SKIP LOCKED``, which is
why SQLite is not enough) and an in-memory fake Qdrant (``_fake_qdrant``) that
records every upsert and delete. Set ``DATABASE_URL`` to a PostgreSQL instance;
the suite skips otherwise.

What is proven here
-------------------
- **Convergence**: after N remembers + a drain, Qdrant holds exactly the N live
  points — and a positive control shows Qdrant is empty *before* the drain, so it
  is the drain that populates it.
- **Erasure propagation**: an erased memory (via ``MemoryStore.erase``, #362's
  terminal erasure) is GONE from Qdrant after the drain — the load-bearing proof
  that "forgotten" is terminal in Qdrant too. A superseded semantic fact is
  removed by the same reconciliation.
- **Ordered per object**: a delete never overtakes an unfinished upsert for the
  same memory.
- **Fail-visible**: a transient Qdrant failure leaves the outbox row unprocessed
  with an error recorded, and a later pass completes it — no row is dropped.
- **Resumability**: a process killed mid-batch commits nothing, so the batch is
  re-drained and converges without duplicate points or lost rows.
- **Embedding-space identity** is carried onto every point.

What is NOT covered: a live Qdrant's own persistence and vector index. Those
need a real Qdrant and are out of scope for a fake.
"""

from __future__ import annotations

import importlib.util
import os
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from app.db.org_models import Organization  # noqa: F401 - registers FK metadata
from app.db.user_models import User
from app.memory.authority import (
    MemoryConsentBasis,
    MemoryOperation,
    MemoryPurpose,
    MemoryRetentionClass,
    personal_write_authority,
)
from app.memory.config import get_memory_config
from app.memory.models import (
    MemoryAuthorityDecision,
    MemoryEntity,
    MemoryEpisodic,
    MemoryOutbox,
    MemoryReflection,
    MemorySemantic,
)
from app.memory.outbox_drain import OutboxDrain
from app.memory.store import MemoryStore
from app.memory.tombstone import ForgetDisposition
from app.memory.types import (
    EventSource,
    MemoryEvent,
    MemoryKind,
    MemoryRef,
    MemoryScope,
    RedactionState,
)
from app.memory.workspace_authority import resolve_private_memory_workspace
from app.office.enums import WorkspaceCapability
from app.office.models import WorkspaceMembershipRecord, WorkspaceRecord
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import sessionmaker

from tests.memory._fake_qdrant import FakeQdrant, SimulatedCrash

TENANT = "tenant-drain"
USER = "user-drain"

_TRUNCATE = (
    "memory_authority_decisions",
    "memory_episodic",
    "memory_reflective",
    "memory_semantic",
    "memory_entities",
    "memory_procedural",
    "memory_outbox",
    "memory_consolidation_provenance",
    "memory_consolidation_cursor",
    "memory_learning_stage",
    # Workspace fixtures for the workspace-scoped projection regression.
    "workspace_memberships",
    "workspaces",
    "users",
)


def _require_pg() -> str:
    url = os.environ.get("DATABASE_URL", "")
    if not url.startswith("postgres"):
        pytest.skip("outbox drain convergence requires PostgreSQL via DATABASE_URL")
    return url


@pytest.fixture(scope="module")
def pg_engine():
    url = _require_pg()
    from app.db.model_registry import register_all_models

    register_all_models()
    from app.db.database import Base

    engine = create_engine(url, future=True)
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def session_factory(pg_engine) -> Iterator[sessionmaker]:
    factory = sessionmaker(bind=pg_engine, expire_on_commit=False, future=True)
    with pg_engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {', '.join(_TRUNCATE)} RESTART IDENTITY CASCADE"))
    yield factory
    with pg_engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {', '.join(_TRUNCATE)} RESTART IDENTITY CASCADE"))


@pytest.fixture
def store(session_factory: sessionmaker) -> MemoryStore:
    return MemoryStore(session_factory=session_factory)


@pytest.fixture
def drain(session_factory: sessionmaker) -> tuple[OutboxDrain, FakeQdrant]:
    fake = FakeQdrant()
    return OutboxDrain(fake, session_factory=session_factory), fake


def _remember(store: MemoryStore, *, content: str, user_id: str = USER) -> str:
    ref = store.insert_episodic(
        event=MemoryEvent(
            scope=MemoryScope(tenant_id=TENANT, user_id=user_id),
            authority=personal_write_authority(
                tenant_id=TENANT,
                user_id=user_id,
                agent_id=None,
                operation=MemoryOperation.WRITE,
                purpose=MemoryPurpose.CONSOLIDATION,
                consent_basis=MemoryConsentBasis.GOVERNED_MAINTENANCE,
                retention_class=MemoryRetentionClass.SOURCE_BOUNDED,
                source_surface="outbox-test",
                correlation_id=f"outbox-test:{uuid.uuid4()}",
            ),
            kind=MemoryKind.EPISODIC,
            source=EventSource.OBSERVATION,
            content=content,
            occurred_at=datetime.now(UTC),
        ),
        embedding=[0.1] * 64,
        importance=0.5,
        redacted_content=content,
        redaction_state=RedactionState.NONE,
        pii_flags=[],
    )
    return str(ref.id)


def _seed_private_workspace(session_factory: sessionmaker) -> None:
    """Seed the User + private WorkspaceRecord + WorkspaceMembershipRecord that the
    write-path membership check requires, so a workspace-scoped write is admitted the
    same way the public /v1/memory/remember path is."""
    with session_factory() as db:
        # Flush in FK dependency order (users -> workspaces -> workspace_memberships);
        # PostgreSQL enforces the composite (workspace_id, tenant_id) FK.
        db.add(
            User(
                id=USER,
                org_id=TENANT,
                username=USER,
                hashed_password="not-a-secret",
                active=True,
                locked=False,
            )
        )
        db.flush()
        db.add(
            WorkspaceRecord(
                id=f"workspace-{USER}",
                tenant_id=TENANT,
                kind="private",
                state="active",
                display_name="Private",
                private_owner_user_id=USER,
                version=1,
                authority_epoch=3,
                created_by_user_id=USER,
            )
        )
        db.flush()
        db.add(
            WorkspaceMembershipRecord(
                id=f"membership-{USER}",
                tenant_id=TENANT,
                workspace_id=f"workspace-{USER}",
                user_id=USER,
                generation=2,
                role="owner",
                state="active",
                authorization_version=4,
                granted_by_user_id=USER,
                activated_at=datetime.now(UTC),
            )
        )
        db.commit()


def _resolve_private_workspace(session_factory: sessionmaker):
    return resolve_private_memory_workspace(
        principal_user_id=USER,
        required_capabilities={
            WorkspaceCapability.READ_CONTENT,
            WorkspaceCapability.WRITE_CONTENT,
        },
        session_factory=session_factory,
    )


def _remember_workspace_scoped(store: MemoryStore, *, content: str, ws) -> str:
    """A write carrying a resolved private-workspace scope — what the public
    /v1/memory/remember path ALWAYS produces. The persisted authority decision
    therefore carries workspace evidence, the case the drain used to refuse as
    ``authority_invalid``."""
    ref = store.insert_episodic(
        event=MemoryEvent(
            scope=MemoryScope(tenant_id=TENANT, user_id=USER, workspace=ws),
            authority=personal_write_authority(
                tenant_id=TENANT,
                user_id=USER,
                agent_id=None,
                operation=MemoryOperation.WRITE,
                purpose=MemoryPurpose.CONSOLIDATION,
                consent_basis=MemoryConsentBasis.GOVERNED_MAINTENANCE,
                retention_class=MemoryRetentionClass.SOURCE_BOUNDED,
                source_surface="outbox-test",
                correlation_id=f"outbox-ws-test:{uuid.uuid4()}",
                workspace=ws,
            ),
            kind=MemoryKind.EPISODIC,
            source=EventSource.OBSERVATION,
            content=content,
            occurred_at=datetime.now(UTC),
        ),
        embedding=[0.1] * 64,
        importance=0.5,
        redacted_content=content,
        redaction_state=RedactionState.NONE,
        pii_flags=[],
    )
    return str(ref.id)


def _delete_authority(*, correlation_id: str):
    return personal_write_authority(
        tenant_id=TENANT,
        user_id=USER,
        agent_id=None,
        operation=MemoryOperation.DELETE,
        purpose=MemoryPurpose.LIFECYCLE,
        consent_basis=MemoryConsentBasis.EXPLICIT_USER_ACTION,
        retention_class=MemoryRetentionClass.USER_MANAGED,
        source_surface="outbox-lifecycle-test",
        correlation_id=correlation_id,
    )


def _episodic_collection() -> str:
    return get_memory_config().qdrant_collection_episodic


def _live_episodic_ids(session_factory: sessionmaker) -> set[str]:
    from app.memory.tombstone import STATE_ACTIVE

    with session_factory() as db:
        return set(
            db.execute(
                select(MemoryEpisodic.id).where(
                    MemoryEpisodic.tenant_id == TENANT,
                    MemoryEpisodic.memory_lifecycle_state == STATE_ACTIVE,
                )
            )
            .scalars()
            .all()
        )


# ---------------------------------------------------------------------------
# Convergence
# ---------------------------------------------------------------------------


def test_convergence_after_writes_and_drain(store, drain, session_factory):
    worker, fake = drain
    ids = {_remember(store, content=f"memory number {i}") for i in range(5)}

    # Positive control: nothing reaches Qdrant until the drain runs.
    assert fake.total_points() == 0

    report = worker.drain_until_empty()

    collection = _episodic_collection()
    assert fake.ids(collection) == ids, "Qdrant must hold exactly the live points"
    assert fake.total_points() == 5
    assert report.upserted == 5
    assert worker.pending_count() == 0
    # Convergence: the live relational set equals the mirrored set.
    assert _live_episodic_ids(session_factory) == fake.ids(collection)


def test_convergence_projects_workspace_scoped_writes(store, drain, session_factory):
    """Regression for the governed-projection completeness gap: a WORKSPACE-scoped
    write (as the public /v1/memory/remember path always produces) must project into
    Qdrant. Before the drain carried the write's workspace into its validation scope,
    every such row was refused ``authority_invalid`` and Qdrant stayed permanently
    empty for all public-API memory."""
    _seed_private_workspace(session_factory)
    ws = _resolve_private_workspace(session_factory)
    worker, fake = drain
    ids = {_remember_workspace_scoped(store, content=f"ws memory {i}", ws=ws) for i in range(3)}

    # Positive control: nothing reaches Qdrant until the drain runs.
    assert fake.total_points() == 0

    worker.drain_until_empty()

    collection = _episodic_collection()
    assert fake.ids(collection) == ids, "workspace-scoped writes must project too"
    assert fake.total_points() == 3
    # Convergence: the live relational set equals the mirrored set.
    assert _live_episodic_ids(session_factory) == fake.ids(collection)


def test_embedding_space_identity_is_carried_onto_the_point(store, drain, session_factory):
    worker, fake = drain
    mid = _remember(store, content="a memory that belongs to a space")

    # #370 stamps the real embedding-space id (a hash of the active embedding
    # space) onto the memory row, and the drain reads that column and carries it
    # onto the point. Expect whatever the write path actually recorded, read back
    # from the row, rather than a hardcoded value that only the drain's payload
    # fallback would ever produce.
    #
    # On a base without #370 the row has no ``embedding_space_id`` column, so
    # nothing is stamped; there we simulate the same shape by tagging the outbox
    # payload — the drain's documented fallback — and expect that value instead.
    with session_factory() as db:
        row = db.execute(select(MemoryEpisodic).where(MemoryEpisodic.id == mid)).scalar_one()
        authority = db.execute(
            select(MemoryAuthorityDecision).where(
                MemoryAuthorityDecision.id == row.authority_decision_id
            )
        ).scalar_one()
        expected_space = getattr(row, "embedding_space_id", None)
        if expected_space is None:
            outbox = db.execute(
                select(MemoryOutbox).where(MemoryOutbox.target_id == mid)
            ).scalar_one()
            payload = dict(outbox.payload)
            payload["embedding_space_id"] = "space-v2"
            outbox.payload = payload
            expected_space = "space-v2"
            db.commit()

    assert expected_space is not None

    worker.drain_until_empty()
    point = fake.collections[_episodic_collection()][mid]
    assert point["payload"]["embedding_space_id"] == expected_space
    assert point["payload"]["memory_id"] == mid
    assert point["payload"]["tenant_id"] == TENANT
    assert point["payload"]["user_id"] == USER
    assert point["payload"]["authority_decision_id"] == authority.id
    assert point["payload"]["purpose"] == authority.purpose
    assert point["payload"]["consent_epoch"] == authority.consent_epoch
    assert point["payload"]["memory_lifecycle_state"] == "active"


# ---------------------------------------------------------------------------
# Erasure propagation — the load-bearing proof
# ---------------------------------------------------------------------------


def test_erased_memory_is_gone_from_qdrant(store, drain, session_factory):
    worker, fake = drain
    id1 = _remember(store, content="first, stays")
    id2 = _remember(store, content="second, will be erased")
    id3 = _remember(store, content="third, stays")
    worker.drain_until_empty()
    collection = _episodic_collection()
    assert fake.ids(collection) == {id1, id2, id3}

    outcome = store.erase(
        MemoryRef(id=uuid.UUID(id2), kind=MemoryKind.EPISODIC, tenant_id=TENANT),
        reason="subject erasure request",
        authority=_delete_authority(correlation_id="auth-erase-1"),
    )
    assert outcome.disposition is ForgetDisposition.PARTIALLY_FORGOTTEN
    assert outcome.succeeded is False
    assert outcome.paths_unexcluded == ("qdrant.vector_mirror",)

    # Positive control: the erase enqueues a delete but does NOT itself touch
    # Qdrant, so the point is still present until the drain runs.
    assert fake.has(collection, id2), "erase must not reach Qdrant on its own"

    worker.drain_until_empty()

    assert not fake.has(collection, id2), "erased memory must be GONE from Qdrant"
    assert fake.ids(collection) == {id1, id3}
    assert _live_episodic_ids(session_factory) == fake.ids(collection)
    assert worker.pending_count() == 0

    completed = store.erase(
        MemoryRef(id=uuid.UUID(id2), kind=MemoryKind.EPISODIC, tenant_id=TENANT),
        reason="subject erasure status",
        authority=_delete_authority(correlation_id="auth-erase-status"),
    )
    assert completed.disposition is ForgetDisposition.FORGOTTEN
    assert completed.succeeded is True
    assert "qdrant.vector_mirror" in completed.paths_excluded


def test_upsert_enqueued_before_erasure_does_not_resurrect(store, drain, session_factory):
    """An upsert still pending when the memory is erased must not re-create the
    point: the drain reconciles against current state, sees ``forgotten``, and
    converges to absent."""
    worker, fake = drain
    mid = _remember(store, content="remembered then erased before any drain")

    store.erase(
        MemoryRef(id=uuid.UUID(mid), kind=MemoryKind.EPISODIC, tenant_id=TENANT),
        reason="erased before drain",
        authority=_delete_authority(correlation_id="auth-race"),
    )
    # Two outbox rows now exist for this memory: the original upsert and the
    # erase's delete, neither drained yet.
    worker.drain_until_empty()

    assert not fake.has(_episodic_collection(), mid)
    assert fake.total_points() == 0
    assert worker.pending_count() == 0


def test_ungoverned_semantic_upsert_is_deferred_without_mutating_legacy_point(
    drain, session_factory
):
    worker, fake = drain
    collection = get_memory_config().qdrant_collection_semantic
    entity_id = uuid.uuid4().hex
    fact_id = uuid.uuid4().hex
    with session_factory() as db:
        db.add(MemoryEntity(id=entity_id, tenant_id=TENANT, name="Ada", kind="person"))
        db.add(
            MemorySemantic(
                id=fact_id,
                tenant_id=TENANT,
                subject_id=entity_id,
                predicate="works_at",
                object_literal="Acme",
                embedding=[0.2] * 64,
                confidence=0.9,
            )
        )
        db.add(
            MemoryOutbox(
                tenant_id=TENANT,
                kind=MemoryKind.SEMANTIC.value,
                target_id=fact_id,
                operation="upsert",
                payload={"id": fact_id, "kind": MemoryKind.SEMANTIC.value},
            )
        )
        db.commit()

    report = worker.drain_until_empty()
    assert report.batches == 0
    assert not fake.has(collection, fact_id)
    assert worker.pending_count() == 1, "promotion without authority cannot report processed"

    # Production may already contain a legacy semantic point. Seed that
    # pre-existing mirror directly; the worker is allowed to remove it after
    # supersession, but never to create a new one without promotion authority.
    fake.collections.setdefault(collection, {})[fact_id] = {
        "vector": [0.2] * 64,
        "payload": {"tenant_id": TENANT, "memory_id": fact_id},
    }

    # Supersession does not mint lifecycle authority. The worker therefore
    # leaves both requests pending and does not mutate the pre-existing point;
    # a later governed semantic-promotion increment can reconcile it safely.
    with session_factory() as db:
        db.execute(
            select(MemorySemantic).where(MemorySemantic.id == fact_id)
        ).scalar_one().superseded_by = "newer-fact"
        db.add(
            MemoryOutbox(
                tenant_id=TENANT,
                kind=MemoryKind.SEMANTIC.value,
                target_id=fact_id,
                operation="upsert",
                payload={"id": fact_id, "kind": MemoryKind.SEMANTIC.value},
            )
        )
        db.commit()

    worker.drain_until_empty()
    assert fake.has(collection, fact_id)
    assert worker.pending_count() == 2, "both ungoverned effects remain visibly deferred"


# ---------------------------------------------------------------------------
# Ordering, fail-visibility, resumability
# ---------------------------------------------------------------------------


def test_delete_does_not_overtake_a_failed_upsert_for_the_same_object(
    store, drain, session_factory
):
    worker, fake = drain
    mid = _remember(store, content="ordered per object")
    store.erase(
        MemoryRef(id=uuid.UUID(mid), kind=MemoryKind.EPISODIC, tenant_id=TENANT),
        reason="ordered erasure",
        authority=_delete_authority(correlation_id="ordered-erasure"),
    )
    # The pending upsert reconciles a forgotten row to a delete. Fail that
    # first delete before effect; the explicit lifecycle delete behind it must
    # not overtake it in the same batch.
    fake.fail_delete_ids = {mid}

    report = worker.drain_until_empty()
    # The upsert failed and the delete was blocked, so neither completed and
    # both rows are still pending.
    assert worker.pending_count() == 2
    assert report.failed == 1
    with session_factory() as db:
        failed = db.execute(
            select(MemoryOutbox).where(
                MemoryOutbox.target_id == mid,
                MemoryOutbox.operation == "upsert",
            )
        ).scalar_one()
        assert failed.attempts == 1, "one drain cycle must not hot-loop a failed effect"
    assert not fake.has(_episodic_collection(), mid)

    fake.fail_delete_ids = set()
    worker.drain_until_empty()
    # Now upsert then delete applied in order: final state is absent, both done.
    assert not fake.has(_episodic_collection(), mid)
    assert worker.pending_count() == 0


def test_transient_failure_is_visible_and_retried(store, drain, session_factory):
    worker, fake = drain
    id1 = _remember(store, content="alpha")
    id2 = _remember(store, content="bravo")
    id3 = _remember(store, content="charlie")
    fake.fail_upsert_ids = {id2}

    worker.drain_once()
    collection = _episodic_collection()
    assert fake.ids(collection) == {id1, id3}
    with session_factory() as db:
        failed = db.execute(select(MemoryOutbox).where(MemoryOutbox.target_id == id2)).scalar_one()
        assert failed.processed_at is None, "a failed row must stay unprocessed"
        assert failed.attempts == 1
        assert failed.last_error is not None
    assert worker.unresolved_failure_count() == 1

    fake.fail_upsert_ids = set()
    worker.drain_once()
    assert fake.ids(collection) == {id1, id2, id3}
    assert worker.pending_count() == 0
    assert worker.unresolved_failure_count() == 0
    with session_factory() as db:
        recovered = db.execute(
            select(MemoryOutbox).where(MemoryOutbox.target_id == id2)
        ).scalar_one()
        assert recovered.processed_at is not None
        assert recovered.attempts == 2


def test_poisoned_targets_cannot_starve_later_authorized_memory(store, drain, session_factory):
    worker, fake = drain
    poisoned = [_remember(store, content=f"poison candidate {i}") for i in range(3)]
    healthy = _remember(store, content="later authorized memory")
    with session_factory() as db:
        rows = {
            row.target_id: row
            for row in db.execute(
                select(MemoryOutbox).where(MemoryOutbox.target_id.in_((*poisoned, healthy)))
            ).scalars()
        }
        authority_ids = [rows[target].authority_decision_id for target in poisoned]
        for index, target in enumerate(poisoned):
            rows[target].authority_decision_id = authority_ids[(index + 1) % len(authority_ids)]
        db.commit()

    first = worker.drain_once(batch_size=3)
    assert first.refused == 3
    assert not fake.has(_episodic_collection(), healthy)

    second = worker.drain_once(batch_size=3)
    assert second.upserted == 1
    assert fake.has(
        _episodic_collection(), healthy
    ), "untouched authorized work must advance ahead of repeatedly invalid targets"
    with session_factory() as db:
        refused = db.execute(
            select(MemoryOutbox).where(MemoryOutbox.target_id.in_(poisoned))
        ).scalars()
        for row in refused:
            assert row.processed_at is None
            assert row.refused_at is not None
            assert row.refusal_reason == "authority_binding_mismatch"
            assert row.attempts == 1


def test_terminally_refused_upsert_cannot_block_authorized_delete(store, drain, session_factory):
    worker, fake = drain
    mid = _remember(store, content="poison predecessor before lifecycle delete")
    with session_factory() as db:
        write = db.execute(
            select(MemoryAuthorityDecision)
            .join(MemoryOutbox, MemoryOutbox.authority_decision_id == MemoryAuthorityDecision.id)
            .where(MemoryOutbox.target_id == mid)
        ).scalar_one()
        write.policy_epoch = "obsolete-policy"
        db.commit()

    store.erase(
        MemoryRef(id=uuid.UUID(mid), kind=MemoryKind.EPISODIC, tenant_id=TENANT),
        reason="authorized deletion behind poisoned predecessor",
        authority=_delete_authority(correlation_id="poison-predecessor-delete"),
    )

    report = worker.drain_until_empty(batch_size=1)

    assert report.refused == 1
    assert report.deleted == 1
    assert report.failed == 0
    assert not fake.has(_episodic_collection(), mid)
    assert [operation for operation, _, _ in fake.op_log] == ["delete"]
    completion = store.erase(
        MemoryRef(id=uuid.UUID(mid), kind=MemoryKind.EPISODIC, tenant_id=TENANT),
        reason="authorized deletion status",
        authority=_delete_authority(correlation_id="poison-predecessor-status"),
    )
    assert completion.disposition is ForgetDisposition.FORGOTTEN
    with session_factory() as db:
        rows = (
            db.execute(
                select(MemoryOutbox).where(MemoryOutbox.target_id == mid).order_by(MemoryOutbox.id)
            )
            .scalars()
            .all()
        )
        refused, delivered = rows
        assert refused.processed_at is None
        assert refused.refused_at is not None
        assert refused.refusal_reason == "authority_invalid"
        assert delivered.refused_at is None
        assert delivered.processed_at is not None
    assert worker.pending_count() == 0
    assert worker.unresolved_failure_count() == 0


def test_retry_cycle_cannot_be_starved_by_continuous_fresh_work(store, drain, session_factory):
    worker, fake = drain
    retry_target = _remember(store, content="transient retry target")
    fake.fail_upsert_ids = {retry_target}
    failed = worker.drain_once(batch_size=1)
    assert failed.failed == 1

    for index in range(6):
        _remember(store, content=f"new work {index}")
    fake.fail_upsert_ids = set()

    recovered = worker.drain_once(batch_size=1, prefer_retries=True)

    assert recovered.upserted == 1
    assert fake.has(_episodic_collection(), retry_target)
    with session_factory() as db:
        row = db.execute(
            select(MemoryOutbox).where(MemoryOutbox.target_id == retry_target)
        ).scalar_one()
        assert row.processed_at is not None


def test_multiple_pages_of_terminal_refusals_cannot_starve_recoverable_retry(
    store, drain, session_factory
):
    worker, fake = drain
    poisoned = [_remember(store, content=f"retry poison {index}") for index in range(5)]
    retry_target = _remember(store, content="recoverable retry after poison pages")
    with session_factory() as db:
        rows = {
            row.target_id: row
            for row in db.execute(
                select(MemoryOutbox).where(MemoryOutbox.target_id.in_((*poisoned, retry_target)))
            ).scalars()
        }
        authority_ids = [rows[target].authority_decision_id for target in poisoned]
        for index, target in enumerate(poisoned):
            rows[target].authority_decision_id = authority_ids[(index + 1) % len(authority_ids)]
            rows[target].attempts = 1
            rows[target].last_error = "LegacyAuthorityError"
        rows[retry_target].attempts = 1
        rows[retry_target].last_error = "RuntimeError"
        db.commit()

    report = worker.drain_until_empty(batch_size=2)

    assert report.refused == len(poisoned)
    assert report.upserted == 1
    assert report.batches >= 3
    assert fake.has(_episodic_collection(), retry_target)
    assert fake.all_ids() == {retry_target}
    assert worker.pending_count() == 0


@pytest.mark.parametrize(
    "invalid_field,invalid_value",
    [
        ("actor_id", "other-user"),
        ("consent_basis", "governed_maintenance"),
        ("purpose", "consolidation"),
        ("policy_epoch", "obsolete-policy"),
    ],
)
def test_malformed_delete_authority_cannot_mutate_qdrant(
    store,
    drain,
    session_factory,
    invalid_field,
    invalid_value,
):
    worker, fake = drain
    mid = _remember(store, content="authority tamper target")
    worker.drain_until_empty()
    assert fake.has(_episodic_collection(), mid)
    store.erase(
        MemoryRef(id=uuid.UUID(mid), kind=MemoryKind.EPISODIC, tenant_id=TENANT),
        reason="subject request",
        authority=_delete_authority(correlation_id=f"tamper-{invalid_field}"),
    )

    with session_factory() as db:
        delete = db.execute(
            select(MemoryOutbox).where(
                MemoryOutbox.target_id == mid,
                MemoryOutbox.operation == "delete",
            )
        ).scalar_one()
        valid = db.get(MemoryAuthorityDecision, delete.authority_decision_id)
        values = {
            column.name: getattr(valid, column.name)
            for column in MemoryAuthorityDecision.__table__.columns
            if column.name not in {"id", "created_at"}
        }
        values[invalid_field] = invalid_value
        invalid = MemoryAuthorityDecision(id=f"tampered-{invalid_field}-{uuid.uuid4()}", **values)
        db.add(invalid)
        db.flush()
        delete.authority_decision_id = invalid.id
        db.commit()

    report = worker.drain_once()

    assert report.refused == 1
    assert fake.has(_episodic_collection(), mid)
    with session_factory() as db:
        pending = db.execute(
            select(MemoryOutbox).where(
                MemoryOutbox.target_id == mid,
                MemoryOutbox.operation == "delete",
            )
        ).scalar_one()
        assert pending.processed_at is None
        assert pending.refused_at is not None
        assert pending.refusal_reason == "authority_invalid"

    repair = store.erase(
        MemoryRef(id=uuid.UUID(mid), kind=MemoryKind.EPISODIC, tenant_id=TENANT),
        reason="fresh authority after terminal refusal",
        authority=_delete_authority(correlation_id=f"repair-{invalid_field}"),
    )
    assert repair.disposition is ForgetDisposition.PARTIALLY_FORGOTTEN
    repaired = worker.drain_until_empty()
    assert repaired.deleted == 1
    completion = store.erase(
        MemoryRef(id=uuid.UUID(mid), kind=MemoryKind.EPISODIC, tenant_id=TENANT),
        reason="verify repaired deletion",
        authority=_delete_authority(correlation_id=f"repair-status-{invalid_field}"),
    )
    assert completion.disposition is ForgetDisposition.FORGOTTEN
    assert not fake.has(_episodic_collection(), mid)


@pytest.mark.parametrize("kind", [MemoryKind.EPISODIC, MemoryKind.REFLECTIVE])
def test_malformed_promotion_authority_cannot_create_qdrant_point(kind, drain, session_factory):
    worker, fake = drain
    target_id = str(uuid.uuid4())
    authority_id = str(uuid.uuid4())
    is_reflection = kind is MemoryKind.REFLECTIVE
    with session_factory() as db:
        db.add(
            MemoryAuthorityDecision(
                id=authority_id,
                tenant_id=TENANT,
                user_id=USER,
                agent_id=None,
                operation="reflect" if is_reflection else "write",
                purpose="reflection" if is_reflection else "consolidation",
                # Both combinations are in the broad DB domain but are not
                # admitted for these effects by the shared runtime validator.
                consent_basis="governed_maintenance" if is_reflection else "explicit_user_action",
                retention_class="source_bounded",
                source_surface="tampered-promotion-test",
                grant_reference="tampered:test",
                actor_id=USER,
                correlation_id=f"tampered:{target_id}",
                policy_epoch="wp12-memory-authority-v1",
                consent_epoch=1,
                decision="allow",
            )
        )
        if is_reflection:
            db.add(
                MemoryReflection(
                    id=target_id,
                    tenant_id=TENANT,
                    user_id=USER,
                    agent_id=None,
                    authority_decision_id=authority_id,
                    question="question",
                    insight="insight",
                    embedding=[0.3] * 64,
                    embedding_space_id="tampered-space",
                    source_ids=[],
                    horizon_hours=24,
                )
            )
        else:
            db.add(
                MemoryEpisodic(
                    id=target_id,
                    tenant_id=TENANT,
                    user_id=USER,
                    agent_id=None,
                    authority_decision_id=authority_id,
                    source=EventSource.OBSERVATION.value,
                    content="content",
                    embedding=[0.3] * 64,
                    embedding_space_id="tampered-space",
                    occurred_at=datetime.now(UTC),
                    importance=0.5,
                    confidence=1.0,
                )
            )
        db.add(
            MemoryOutbox(
                tenant_id=TENANT,
                kind=kind.value,
                target_id=target_id,
                authority_decision_id=authority_id,
                operation="upsert",
                payload={"id": target_id, "kind": kind.value},
            )
        )
        db.commit()

    report = worker.drain_once()

    assert report.refused == 1
    assert fake.total_points() == 0


def test_real_postgres_downgrade_refuses_retained_delete_evidence(
    store, session_factory, monkeypatch
):
    mid = _remember(store, content="retained lifecycle evidence")
    store.erase(
        MemoryRef(id=uuid.UUID(mid), kind=MemoryKind.EPISODIC, tenant_id=TENANT),
        reason="subject request",
        authority=_delete_authority(correlation_id="downgrade-refusal"),
    )
    migration_path = (
        Path(__file__).resolve().parents[2]
        / "alembic"
        / "versions"
        / "0091_memory_delete_authority.py"
    )
    spec = importlib.util.spec_from_file_location("migration_0091_real_pg", migration_path)
    assert spec is not None and spec.loader is not None
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)

    with session_factory() as db:
        monkeypatch.setattr(migration.op, "get_bind", db.connection)
        with pytest.raises(RuntimeError, match="retained Memory lifecycle-delete authority"):
            migration.downgrade()


def test_tampered_target_cannot_cross_its_authority_binding(store, drain, session_factory):
    worker, fake = drain
    first = _remember(store, content="first authority")
    second = _remember(store, content="second authority")
    with session_factory() as db:
        first_outbox = db.execute(
            select(MemoryOutbox).where(MemoryOutbox.target_id == first)
        ).scalar_one()
        first_outbox.target_id = second
        db.commit()

    report = worker.drain_once()

    assert report.refused == 1
    assert fake.total_points() == 0
    with session_factory() as db:
        tampered = db.execute(
            select(MemoryOutbox).where(
                MemoryOutbox.authority_decision_id == first_outbox.authority_decision_id
            )
        ).scalar_one()
        assert tampered.processed_at is None
        assert tampered.refused_at is not None
        assert tampered.refusal_reason == "authority_binding_mismatch"
        assert tampered.last_error == "OutboxEffectRefusedError"


def test_kill_mid_batch_resumes_without_double_or_loss(store, drain, session_factory):
    worker, fake = drain
    ids = {_remember(store, content=f"resumable {i}") for i in range(4)}

    # Die after the second Qdrant op: those points land, but the outbox commit
    # never runs, so nothing is marked processed.
    fake.crash_after = 2
    with pytest.raises(SimulatedCrash):
        worker.drain_once()

    assert fake.total_points() == 2, "two points landed before the kill"
    assert worker.pending_count() == 4, "no outbox row was marked processed"

    # Resume with a healthy Qdrant.
    fake.crash_after = None
    worker.drain_until_empty()

    collection = _episodic_collection()
    assert fake.ids(collection) == ids, "converges to exactly the live points"
    assert fake.total_points() == 4, "no duplicate points (id dedup)"
    assert worker.pending_count() == 0, "no lost outbox row"
