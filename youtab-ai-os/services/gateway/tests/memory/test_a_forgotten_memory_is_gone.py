"""A forgotten memory must actually be gone.

The invariant under test: **after erasure reports success, the memory is
unrecallable through every read path.** And its contrapositive, which is the
part that was broken: when that cannot be achieved, erasure must not report
success.

Before this suite's source change, ``MemoryStore.soft_forget`` wrote one
``memory_audit`` row with ``action="forget"`` and mutated nothing else. The row
survived in ``memory_episodic`` with its content and embedding intact, and
every read path returned it. The audit row — the record a data-subject erasure
request would be answered with — asserted the opposite of the truth.

Read paths enumerated here
--------------------------
The path list is not written out by hand. It is read from
``app.memory.store._EXCLUDED_PATHS``, the same tuple the store reports in each
``ForgetOutcome.paths_excluded``. ``test_every_claimed_path_is_asserted`` fails
if a name appears in that tuple without a corresponding assertion below, so the
store cannot widen its claim without this file being updated to prove it.

Database
--------
In-memory SQLite via ``create_all``, the pattern used by
``tests/youtab_chat/test_lifecycle_runtime.py`` for the chat tombstone this
erasure substrate is modelled on. SQLite enforces the table CHECK constraints,
which is what ``test_a_half_written_tombstone_cannot_commit`` depends on.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import pytest
from app.db.cognitive_memory_models import (
    MemoryArtifact,
    MemoryCompactionAudit,
    MemoryEngineering,
    MemoryLineageEdge,
    MemoryReflectionLink,
)
from app.memory.artifacts import (
    count_artifacts_for_memory,
    fetch_artifacts_for_memory_id,
)
from app.memory.authority import (
    MemoryAuthorityValidationError,
    MemoryConsentBasis,
    MemoryOperation,
    MemoryPurpose,
    MemoryRetentionClass,
    personal_write_authority,
)
from app.memory.compaction import run_compaction_in_session
from app.memory.contradiction.models import MemorySupersession
from app.memory.embedding.models import MemoryEmbeddingIdentity
from app.memory.lineage import fetch_episodic_for_score_breakdown
from app.memory.models import (
    MemoryAudit,
    MemoryAuthorityDecision,
    MemoryEntity,
    MemoryEpisodic,
    MemoryOutbox,
    MemoryProcedure,
    MemoryReflection,
    MemorySemantic,
    MemoryShortTerm,
)
from app.memory.ownership import MemoryOwnershipScope
from app.memory.recall_filters import (
    fetch_categories_for_memory_ids,
    fetch_memory_ids_for_engineering_kind,
)
from app.memory.store import _EXCLUDED_PATHS, MemoryStore
from app.memory.tombstone import (
    STATE_ACTIVE,
    STATE_ARCHIVED,
    STATE_FORGOTTEN,
    ForgetDisposition,
)
from app.memory.types import (
    EventSource,
    MemoryEvent,
    MemoryKind,
    MemoryRef,
    MemoryScope,
    RedactionState,
)
from sqlalchemy import create_engine, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

TENANT = "tenant-forget"
USER = "user-forget"
SECRET = "my home address is 12 Rue Nowhere and my card ends 4417"


def _reader_scope() -> MemoryOwnershipScope:
    """ND-09 read scope for USER's own memory.

    #347 made the recall-filter / lineage / episode_count reads take a
    canonical ownership scope. Every row these probes touch is owned by USER,
    so a private principal scope reaches exactly them.
    """
    return MemoryOwnershipScope.private(tenant_id=TENANT, principal_user_id=USER)


def _operator_scope() -> MemoryOwnershipScope:
    """ND-09 organization-operator scope for the compaction sweep.

    Compaction reads every principal's episodic rows by design; this is the
    constructor #347 provides to say so.
    """
    return MemoryOwnershipScope.organization_operator(tenant_id=TENANT, principal_user_id=USER)


_TABLES = (
    MemoryAuthorityDecision.__table__,
    MemoryEpisodic.__table__,
    MemoryReflection.__table__,
    # The category UNION in recall_filters spans all four storage layers, so
    # semantic + procedural must exist even though nothing writes to them here.
    MemorySemantic.__table__,
    MemoryProcedure.__table__,
    MemoryEntity.__table__,
    MemoryShortTerm.__table__,
    MemoryAudit.__table__,
    MemoryOutbox.__table__,
    MemoryArtifact.__table__,
    MemoryEngineering.__table__,
    MemoryReflectionLink.__table__,
    MemoryLineageEdge.__table__,
    MemoryCompactionAudit.__table__,
    # ADR-0043 (stacked): recall now conjoins a not_superseded predicate, so the
    # supersession edge table must exist wherever fetch_*_candidates runs.
    MemorySupersession.__table__,
    # ADR-0052 (integration): insert_episodic now records an embedding identity,
    # so the identity table must exist wherever the store inserts a memory.
    MemoryEmbeddingIdentity.__table__,
)


@pytest.fixture
def fg_session_factory() -> Iterator[sessionmaker]:
    """An isolated in-memory database carrying the memory tables."""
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


@pytest.fixture
def fg_store(fg_session_factory: sessionmaker) -> MemoryStore:
    return MemoryStore(session_factory=fg_session_factory)


def _remember(store: MemoryStore, *, content: str = SECRET, user_id: str = USER) -> MemoryRef:
    """Insert one episodic memory with an embedding, and return its ref."""
    return store.insert_episodic(
        event=MemoryEvent(
            scope=MemoryScope(tenant_id=TENANT, user_id=user_id),
            authority=_write_authority(user_id),
            kind=MemoryKind.EPISODIC,
            source=EventSource.OBSERVATION,
            content=content,
            occurred_at=datetime.now(UTC),
        ),
        embedding=[0.5] * 8,
        importance=0.9,
        redacted_content=content,
        redaction_state=RedactionState.NONE,
        pii_flags=["address"],
    )


def _write_authority(user_id: str = USER):
    return personal_write_authority(
        tenant_id=TENANT,
        user_id=user_id,
        agent_id=None,
        operation=MemoryOperation.WRITE,
        purpose=MemoryPurpose.CONSOLIDATION,
        consent_basis=MemoryConsentBasis.GOVERNED_MAINTENANCE,
        retention_class=MemoryRetentionClass.SOURCE_BOUNDED,
        source_surface="forget-test",
        correlation_id=f"forget-test:{user_id}",
    )


def _reflection_authority(user_id: str = USER):
    return personal_write_authority(
        tenant_id=TENANT,
        user_id=user_id,
        agent_id=None,
        operation=MemoryOperation.REFLECT,
        purpose=MemoryPurpose.REFLECTION,
        consent_basis=MemoryConsentBasis.INHERITED_SOURCE_GRANT,
        retention_class=MemoryRetentionClass.SOURCE_BOUNDED,
        source_surface="forget-test",
        correlation_id=f"forget-reflection:{user_id}",
    )


def _delete_authority(user_id: str = USER, *, correlation_id: str = "dsr-1"):
    return personal_write_authority(
        tenant_id=TENANT,
        user_id=user_id,
        agent_id=None,
        operation=MemoryOperation.DELETE,
        purpose=MemoryPurpose.LIFECYCLE,
        consent_basis=MemoryConsentBasis.EXPLICIT_USER_ACTION,
        retention_class=MemoryRetentionClass.USER_MANAGED,
        source_surface="memory-lifecycle-test",
        correlation_id=correlation_id,
    )


def _sqlite_now() -> datetime:
    """A naive 'now' comparable with timestamps read back from SQLite.

    SQLite has no timezone type, so a ``DateTime(timezone=True)`` column round
    trips as naive. ``is_compaction_candidate`` subtracts ``now - created_at``,
    which raises ``TypeError`` on mixed awareness. Under PostgreSQL both sides
    are aware and the production call site passes an aware ``now``; this helper
    exists only so the SQLite harness can compare like with like.
    """
    return datetime.now(UTC).replace(tzinfo=None)


def _attach_children(factory: sessionmaker, ref: MemoryRef) -> None:
    """Attach the content-bearing child rows a real memory accumulates."""
    with factory() as db:
        db.add(
            MemoryArtifact(
                id=uuid.uuid4().hex,
                memory_id=str(ref.id),
                tenant_id=TENANT,
                artifact_kind="text",
                storage_ref=f"minio://bucket/{SECRET}",
                mime_type="text/plain",
                size_bytes=len(SECRET),
                artifact_metadata={"note": SECRET},
            )
        )
        db.add(
            MemoryEngineering(
                id=uuid.uuid4().hex,
                memory_id=str(ref.id),
                tenant_id=TENANT,
                engineering_kind="human_preference",
                cognitive_category="episodic",
                payload={"verbatim": SECRET},
            )
        )
        db.commit()


# ---------------------------------------------------------------------------
# Per-path probes. Each returns True when the path can still reach the memory.
# ---------------------------------------------------------------------------


def _probe_fetch_episodic_candidates(factory, store, memory_id: str) -> bool:
    rows = store.fetch_episodic_candidates(
        tenant_id=TENANT,
        user_id=USER,
        time_window_start=None,
        time_window_end=None,
        agent_id=None,
        limit=100,
    )
    return any(r.id == memory_id for r in rows)


def _probe_fetch_reflection_candidates(factory, store, memory_id: str) -> bool:
    rows = store.fetch_reflection_candidates(
        tenant_id=TENANT, user_id=USER, agent_id=None, limit=100
    )
    return any(r.id == memory_id for r in rows)


def _probe_episode_count(factory, store, memory_id: str) -> bool:
    # The memory under test is the only episodic row the tests insert for
    # this tenant, so a non-zero count is reachability. ND-09 made
    # episode_count scope-taking; the row is owned by USER.
    scope = MemoryOwnershipScope.private(tenant_id=TENANT, principal_user_id=USER)
    return store.episode_count(scope) > 0


def _probe_mark_accessed(factory, store, memory_id: str, kind=MemoryKind.EPISODIC) -> bool:
    """Does ``mark_accessed`` still touch the row?

    Measures the *delta*, not the absolute count: this probe mutates state, so
    an absolute ``access_count > 0`` would stay true from an earlier call and
    report reachability that no longer exists.
    """
    model = MemoryEpisodic if kind is MemoryKind.EPISODIC else MemoryReflection

    def _count() -> int | None:
        with factory() as db:
            row = db.get(model, memory_id)
            return None if row is None else (row.access_count or 0)

    def _scope() -> tuple[str, str | None]:
        # Re-apply the row's OWN scope so the write is no broader than the
        # read (mark_accessed now requires it). A gone/erased row yields a
        # non-matching scope, so the probe is a faithful no-op there.
        with factory() as db:
            row = db.get(model, memory_id)
            return (row.tenant_id, row.user_id) if row is not None else ("__gone__", None)

    before = _count()
    _tid, _uid = _scope()
    store.mark_accessed(kind=kind, ids=[memory_id], tenant_id=_tid, user_id=_uid)
    after = _count()
    if before is None or after is None:
        return False
    return after > before


def _probe_lineage_score_breakdown(factory, store, memory_id: str) -> bool:
    with factory() as db:
        try:
            found = fetch_episodic_for_score_breakdown(
                db, scope=_reader_scope(), memory_id=memory_id
            )
        except TypeError:
            # The function computes ``datetime.now(timezone.utc) - row.created_at``
            # with a hardcoded aware clock, which raises under SQLite's naive
            # column. It can only get that far having already SELECTed the row,
            # so reaching this branch *is* reachability — the strongest reading
            # available, and it cannot mask an exclusion (an excluded row
            # returns None before the subtraction).
            return True
        return found is not None


def _probe_category_union(factory, store, memory_id: str) -> bool:
    with factory() as db:
        return memory_id in fetch_categories_for_memory_ids(
            db, scope=_reader_scope(), memory_ids=[memory_id]
        )


def _probe_artifacts_fetch(factory, store, memory_id: str) -> bool:
    with factory() as db:
        return bool(fetch_artifacts_for_memory_id(db, scope=_reader_scope(), memory_id=memory_id))


def _probe_artifacts_count(factory, store, memory_id: str) -> bool:
    with factory() as db:
        return count_artifacts_for_memory(db, scope=_reader_scope(), memory_id=memory_id) > 0


def _probe_engineering_kind(factory, store, memory_id: str) -> bool:
    with factory() as db:
        return memory_id in fetch_memory_ids_for_engineering_kind(
            db, scope=_reader_scope(), engineering_kind="human_preference"
        )


def _probe_compaction_scan(factory, store, memory_id: str) -> bool:
    """Does the compaction sweep still examine the row?"""
    with factory() as db:
        result = run_compaction_in_session(
            db, store, scope=_operator_scope(), dry_run=True, now=_sqlite_now()
        )
        db.rollback()
    return result.rows_examined > 0


#: ``{path name: (probe, kinds the path can reach)}``.
#:
#: Kind matters: ``fetch_reflection_candidates`` queries ``memory_reflective``
#: and so cannot reach an episodic row, while ``episode_count`` and the lineage
#: score lookup query ``memory_episodic`` and cannot reach a reflection. Marking
#: applicability explicitly is what lets the headline test assert a *premise* —
#: "every applicable path reached this memory before erasure" — instead of
#: quietly passing on paths that were never going to return the row.
#:
#: The union of the names must equal ``store._EXCLUDED_PATHS``; see
#: ``test_every_claimed_path_is_asserted``.
_EPISODIC = (MemoryKind.EPISODIC,)
_REFLECTIVE = (MemoryKind.REFLECTIVE,)
_BOTH = (MemoryKind.EPISODIC, MemoryKind.REFLECTIVE)

PATH_PROBES: dict[str, tuple[object, tuple]] = {
    "store.fetch_episodic_candidates": (_probe_fetch_episodic_candidates, _EPISODIC),
    "store.episode_count": (_probe_episode_count, _EPISODIC),
    "compaction.run_compaction_in_session": (_probe_compaction_scan, _EPISODIC),
    "lineage.fetch_episodic_for_score_breakdown": (
        _probe_lineage_score_breakdown,
        _EPISODIC,
    ),
    "store.fetch_reflection_candidates": (_probe_fetch_reflection_candidates, _REFLECTIVE),
    "store.mark_accessed": (_probe_mark_accessed, _BOTH),
    "recall_filters.fetch_categories_for_memory_ids": (_probe_category_union, _BOTH),
    "artifacts.fetch_artifacts_for_memory_id": (_probe_artifacts_fetch, _BOTH),
    "artifacts.count_artifacts_for_memory": (_probe_artifacts_count, _BOTH),
    "recall_filters.fetch_memory_ids_for_engineering_kind": (
        _probe_engineering_kind,
        _BOTH,
    ),
}


def _probes_for(kind) -> dict:
    """The probes that can reach a memory of ``kind``."""
    return {name: probe for name, (probe, kinds) in PATH_PROBES.items() if kind in kinds}


def _reach(factory, store, memory_id: str, kind) -> list[str]:
    """Names of applicable paths that can currently reach the memory."""
    hits = []
    for name, probe in _probes_for(kind).items():
        reached = (
            probe(factory, store, memory_id, kind)
            if name == "store.mark_accessed"
            else probe(factory, store, memory_id)
        )
        if reached:
            hits.append(name)
    return sorted(hits)


# ---------------------------------------------------------------------------
# The headline test.
# ---------------------------------------------------------------------------


def test_every_claimed_path_is_asserted() -> None:
    """The store may not claim a path this file does not probe.

    ``paths_excluded`` on a successful outcome is an assertion made to the
    caller. This test is what keeps that assertion honest: adding a name to
    ``_EXCLUDED_PATHS`` without adding a probe here fails.
    """
    assert set(PATH_PROBES) == set(_EXCLUDED_PATHS), (
        "probe coverage drifted from store._EXCLUDED_PATHS; "
        f"unprobed={sorted(set(_EXCLUDED_PATHS) - set(PATH_PROBES))} "
        f"stale={sorted(set(PATH_PROBES) - set(_EXCLUDED_PATHS))}"
    )


def test_a_forgotten_episodic_memory_is_unreachable_through_every_read_path(
    fg_session_factory: sessionmaker,
    fg_store: MemoryStore,
) -> None:
    """Store an episodic memory, erase it, prove every read path excludes it.

    This is the headline test. It fails on the pre-change source: ``soft_forget``
    wrote an audit row and returned ``None``, and every probe still reached the
    memory afterwards.
    """
    ref = _remember(fg_store)
    memory_id = str(ref.id)
    _attach_children(fg_session_factory, ref)

    # Premise: every applicable path reaches the memory while it is active.
    # Without this the "unreachable after" assertion could pass vacuously.
    expected = sorted(_probes_for(MemoryKind.EPISODIC))
    assert (
        _reach(fg_session_factory, fg_store, memory_id, MemoryKind.EPISODIC) == expected
    ), "test premise broken: an applicable path could not reach the live memory"

    outcome = fg_store.erase(ref, reason="data_subject_request", authority=_delete_authority())

    assert outcome.disposition is ForgetDisposition.PARTIALLY_FORGOTTEN
    assert outcome.succeeded is False
    assert "qdrant.vector_mirror" in outcome.paths_unexcluded

    # The invariant.
    still_reachable = _reach(fg_session_factory, fg_store, memory_id, MemoryKind.EPISODIC)
    assert not still_reachable, (
        f"erase() reported {outcome.disposition.value} but the memory is still "
        f"reachable through: {still_reachable}"
    )


def test_a_forgotten_reflection_is_unreachable_through_every_read_path(
    fg_session_factory: sessionmaker,
    fg_store: MemoryStore,
) -> None:
    """The same invariant for the reflective layer.

    Reflections feed the recall candidate pool through
    ``fetch_reflection_candidates``, so an erasure path that only covered
    episodic memory would leave a fully recallable copy of derived content.
    """
    source_ref = _remember(fg_store, content="authorized reflection source")
    ref = fg_store.insert_reflection(
        tenant_id=TENANT,
        user_id=USER,
        agent_id=None,
        question="what did they say?",
        insight=f"They said: {SECRET}",
        source_ids=[str(source_ref.id)],
        embedding=[0.5] * 8,
        horizon_hours=24,
        authority=_reflection_authority(),
    )
    memory_id = str(ref.id)
    _attach_children(fg_session_factory, ref)

    expected = sorted(_probes_for(MemoryKind.REFLECTIVE))
    assert (
        _reach(fg_session_factory, fg_store, memory_id, MemoryKind.REFLECTIVE) == expected
    ), "test premise broken: an applicable path could not reach the live reflection"

    outcome = fg_store.erase(ref, reason="data_subject_request", authority=_delete_authority())

    assert outcome.disposition is ForgetDisposition.PARTIALLY_FORGOTTEN
    still_reachable = _reach(fg_session_factory, fg_store, memory_id, MemoryKind.REFLECTIVE)
    assert not still_reachable, (
        f"erase() reported {outcome.disposition.value} but the reflection is still "
        f"reachable through: {still_reachable}"
    )

    with fg_session_factory() as db:
        row = db.get(MemoryReflection, memory_id)
        assert row.insight == ""
        assert row.question is None
        assert row.embedding is None
        assert row.memory_lifecycle_state == STATE_FORGOTTEN


def test_erasure_destroys_content_not_merely_hides_the_row(
    fg_session_factory: sessionmaker,
    fg_store: MemoryStore,
) -> None:
    """The shell must retain no content, and no embedding.

    A retained vector is retained content: nearest-neighbour probing recovers
    the memory's meaning with the text gone.
    """
    ref = _remember(fg_store)
    fg_store.erase(ref, reason="data_subject_request", authority=_delete_authority())

    with fg_session_factory() as db:
        row = db.get(MemoryEpisodic, str(ref.id))
        assert row is not None, "the shell + tombstone are retained on purpose"
        assert row.content == ""
        assert row.embedding is None
        assert row.content_raw_ref is None
        assert row.tags == []
        assert row.entities == []
        assert row.pii_flags == []
        assert row.provenance == {}
        assert row.memory_lifecycle_state == STATE_FORGOTTEN
        assert row.forgotten_at is not None
        assert row.tombstone_id is not None
        assert row.content_erased_at is not None
        assert SECRET not in (row.content or "")


def test_erasure_enqueues_the_vector_mirror_delete(
    fg_session_factory: sessionmaker,
    fg_store: MemoryStore,
) -> None:
    """The mirror learns about the erasure through the same outbox as the write."""
    ref = _remember(fg_store)
    fg_store.erase(ref, reason="data_subject_request", authority=_delete_authority())

    with fg_session_factory() as db:
        rows = (
            db.execute(select(MemoryOutbox).where(MemoryOutbox.target_id == str(ref.id)))
            .scalars()
            .all()
        )
        delete = next(row for row in rows if row.operation == "delete")
        decision = db.get(MemoryAuthorityDecision, delete.authority_decision_id)
        audit = db.execute(
            select(MemoryAudit)
            .where(MemoryAudit.target_id == str(ref.id))
            .order_by(MemoryAudit.id.desc())
            .limit(1)
        ).scalar_one()
    ops = [row.operation for row in rows]
    assert "upsert" in ops, "the write path enqueues an upsert"
    assert "delete" in ops, "erasure must enqueue the matching delete"
    assert decision is not None
    assert decision.operation == "delete"
    assert decision.purpose == "lifecycle"
    assert decision.user_id == USER
    assert audit.authority_decision_id == decision.id


def test_erasure_refuses_wrong_principal_before_any_mutation(
    fg_session_factory: sessionmaker,
    fg_store: MemoryStore,
) -> None:
    ref = _remember(fg_store)
    with pytest.raises(MemoryAuthorityValidationError):
        fg_store.erase(
            ref,
            reason="cross-principal attempt",
            authority=_delete_authority("other-user", correlation_id="wrong-principal"),
        )

    with fg_session_factory() as db:
        row = db.get(MemoryEpisodic, str(ref.id))
        deletes = db.execute(
            select(MemoryOutbox).where(
                MemoryOutbox.target_id == str(ref.id),
                MemoryOutbox.operation == "delete",
            )
        ).scalars()
        assert row.memory_lifecycle_state == STATE_ACTIVE
        assert list(deletes) == []


def test_erasure_refuses_write_authority_before_any_mutation(
    fg_session_factory: sessionmaker,
    fg_store: MemoryStore,
) -> None:
    ref = _remember(fg_store)
    with pytest.raises(MemoryAuthorityValidationError):
        fg_store.erase(ref, reason="wrong operation", authority=_write_authority())

    with fg_session_factory() as db:
        assert db.get(MemoryEpisodic, str(ref.id)).memory_lifecycle_state == STATE_ACTIVE


def test_erasure_is_idempotent_under_the_same_authorization(
    fg_session_factory: sessionmaker,
    fg_store: MemoryStore,
) -> None:
    """A repeated erasure request re-derives one tombstone, not two."""
    ref = _remember(fg_store)
    first = fg_store.erase(ref, reason="data_subject_request", authority=_delete_authority())
    second = fg_store.erase(ref, reason="data_subject_request", authority=_delete_authority())

    assert first.disposition is ForgetDisposition.PARTIALLY_FORGOTTEN
    assert second.disposition is ForgetDisposition.PARTIALLY_FORGOTTEN
    assert second.tombstone_id == first.tombstone_id
    with fg_session_factory() as db:
        deletes = list(
            db.execute(
                select(MemoryOutbox).where(
                    MemoryOutbox.target_id == str(ref.id),
                    MemoryOutbox.operation == "delete",
                )
            ).scalars()
        )
    assert len(deletes) == 1, "a repeated poll must not duplicate an already-pending delete"


def test_unrelated_processed_delete_cannot_complete_current_tombstone(
    fg_session_factory: sessionmaker,
    fg_store: MemoryStore,
) -> None:
    ref = _remember(fg_store)
    first = fg_store.erase(ref, reason="data_subject_request", authority=_delete_authority())
    assert first.disposition is ForgetDisposition.PARTIALLY_FORGOTTEN

    with fg_session_factory() as db:
        rows = list(
            db.execute(
                select(MemoryOutbox)
                .where(MemoryOutbox.target_id == str(ref.id))
                .order_by(MemoryOutbox.id)
            ).scalars()
        )
        upsert = next(row for row in rows if row.operation == "upsert")
        delete = next(row for row in rows if row.operation == "delete")
        # A processed row carrying the original write authority is not a
        # lifecycle receipt even when its target and tombstone payload match.
        delete.authority_decision_id = upsert.authority_decision_id
        delete.processed_at = datetime.now(UTC)
        db.commit()

    polled = fg_store.erase(
        ref,
        reason="data_subject_request_status",
        authority=_delete_authority(correlation_id="dsr-status"),
    )

    assert polled.disposition is ForgetDisposition.PARTIALLY_FORGOTTEN
    assert polled.paths_unexcluded == ("qdrant.vector_mirror",)
    with fg_session_factory() as db:
        pending_valid_delete = db.execute(
            select(MemoryOutbox)
            .join(
                MemoryAuthorityDecision,
                MemoryAuthorityDecision.id == MemoryOutbox.authority_decision_id,
            )
            .where(
                MemoryOutbox.target_id == str(ref.id),
                MemoryOutbox.operation == "delete",
                MemoryOutbox.processed_at.is_(None),
                MemoryAuthorityDecision.operation == "delete",
            )
        ).scalar_one()
        assert pending_valid_delete.payload["tombstone_id"] == first.tombstone_id


# ---------------------------------------------------------------------------
# The audit row must carry the true disposition.
# ---------------------------------------------------------------------------


def _audit_rows(factory, memory_id: str) -> list[MemoryAudit]:
    with factory() as db:
        return list(
            db.execute(
                select(MemoryAudit)
                .where(MemoryAudit.target_id == memory_id)
                .order_by(MemoryAudit.id)
            )
            .scalars()
            .all()
        )


def test_audit_records_the_true_disposition_for_each_outcome(
    fg_session_factory: sessionmaker,
    fg_store: MemoryStore,
) -> None:
    """Three different outcomes must write three different attestations.

    This fails against an implementation that writes ``action="forget"``
    unconditionally: all three rows would read ``forget``, and the archived and
    absent cases would both be attested as erasure.
    """
    erased = _remember(fg_store, content="erase me")
    decayed = _remember(fg_store, content="decay me")
    absent = MemoryRef(id=uuid.uuid4(), kind=MemoryKind.EPISODIC, tenant_id=TENANT)

    fg_store.erase(erased, reason="data_subject_request", authority=_delete_authority())
    fg_store.soft_forget(decayed, reason="compaction_low_signal")
    fg_store.erase(
        absent,
        reason="data_subject_request",
        authority=_delete_authority(correlation_id="dsr-2"),
    )

    erased_audit = _audit_rows(fg_session_factory, str(erased.id))[-1]
    assert erased_audit.action == "forget_partial"
    assert erased_audit.details["disposition"] == "partially_forgotten"
    assert erased_audit.details["content_erased"] is True
    assert erased_audit.details["tombstone_id"]

    decayed_audit = _audit_rows(fg_session_factory, str(decayed.id))[-1]
    assert (
        decayed_audit.action == "archive"
    ), "a decay pass must not attest to an erasure it did not perform"
    assert decayed_audit.details["disposition"] == "archived"
    assert decayed_audit.details["content_erased"] is False
    assert decayed_audit.details["content_retained"] is True

    absent_audit = _audit_rows(fg_session_factory, str(absent.id))[-1]
    assert absent_audit.action == "forget_failed"
    assert absent_audit.details["disposition"] == "not_forgotten"
    assert absent_audit.details["content_erased"] is False


def test_no_audit_row_may_claim_erasure_over_a_recallable_memory(
    fg_session_factory: sessionmaker,
    fg_store: MemoryStore,
) -> None:
    """Cross-check every ``forget`` attestation against the row it describes.

    This is the defect stated as an invariant over the audit trail, independent
    of which code path wrote it: if a row says ``action="forget"``, the memory
    it names must not be recallable. On the pre-change source this fails for
    every erasure and every compaction sweep.
    """
    erased = _remember(fg_store, content="erase me")
    decayed = _remember(fg_store, content="decay me")
    fg_store.erase(erased, reason="data_subject_request", authority=_delete_authority())
    fg_store.soft_forget(decayed, reason="compaction_low_signal")

    with fg_session_factory() as db:
        claims = (
            db.execute(select(MemoryAudit.target_id).where(MemoryAudit.action == "forget"))
            .scalars()
            .all()
        )

    liars = []
    for target_id in claims:
        with fg_session_factory() as db:
            row = db.get(MemoryEpisodic, target_id)
        if row is not None and row.memory_lifecycle_state != STATE_FORGOTTEN:
            liars.append(target_id)
    assert not liars, f"memory_audit claims action='forget' over recallable memories: {liars}"


# ---------------------------------------------------------------------------
# Fail closed: a path that cannot exclude must not report success.
# ---------------------------------------------------------------------------


def test_a_kind_without_tombstone_substrate_is_not_reported_forgotten(
    fg_session_factory: sessionmaker,
    fg_store: MemoryStore,
) -> None:
    """SHORT_TERM has no lifecycle columns, so no read path can exclude it.

    ``erase`` must refuse rather than attest. This is the fail-closed branch:
    the substrate is genuinely absent, so success is unachievable.
    """
    fg_store.insert_short_term(
        MemoryEvent(
            scope=MemoryScope(tenant_id=TENANT, user_id=USER, run_id="run-1"),
            authority=_write_authority(),
            kind=MemoryKind.SHORT_TERM,
            source=EventSource.OBSERVATION,
            content=SECRET,
        ),
        role="user",
        seq=0,
    )

    ref = MemoryRef(id=uuid.uuid4(), kind=MemoryKind.SHORT_TERM, tenant_id=TENANT)
    outcome = fg_store.erase(ref, reason="data_subject_request", authority=_delete_authority())

    assert outcome.disposition is ForgetDisposition.NOT_FORGOTTEN
    assert outcome.succeeded is False
    assert outcome.paths_unexcluded, "a refusal must name what it could not close"
    assert _audit_rows(fg_session_factory, str(ref.id))[-1].action == "forget_failed"


def test_derived_reflection_text_yields_a_partial_disposition(
    fg_session_factory: sessionmaker,
    fg_store: MemoryStore,
) -> None:
    """A reflection quoting the memory is content erasure cannot reach.

    Deleting the reflection would destroy other memories' contribution to it,
    so the gap is reported instead of guessed at. ``PARTIALLY_FORGOTTEN`` is
    not success, and the audit row says ``forget_partial``.
    """
    ref = _remember(fg_store)
    fg_store.insert_reflection(
        tenant_id=TENANT,
        user_id=USER,
        agent_id=None,
        question="what does the user prefer?",
        insight=f"The user said: {SECRET}",
        source_ids=[str(ref.id)],
        embedding=[0.1] * 8,
        horizon_hours=24,
        authority=_reflection_authority(),
    )

    outcome = fg_store.erase(ref, reason="data_subject_request", authority=_delete_authority())

    assert outcome.disposition is ForgetDisposition.PARTIALLY_FORGOTTEN
    assert outcome.succeeded is False
    assert set(outcome.paths_unexcluded) == {
        "qdrant.vector_mirror",
        "memory.reflective:derived_insight_text",
    }
    assert outcome.details["citing_reflection_ids"]

    audit = _audit_rows(fg_session_factory, str(ref.id))[-1]
    assert audit.action == "forget_partial"
    assert audit.details["disposition"] == "partially_forgotten"

    # The primary row is still erased — a partial disposition reports an
    # incomplete result, it does not decline to act.
    with fg_session_factory() as db:
        row = db.get(MemoryEpisodic, str(ref.id))
        assert row.memory_lifecycle_state == STATE_FORGOTTEN
        assert row.content == ""


def test_a_half_written_tombstone_cannot_commit(
    fg_session_factory: sessionmaker,
) -> None:
    """The CHECK constraint refuses a row that claims erasure without proof.

    Mirrors ``ck_youtab_chat_thread_tombstone_shape`` from migration 0044. This
    is what makes a crash mid-erasure unable to leave a false attestation:
    there is no committable row that says ``forgotten`` with no erasure time.
    """
    with fg_session_factory() as db:
        authority_id = uuid.uuid4().hex
        authority = _write_authority()
        db.add(
            MemoryAuthorityDecision(
                id=authority_id,
                tenant_id=TENANT,
                user_id=USER,
                agent_id=None,
                workspace_id=None,
                membership_id=None,
                membership_generation=None,
                workspace_authorization_version=None,
                workspace_epoch=None,
                operation=authority.operation.value,
                purpose=authority.purpose.value,
                consent_basis=authority.consent_basis.value,
                retention_class=authority.retention_class.value,
                retention_expires_at=None,
                source_surface=authority.source_surface,
                grant_reference=authority.grant_reference,
                actor_id=authority.actor_id,
                correlation_id=authority.correlation_id,
                policy_epoch=authority.policy_epoch,
                consent_epoch=authority.consent_epoch,
                decision="allow",
            )
        )
        db.flush()
        db.add(
            MemoryEpisodic(
                id=uuid.uuid4().hex,
                tenant_id=TENANT,
                user_id=USER,
                authority_decision_id=authority_id,
                source="observation",
                content="half written",
                occurred_at=datetime.now(UTC),
                importance=0.5,
                confidence=1.0,
                tags=[],
                entities=[],
                pii_flags=[],
                provenance={},
                reflected_into=[],
                memory_lifecycle_state=STATE_FORGOTTEN,
                # forgotten_at / tombstone_id / content_erased_at deliberately unset
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()


def test_lifecycle_state_domain_is_closed(fg_session_factory: sessionmaker) -> None:
    """An invented state cannot be stored.

    The read-path predicates test ``state == 'active'``, so an unknown state
    would be excluded from retrieval without any code noticing. The CHECK makes
    that unrepresentable instead of merely unlikely.
    """
    with fg_session_factory() as db:
        with pytest.raises(IntegrityError):
            db.execute(
                text(
                    "INSERT INTO memory_episodic "
                    "(id, tenant_id, source, content, occurred_at, access_count, "
                    " importance, confidence, tags, entities, pii_flags, "
                    " redaction_state, decay_floor, pinned, provenance, "
                    " reflected_into, cognitive_category, memory_lifecycle_state) "
                    "VALUES ('x', :t, 'observation', 'c', :now, 0, 0.5, 1.0, "
                    "'[]', '[]', '[]', 'none', 0.0, 0, '{}', '[]', 'episodic', "
                    "'quietly_deleted')"
                ),
                {"t": TENANT, "now": datetime.now(UTC)},
            )
            db.commit()


# ---------------------------------------------------------------------------
# The decay policy survives, and stays distinct from erasure.
# ---------------------------------------------------------------------------


def test_decay_excludes_from_retrieval_but_retains_content(
    fg_session_factory: sessionmaker,
    fg_store: MemoryStore,
) -> None:
    """``compaction_low_signal`` is decay, not erasure — and it now does something.

    Before the change this path also mutated nothing, so a swept memory kept
    being recalled and kept being re-swept on every pass.
    """
    ref = _remember(fg_store, content="cold but not erased")
    outcome = fg_store.soft_forget(ref, reason="compaction_low_signal")

    assert outcome.disposition is ForgetDisposition.ARCHIVED
    assert outcome.succeeded is False, "decay is not an erasure success"
    assert outcome.content_erased_at is None

    # Excluded from retrieval.
    assert not _probe_fetch_episodic_candidates(fg_session_factory, fg_store, str(ref.id))
    assert not _probe_compaction_scan(fg_session_factory, fg_store, str(ref.id))

    # Content retained, and the row still exists for introspection.
    with fg_session_factory() as db:
        row = db.get(MemoryEpisodic, str(ref.id))
        assert row.memory_lifecycle_state == STATE_ARCHIVED
        assert row.content == "cold but not erased"
        assert row.embedding is not None
        assert row.tombstone_id is None
    assert (
        fg_store.episode_count(
            MemoryOwnershipScope.private(tenant_id=TENANT, principal_user_id=USER)
        )
        == 1
    )


def test_decay_cannot_resurrect_an_erased_memory(
    fg_session_factory: sessionmaker,
    fg_store: MemoryStore,
) -> None:
    """A later compaction pass must not walk a tombstone back to 'archived'."""
    ref = _remember(fg_store)
    fg_store.erase(ref, reason="data_subject_request", authority=_delete_authority())
    outcome = fg_store.soft_forget(ref, reason="compaction_low_signal")

    assert outcome.disposition is ForgetDisposition.PARTIALLY_FORGOTTEN
    with fg_session_factory() as db:
        assert db.get(MemoryEpisodic, str(ref.id)).memory_lifecycle_state == STATE_FORGOTTEN


def test_a_new_memory_is_active_and_reachable(
    fg_session_factory: sessionmaker,
    fg_store: MemoryStore,
) -> None:
    """The substrate is additive: nothing is excluded by default."""
    ref = _remember(fg_store)
    with fg_session_factory() as db:
        row = db.get(MemoryEpisodic, str(ref.id))
        assert row.memory_lifecycle_state == STATE_ACTIVE
        assert row.tombstone_id is None
    assert _probe_fetch_episodic_candidates(fg_session_factory, fg_store, str(ref.id))


def test_compaction_scan_cannot_make_low_importance_memory_unreachable(
    fg_session_factory: sessionmaker,
    fg_store: MemoryStore,
) -> None:
    """Low importance is not lifecycle authority, even for an operator scan."""
    old = _sqlite_now() - timedelta(days=400)
    ref = _remember(fg_store, content="ancient and unimportant")
    with fg_session_factory() as db:
        row = db.get(MemoryEpisodic, str(ref.id))
        row.occurred_at = old
        row.created_at = old
        row.last_accessed_at = old
        row.importance = 0.0
        row.cognitive_category = "episodic"
        db.commit()

    with fg_session_factory() as db:
        first = run_compaction_in_session(
            db, fg_store, scope=_operator_scope(), dry_run=False, now=_sqlite_now()
        )
        db.commit()
    assert first.rows_examined == 1
    assert first.rows_forgotten == 0
    assert _probe_fetch_episodic_candidates(fg_session_factory, fg_store, str(ref.id))
    with fg_session_factory() as db:
        row = db.get(MemoryEpisodic, str(ref.id))
        assert row.memory_lifecycle_state == STATE_ACTIVE
        assert row.content == "ancient and unimportant"

    with fg_session_factory() as db:
        second = run_compaction_in_session(
            db, fg_store, scope=_operator_scope(), dry_run=False, now=_sqlite_now()
        )
        db.commit()
    assert second.rows_examined == 1, "the preserved source remains visible to later analysis"
    assert second.rows_forgotten == 0


# ---------------------------------------------------------------------------
# The stub must not read as a completed sweep.
# ---------------------------------------------------------------------------


def test_forgetting_sweep_refuses_instead_of_reporting_zero() -> None:
    """``{"archived": 0}`` reads as "ran, archived nothing". It never ran.

    The sweep has no implementation and no scheduler, so it refuses. This test
    fails against the previous body, which returned a valid-looking result.
    """
    import asyncio

    from app.memory.consolidation import ForgettingSweepNotImplemented, forgetting_sweep

    with pytest.raises(ForgettingSweepNotImplemented):
        asyncio.run(forgetting_sweep(MemoryScope(tenant_id=TENANT, user_id=USER)))


def test_category_union_leg_coverage() -> None:
    """Guard the assumption in ``recall_filters._readable``.

    Its unfiltered leg for semantic/procedural is only safe while those tables
    have no tombstone columns. If one gains them, the helper must learn about
    it rather than silently admitting erased rows into the category map.
    """
    from app.memory.models import MemoryProcedure, MemorySemantic
    from app.memory.recall_filters import _readable

    for table in (MemoryEpisodic, MemoryReflection, MemorySemantic, MemoryProcedure):
        assert hasattr(table, "memory_lifecycle_state")
        assert "memory_lifecycle_state" in str(_readable(table))


# ---------------------------------------------------------------------------
# Cross-user erasure isolation — one user's forget must not destroy another's.
# ---------------------------------------------------------------------------


def _link_reflection(factory: sessionmaker, *, source_memory_id: str, reflection_id: str) -> None:
    """A first-class reflection link, the way the reflect path writes one."""
    with factory() as db:
        db.add(
            MemoryReflectionLink(
                id=uuid.uuid4().hex,
                source_memory_id=source_memory_id,
                reflection_id=reflection_id,
                tenant_id=TENANT,
            )
        )
        db.commit()


def _count_children(factory: sessionmaker, memory_id: str) -> tuple[int, int]:
    """(artifacts, engineering rows) currently attached to ``memory_id``."""
    with factory() as db:
        artifacts = db.query(MemoryArtifact).filter(MemoryArtifact.memory_id == memory_id).count()
        engineering = (
            db.query(MemoryEngineering).filter(MemoryEngineering.memory_id == memory_id).count()
        )
    return artifacts, engineering


def test_erasing_one_users_memory_leaves_another_users_children_and_reflection(
    fg_store, fg_session_factory
):
    """Erasing user A's memory must not touch user B's derived memories.

    Two users share one tenant (``/v1/orgs`` provisions many users into one
    ``org_id``, and ``org_id`` IS ``tenant_id``), so the erasure helpers'
    ``tenant_id`` filter is shared by both. Isolation therefore cannot rest on
    it — and it does not:

    * ``_destroy_children`` deletes rows whose ``memory_id`` is the erased
      memory. ``memory_id`` is a globally unique UUID that belongs to exactly
      one memory, hence one owner; B's children reference B's memory ids, never
      A's, so they are out of range. The ``tenant_id`` predicate is redundant.
    * ``_reflections_citing`` never *destroys* a reflection — it only reports
      which reflections cite the erased memory, so the disposition can be
      ``PARTIALLY_FORGOTTEN``. Its tenant-wide scan matches by the erased
      memory's unique id, so B's reflection (which cites B's memory) is neither
      reported nor blanked.

    This is the load-bearing regression guard for that reasoning: drop the
    ``memory_id`` predicate from ``_destroy_children`` and B's children die with
    A's erasure; make ``_reflections_citing`` blank what it finds and B's
    reflection dies too. Either regression fails here.
    """
    user_a = "user-a"
    user_b = "user-b"

    # User A: a memory, its content-bearing children, and a reflection A wrote
    # from that memory (both as a first-class link and in the legacy JSON array).
    mem_a = _remember(fg_store, content="A's private note", user_id=user_a)
    mem_a_id = str(mem_a.id)
    _attach_children(fg_session_factory, mem_a)
    refl_a = fg_store.insert_reflection(
        tenant_id=TENANT,
        user_id=user_a,
        agent_id=None,
        question="what does A care about?",
        insight="A cares about the note",
        source_ids=[mem_a_id],
        embedding=None,
        horizon_hours=168,
        authority=_reflection_authority(user_a),
    )
    refl_a_id = str(refl_a.id)
    _link_reflection(fg_session_factory, source_memory_id=mem_a_id, reflection_id=refl_a_id)

    # User B: an entirely independent memory, its own children, and B's own
    # reflection citing B's memory — same tenant, different owner.
    mem_b = _remember(fg_store, content="B's private note", user_id=user_b)
    mem_b_id = str(mem_b.id)
    _attach_children(fg_session_factory, mem_b)
    refl_b = fg_store.insert_reflection(
        tenant_id=TENANT,
        user_id=user_b,
        agent_id=None,
        question="what does B care about?",
        insight="B cares about the note",
        source_ids=[mem_b_id],
        embedding=None,
        horizon_hours=168,
        authority=_reflection_authority(user_b),
    )
    refl_b_id = str(refl_b.id)
    _link_reflection(fg_session_factory, source_memory_id=mem_b_id, reflection_id=refl_b_id)

    # Premise: both owners' children exist before the erasure.
    assert _count_children(fg_session_factory, mem_a_id) == (1, 1)
    assert _count_children(fg_session_factory, mem_b_id) == (1, 1)

    # User A erases their memory.
    outcome = fg_store.erase(
        MemoryRef(id=mem_a.id, kind=MemoryKind.EPISODIC, tenant_id=TENANT),
        reason="subject erasure request",
        authority=_delete_authority(user_a, correlation_id="auth-cross-user"),
    )

    # The erase reports A's own citing reflection, never B's — the tenant-wide
    # reflection scan matched by the erased memory's unique id, not by tenant.
    assert outcome.disposition is ForgetDisposition.PARTIALLY_FORGOTTEN
    citing = outcome.details.get("citing_reflection_ids", [])
    assert refl_a_id in citing
    assert refl_b_id not in citing, "B's reflection was pulled into A's erasure by tenant alone"

    # A's children are destroyed; B's are untouched.
    assert _count_children(fg_session_factory, mem_a_id) == (0, 0)
    assert _count_children(fg_session_factory, mem_b_id) == (
        1,
        1,
    ), "erasing A's memory destroyed B's children — the memory_id scope was lost"

    # No reflection is destroyed by an erasure (it is reported, not deleted), so
    # B's reflection survives fully intact, and A's still exists too.
    with fg_session_factory() as db:
        b_reflection = db.get(MemoryReflection, refl_b_id)
        assert b_reflection is not None, "B's reflection was destroyed by A's erasure"
        assert b_reflection.insight == "B cares about the note"
        assert b_reflection.user_id == user_b
        assert db.get(MemoryReflection, refl_a_id) is not None
