"""ND-09 — real-database proofs that memory ownership is enforced.

Every test in this file executes real SQL against the configured
database through the production read helpers. Nothing here is a stub
session: the point is precisely that the ``WHERE`` clause is right, and
a recording-session stub cannot prove that — it returns whatever it was
told regardless of the predicate.

The suite refuses to pass by accident. ``test_positive_control_*`` seeds
the same two-user data and asserts the *unscoped* query still sees both
rows, so if a future change made every read return nothing, the isolation
assertions would go green while the control failed.

Requires PostgreSQL (CI's gateway job runs the whole suite against a real
server; ``DATABASE_URL`` locally). SQLite would prove less — ``UNION ALL``
inside ``IN`` and boolean literal rendering both differ — so the file
skips rather than pretend.
"""

from __future__ import annotations

import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
import sqlalchemy as sa
from app.db.cognitive_memory_models import (
    MemoryArtifact,
    MemoryCompactionAudit,
    MemoryEngineering,
    MemoryLineageEdge,
    MemoryReflectionLink,
)
from app.db.database import SessionLocal, engine
from app.db.user_models import PLATFORM_TENANT_ID
from app.memory.artifacts import (
    count_artifacts_for_memory,
    fetch_artifacts_for_memory_id,
    fetch_artifacts_for_memory_ids,
    insert_artifact_in_session,
)
from app.memory.decay_log import fetch_decay_events_since
from app.memory.lineage import fetch_edges_for_scope, fetch_episodic_for_score_breakdown
from app.memory.models import (
    MemoryAudit,
    MemoryAuthorityDecision,
    MemoryEpisodic,
    MemoryReflection,
)
from app.memory.ownership import (
    MEMORY_PLATFORM_SCOPE_GRANTED,
    AuthorizationSnapshot,
    MemoryOwnershipScope,
    MemoryVisibility,
    OwnershipScopeError,
    UnauthorizedMemoryRead,
    grant_platform_scope,
    visible_memory_id_subquery,
)
from app.memory.recall_filters import (
    fetch_categories_for_memory_ids,
    fetch_memory_ids_for_engineering_kind,
)
from app.memory.reflection_link import fetch_reflections_for_source
from app.memory.types import ArtifactSpec, MemoryKind, MemoryRef

pytestmark = pytest.mark.skipif(
    engine.dialect.name != "postgresql",
    reason="ND-09 ownership proofs require real PostgreSQL; set DATABASE_URL",
)


# ---------------------------------------------------------------------------
# Fixture: one tenant, two users. This is the shape the defect lived in.
# ---------------------------------------------------------------------------

TENANT = "org_nd09_shared"
USER_A = "user_nd09_a"
USER_B = "user_nd09_b"
OUTSIDER_TENANT = "org_nd09_other"


def _now() -> datetime:
    return datetime.now(UTC)


@pytest.fixture
def seeded():
    """Two users in ONE tenant, each with a full memory graph.

    Returns a dict of the seeded ids. Every row is prefixed with a unique
    run id so concurrent suites cannot collide, and the fixture deletes
    exactly what it created.
    """
    # Real UUIDs: production memory ids are UUIDs and ``MemoryBus.recall``
    # parses them, so a readable-but-invalid id would make the RAG test
    # fail for the wrong reason. Cleanup is by exact id, not by prefix.
    run = uuid.uuid4().hex[:12]
    labels = (
        "ep_a",
        "ep_b",
        "ep_outsider",
        "refl_a",
        "refl_b",
        "auth_ep_a",
        "auth_ep_b",
        "auth_ep_outsider",
        "auth_refl_a",
        "auth_refl_b",
        "art_a",
        "art_b",
        "edge_a",
        "edge_b",
        "edge_cross",
        "link_a",
        "link_b",
        "eng_a",
        "eng_b",
        "comp",
    )
    ids: dict[str, str] = {label: str(uuid.uuid4()) for label in labels}
    ids["run"] = run
    seeded_ids = [ids[label] for label in labels]

    with SessionLocal() as db:
        # These direct ORM rows model data that predates persisted authority.
        # Link explicit legacy_unresolved evidence rather than inventing a
        # personal consent grant for an isolation fixture.
        for key, tenant, user, operation in (
            ("ep_a", TENANT, USER_A, "write"),
            ("ep_b", TENANT, USER_B, "write"),
            ("ep_outsider", OUTSIDER_TENANT, USER_A, "write"),
            ("refl_a", TENANT, USER_A, "reflect"),
            ("refl_b", TENANT, USER_B, "reflect"),
        ):
            db.add(
                MemoryAuthorityDecision(
                    id=ids[f"auth_{key}"],
                    tenant_id=tenant,
                    user_id=user,
                    agent_id=None,
                    operation=operation,
                    purpose="legacy_unresolved",
                    consent_basis="legacy_unresolved",
                    retention_class="legacy_unresolved",
                    source_surface="legacy_test_seed",
                    actor_id=user,
                    correlation_id=ids[key],
                    policy_epoch="legacy-unresolved",
                    consent_epoch=0,
                    decision="legacy_unresolved",
                )
            )
        for key, tenant, user in (
            ("ep_a", TENANT, USER_A),
            ("ep_b", TENANT, USER_B),
            ("ep_outsider", OUTSIDER_TENANT, USER_A),
        ):
            db.add(
                MemoryEpisodic(
                    id=ids[key],
                    tenant_id=tenant,
                    user_id=user,
                    authority_decision_id=ids[f"auth_{key}"],
                    source="observation",
                    content=f"content of {key}",
                    occurred_at=_now(),
                    importance=0.6,
                    confidence=1.0,
                    tags=[],
                    entities=[],
                    pii_flags=[],
                    provenance={},
                    reflected_into=[],
                    cognitive_category="episodic",
                    access_count=3,
                    created_at=_now() - timedelta(days=1),
                )
            )
        for key, user in (("refl_a", USER_A), ("refl_b", USER_B)):
            db.add(
                MemoryReflection(
                    id=ids[key],
                    tenant_id=TENANT,
                    user_id=user,
                    authority_decision_id=ids[f"auth_{key}"],
                    insight=f"insight of {key}",
                    source_ids=[],
                    cognitive_category="semantic",
                )
            )
        for key, parent in (("art_a", "ep_a"), ("art_b", "ep_b")):
            db.add(
                MemoryArtifact(
                    id=ids[key],
                    memory_id=ids[parent],
                    tenant_id=TENANT,
                    artifact_kind="text",
                    storage_ref=f"minio://nd09/{key}",
                    mime_type="text/plain",
                    size_bytes=10,
                    artifact_metadata={},
                    created_at=_now(),
                )
            )
        # edge_a: both endpoints owned by A. edge_b: both by B.
        # edge_cross: consumer A, source B — the case that proves BOTH
        # endpoints must be visible, not either.
        for key, consumer, source in (
            ("edge_a", "ep_a", "ep_a"),
            ("edge_b", "ep_b", "ep_b"),
            ("edge_cross", "ep_a", "ep_b"),
        ):
            db.add(
                MemoryLineageEdge(
                    id=ids[key],
                    consumer_id=ids[consumer],
                    source_id=ids[source],
                    tenant_id=TENANT,
                    consumption_kind="recalled",
                    recorded_at=_now(),
                )
            )
        for key, source, reflection in (
            ("link_a", "ep_a", "refl_a"),
            ("link_b", "ep_b", "refl_b"),
        ):
            db.add(
                MemoryReflectionLink(
                    id=ids[key],
                    source_memory_id=ids[source],
                    reflection_id=ids[reflection],
                    tenant_id=TENANT,
                    created_at=_now(),
                )
            )
        for key, parent in (("eng_a", "ep_a"), ("eng_b", "ep_b")):
            db.add(
                MemoryEngineering(
                    id=ids[key],
                    memory_id=ids[parent],
                    tenant_id=TENANT,
                    engineering_kind="architectural_decision",
                    cognitive_category="episodic",
                    payload={"note": key},
                    force_persist=True,
                    created_at=_now(),
                )
            )
        db.add(
            MemoryCompactionAudit(
                id=ids["comp"],
                tenant_id=TENANT,
                job_run_id=ids["comp"],
                started_at=_now(),
                rows_examined=10,
                rows_compacted=2,
                rows_forgotten=1,
                high_signal_preserved=3,
                summary={},
            )
        )
        # One forget audit row per user, so the decay log has something
        # to separate by actor.
        #
        # ``forget_actor`` is carried in ``details`` because that is the only
        # field of the row that survives into ``DecayEvent`` — the projection
        # drops ``actor``. Without it, "user A's decay log has exactly one
        # manual_forget" is true whichever user's row came back, and a read
        # scoped to the WRONG co-tenant is indistinguishable from a correct one.
        for actor in (USER_A, USER_B):
            db.add(
                MemoryAudit(
                    tenant_id=TENANT,
                    actor=actor,
                    action="forget",
                    target_kind="episodic",
                    target_id=f"{run}_{actor}",
                    details={"reason": "nd09 seed", "forget_actor": actor},
                    occurred_at=_now(),
                )
            )
        db.commit()

    yield ids

    with SessionLocal() as db:
        for model, column in (
            (MemoryArtifact, MemoryArtifact.id),
            (MemoryLineageEdge, MemoryLineageEdge.id),
            (MemoryReflectionLink, MemoryReflectionLink.id),
            (MemoryEngineering, MemoryEngineering.id),
            (MemoryCompactionAudit, MemoryCompactionAudit.id),
            (MemoryReflection, MemoryReflection.id),
            (MemoryEpisodic, MemoryEpisodic.id),
        ):
            db.execute(sa.delete(model).where(column.in_(seeded_ids)))
        db.execute(sa.delete(MemoryAudit).where(MemoryAudit.target_id.like(f"{run}_%")))
        db.execute(
            sa.delete(MemoryAudit).where(MemoryAudit.action == MEMORY_PLATFORM_SCOPE_GRANTED)
        )
        db.commit()


def _scope_a() -> MemoryOwnershipScope:
    return MemoryOwnershipScope.private(tenant_id=TENANT, principal_user_id=USER_A)


def _scope_b() -> MemoryOwnershipScope:
    return MemoryOwnershipScope.private(tenant_id=TENANT, principal_user_id=USER_B)


# ---------------------------------------------------------------------------
# Positive controls. These fail if the fixture stops seeding, which is what
# stops the isolation assertions below from passing vacuously.
# ---------------------------------------------------------------------------


def test_positive_control_both_users_rows_exist_in_one_tenant(seeded) -> None:
    """The premise: two users, one tenant, rows for each.

    If this fails, every isolation assertion in this file is vacuous.
    """
    with SessionLocal() as db:
        owners = set(
            db.execute(
                sa.select(MemoryEpisodic.user_id)
                .where(MemoryEpisodic.tenant_id == TENANT)
                .where(MemoryEpisodic.id.in_([seeded["ep_a"], seeded["ep_b"]]))
            )
            .scalars()
            .all()
        )
    assert owners == {USER_A, USER_B}


def test_positive_control_tenant_only_filter_would_see_both(seeded) -> None:
    """The defect, reproduced exactly.

    A tenant-only ``WHERE`` — the shape all sixteen reads used — returns
    both users' artifacts. This is the query the repair replaced; keeping
    it here as a control means the isolation tests below cannot pass just
    because the seed vanished.
    """
    with SessionLocal() as db:
        rows = (
            db.execute(
                sa.select(MemoryArtifact.id)
                .where(MemoryArtifact.tenant_id == TENANT)
                .where(MemoryArtifact.id.in_([seeded["art_a"], seeded["art_b"]]))
            )
            .scalars()
            .all()
        )
    assert set(rows) == {seeded["art_a"], seeded["art_b"]}, (
        "tenant-only filtering must still see both rows — otherwise the "
        "isolation assertions below prove nothing"
    )


def test_positive_control_owner_can_read_own_artifact(seeded) -> None:
    """The repair must not hide memory from its owner."""
    with SessionLocal() as db:
        rows = fetch_artifacts_for_memory_id(db, scope=_scope_a(), memory_id=seeded["ep_a"])
    assert [r.id for r in rows] == [seeded["art_a"]]


# ---------------------------------------------------------------------------
# Required property 1 — two users in the same tenant cannot read each
# other's private memory.
# ---------------------------------------------------------------------------


def test_artifact_read_by_id_excludes_co_tenant_private_memory(seeded) -> None:
    with SessionLocal() as db:
        assert fetch_artifacts_for_memory_id(db, scope=_scope_a(), memory_id=seeded["ep_b"]) == []
        assert fetch_artifacts_for_memory_id(db, scope=_scope_b(), memory_id=seeded["ep_a"]) == []


def test_artifact_batch_read_excludes_co_tenant_private_memory(seeded) -> None:
    with SessionLocal() as db:
        by_memory = fetch_artifacts_for_memory_ids(
            db, scope=_scope_a(), memory_ids=[seeded["ep_a"], seeded["ep_b"]]
        )
    assert [a.id for a in by_memory[seeded["ep_a"]]] == [seeded["art_a"]]
    assert by_memory[seeded["ep_b"]] == [], "user B's artifact leaked into user A's batch"


def test_artifact_count_excludes_co_tenant_private_memory(seeded) -> None:
    with SessionLocal() as db:
        assert count_artifacts_for_memory(db, scope=_scope_a(), memory_id=seeded["ep_a"]) == 1
        assert count_artifacts_for_memory(db, scope=_scope_a(), memory_id=seeded["ep_b"]) == 0


def test_score_breakdown_excludes_co_tenant_private_memory(seeded) -> None:
    with SessionLocal() as db:
        assert (
            fetch_episodic_for_score_breakdown(db, scope=_scope_a(), memory_id=seeded["ep_a"])
            is not None
        )
        assert (
            fetch_episodic_for_score_breakdown(db, scope=_scope_a(), memory_id=seeded["ep_b"])
            is None
        )


def test_reflection_link_read_excludes_co_tenant_private_memory(seeded) -> None:
    with SessionLocal() as db:
        assert fetch_reflections_for_source(
            db, scope=_scope_a(), source_memory_id=seeded["ep_a"]
        ) == [seeded["refl_a"]]
        assert (
            fetch_reflections_for_source(db, scope=_scope_a(), source_memory_id=seeded["ep_b"])
            == []
        )


def test_engineering_kind_prefetch_excludes_co_tenant_private_memory(seeded) -> None:
    with SessionLocal() as db:
        candidates = fetch_memory_ids_for_engineering_kind(
            db, scope=_scope_a(), engineering_kind="architectural_decision"
        )
    assert seeded["ep_a"] in candidates
    assert seeded["ep_b"] not in candidates, "the candidate set enumerated user B's memory ids"


def test_category_lookup_excludes_co_tenant_private_memory(seeded) -> None:
    with SessionLocal() as db:
        categories = fetch_categories_for_memory_ids(
            db, scope=_scope_a(), memory_ids=[seeded["ep_a"], seeded["ep_b"], seeded["refl_b"]]
        )
    assert categories.get(seeded["ep_a"]) == "episodic"
    assert seeded["ep_b"] not in categories
    assert seeded["refl_b"] not in categories


def test_lineage_walk_excludes_co_tenant_edges(seeded) -> None:
    """Both endpoints must be visible, so the cross edge is excluded."""
    with SessionLocal() as db:
        edge_ids = {e.id for e in fetch_edges_for_scope(db, scope=_scope_a())}
    assert seeded["edge_a"] in edge_ids
    assert seeded["edge_b"] not in edge_ids
    assert seeded["edge_cross"] not in edge_ids, (
        "an edge whose source belongs to user B was returned to user A because "
        "only one endpoint was checked"
    )


def test_attach_artifact_refuses_co_tenant_parent_memory(seeded) -> None:
    """Holding a MemoryRef is not ownership of the memory it names.

    Before ND-09 the attach path counted artifacts with a tenant-only
    filter and inserted without ever asking whose memory it was, so any
    co-tenant ref was enough to write into another user's memory graph.
    """
    ref = MemoryRef(id=uuid.UUID(seeded["ep_b"]), kind=MemoryKind.EPISODIC, tenant_id=TENANT)
    with SessionLocal() as db:
        with pytest.raises(UnauthorizedMemoryRead, match="not visible to principal"):
            insert_artifact_in_session(
                db,
                scope=_scope_a(),
                memory_ref=ref,
                spec=ArtifactSpec(artifact_kind="text", storage_ref="minio://nd09/attack"),
            )
        db.rollback()


def test_attach_artifact_allows_the_owner(seeded) -> None:
    """Positive control for the attach guard: the owner still can."""
    ref = MemoryRef(id=uuid.UUID(seeded["ep_a"]), kind=MemoryKind.EPISODIC, tenant_id=TENANT)
    with SessionLocal() as db:
        created = insert_artifact_in_session(
            db,
            scope=_scope_a(),
            memory_ref=ref,
            spec=ArtifactSpec(artifact_kind="text", storage_ref="minio://nd09/owned"),
        )
        assert created.memory_id == seeded["ep_a"]
        db.rollback()


# ---------------------------------------------------------------------------
# Required property 2 + 3 — a valid workspace member CAN read explicitly
# workspace-shared memory; non-members cannot.
# ---------------------------------------------------------------------------


def _workspace_scope(
    principal: str,
    *,
    shared_memory_ids: frozenset[str],
    member_user_ids: frozenset[str],
    workspace_id: str = "ws_nd09",
) -> MemoryOwnershipScope:
    return MemoryOwnershipScope(
        tenant_id=TENANT,
        organization_id=TENANT,
        principal_user_id=principal,
        visibilities=frozenset({MemoryVisibility.PRIVATE, MemoryVisibility.WORKSPACE_SHARED}),
        workspace_id=workspace_id,
        workspace_member_user_ids=member_user_ids,
        workspace_shared_memory_ids=shared_memory_ids,
        authorization_snapshot=AuthorizationSnapshot(
            membership_generation=1, authorization_version=1, workspace_epoch=1
        ),
    )


def test_workspace_member_can_read_explicitly_shared_memory(seeded) -> None:
    """The collaborator case. This is what must NOT be broken."""
    scope = _workspace_scope(
        USER_A,
        shared_memory_ids=frozenset({seeded["ep_b"]}),
        member_user_ids=frozenset({USER_A, USER_B}),
    )
    with SessionLocal() as db:
        rows = fetch_artifacts_for_memory_id(db, scope=scope, memory_id=seeded["ep_b"])
        breakdown = fetch_episodic_for_score_breakdown(db, scope=scope, memory_id=seeded["ep_b"])
    assert [r.id for r in rows] == [seeded["art_b"]], (
        "a valid workspace member could not read explicitly shared memory — "
        "the fix would be hiding memory from collaborators"
    )
    assert breakdown is not None


def test_workspace_non_member_cannot_read_workspace_memory(seeded) -> None:
    """Same explicit share, but the principal is not a co-member."""
    scope = _workspace_scope(
        USER_A,
        shared_memory_ids=frozenset({seeded["ep_b"]}),
        member_user_ids=frozenset({USER_A}),  # B is not a member
    )
    with SessionLocal() as db:
        assert fetch_artifacts_for_memory_id(db, scope=scope, memory_id=seeded["ep_b"]) == []


def test_membership_without_an_explicit_share_grants_nothing(seeded) -> None:
    """Co-membership is not a share. Both halves are required."""
    scope = _workspace_scope(
        USER_A,
        shared_memory_ids=frozenset(),  # nothing shared
        member_user_ids=frozenset({USER_A, USER_B}),
    )
    with SessionLocal() as db:
        assert fetch_artifacts_for_memory_id(db, scope=scope, memory_id=seeded["ep_b"]) == []


# ---------------------------------------------------------------------------
# Required property 4 — tenant equality alone grants nothing.
# ---------------------------------------------------------------------------


def test_tenant_equality_alone_grants_nothing(seeded) -> None:
    """Every repaired read, given a same-tenant scope and a co-tenant
    row, returns empty. One assertion per read so a regression names the
    read that broke.
    """
    scope = _scope_a()
    with SessionLocal() as db:
        assert fetch_artifacts_for_memory_id(db, scope=scope, memory_id=seeded["ep_b"]) == []
        assert count_artifacts_for_memory(db, scope=scope, memory_id=seeded["ep_b"]) == 0
        assert (
            fetch_artifacts_for_memory_ids(db, scope=scope, memory_ids=[seeded["ep_b"]])[
                seeded["ep_b"]
            ]
            == []
        )
        assert fetch_episodic_for_score_breakdown(db, scope=scope, memory_id=seeded["ep_b"]) is None
        assert fetch_reflections_for_source(db, scope=scope, source_memory_id=seeded["ep_b"]) == []
        assert seeded["ep_b"] not in fetch_categories_for_memory_ids(
            db, scope=scope, memory_ids=[seeded["ep_b"]]
        )
        assert seeded["ep_b"] not in fetch_memory_ids_for_engineering_kind(
            db, scope=scope, engineering_kind="architectural_decision"
        )
        edge_ids = {e.id for e in fetch_edges_for_scope(db, scope=scope)}
        assert seeded["edge_b"] not in edge_ids


def test_visible_id_subquery_returns_only_the_principals_rows(seeded) -> None:
    """The derivation every secondary read hangs off."""
    with SessionLocal() as db:
        visible = set(db.execute(visible_memory_id_subquery(_scope_a())).scalars().all())
    assert seeded["ep_a"] in visible
    assert seeded["refl_a"] in visible
    assert seeded["ep_b"] not in visible
    assert seeded["refl_b"] not in visible
    assert seeded["ep_outsider"] not in visible, "cross-tenant row entered the visible set"


# ---------------------------------------------------------------------------
# Required property 5 — superadmin access remains explicit and audited.
# ---------------------------------------------------------------------------


def test_platform_scope_requires_an_explicit_grant() -> None:
    with pytest.raises(OwnershipScopeError, match="explicit, audited SuperadminGrant"):
        MemoryOwnershipScope(
            tenant_id=PLATFORM_TENANT_ID,
            organization_id=PLATFORM_TENANT_ID,
            principal_user_id="owner",
            visibilities=frozenset({MemoryVisibility.PRIVATE, MemoryVisibility.PLATFORM_OWNED}),
        )


def test_platform_grant_writes_an_audit_row_before_the_grant_exists() -> None:
    with SessionLocal() as db:
        grant = grant_platform_scope(
            db,
            granted_to_user_id="owner_nd09",
            reason="ND-09 ownership proof: inspect platform decay log",
            authorized_reads=["memory.decay_log"],
        )
    with SessionLocal() as db:
        row = db.execute(
            sa.select(MemoryAudit)
            .where(MemoryAudit.action == MEMORY_PLATFORM_SCOPE_GRANTED)
            .where(MemoryAudit.target_id == grant.audit_id)
        ).scalar_one()
    assert row.actor == "owner_nd09"
    assert row.tenant_id == PLATFORM_TENANT_ID
    assert row.details["reason"].startswith("ND-09 ownership proof")
    assert row.details["authorized_reads"] == ["memory.decay_log"]
    with SessionLocal() as db:
        db.execute(
            sa.delete(MemoryAudit).where(MemoryAudit.action == MEMORY_PLATFORM_SCOPE_GRANTED)
        )
        db.commit()


def test_platform_grant_does_not_authorize_an_unnamed_read() -> None:
    with SessionLocal() as db:
        grant = grant_platform_scope(
            db,
            granted_to_user_id="owner_nd09",
            reason="ND-09 ownership proof: decay log only",
            authorized_reads=["memory.decay_log"],
        )
        scope = MemoryOwnershipScope(
            tenant_id=PLATFORM_TENANT_ID,
            organization_id=PLATFORM_TENANT_ID,
            principal_user_id="owner_nd09",
            visibilities=frozenset({MemoryVisibility.PRIVATE, MemoryVisibility.PLATFORM_OWNED}),
            superadmin_grant=grant,
        )
        scope.require_read_authorization("memory.decay_log")  # named — allowed
        with pytest.raises(UnauthorizedMemoryRead, match="memory.recall_by_category"):
            scope.require_read_authorization("memory.recall_by_category")
        db.execute(
            sa.delete(MemoryAudit).where(MemoryAudit.action == MEMORY_PLATFORM_SCOPE_GRANTED)
        )
        db.commit()


def test_platform_grant_requires_a_stated_reason() -> None:
    with SessionLocal() as db:
        with pytest.raises(OwnershipScopeError, match="stated reason"):
            grant_platform_scope(
                db,
                granted_to_user_id="owner_nd09",
                reason="why",
                authorized_reads=["memory.decay_log"],
            )


# ---------------------------------------------------------------------------
# Required property 6 — engine switching does not affect ownership.
# ---------------------------------------------------------------------------


def test_engine_switching_does_not_affect_ownership(seeded, monkeypatch) -> None:
    """Ownership is a property of the row and the principal, not of which
    inference engine or embedding provider is active.

    Swapping the embedding provider (the runtime knob the engine registry
    turns) between reads must not change a single visibility answer.
    """
    from app.memory import config, embeddings

    def _read() -> tuple[list[str], int]:
        with SessionLocal() as db:
            rows = fetch_artifacts_for_memory_ids(
                db, scope=_scope_a(), memory_ids=[seeded["ep_a"], seeded["ep_b"]]
            )
            edges = fetch_edges_for_scope(db, scope=_scope_a())
        return sorted(a.id for group in rows.values() for a in group), len(edges)

    before = _read()
    for provider, dim in (("hash", 64), ("hash", 128)):
        monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", provider)
        monkeypatch.setenv("MEMORY_EMBEDDING_DIM", str(dim))
        config.reset_memory_config()
        embeddings.reset_embedding_provider()
        assert _read() == before
    config.reset_memory_config()
    embeddings.reset_embedding_provider()
    assert before[0] == [seeded["art_a"]]


# ---------------------------------------------------------------------------
# Required property 7 — RAG retrieval respects the same ownership scope.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rag_retrieval_respects_ownership_scope(seeded) -> None:
    """``recall_with_artifacts`` is the RAG enrichment path.

    Its hits come from the primary user-scoped recall, but the artifact
    enrichment was the tenant-only read. Prove the composed path returns
    only user A's artifacts even though user B's sit in the same tenant.
    """
    from app.memory.bus import MemoryBus, reset_memory_bus
    from app.memory.types import MemoryScope, RecallQuery

    reset_memory_bus()
    bus = MemoryBus()
    query = RecallQuery(
        scope=MemoryScope(tenant_id=TENANT, user_id=USER_A),
        query_text="content",
        kinds=[MemoryKind.EPISODIC],
        limit=8,
    )
    enriched = await bus.recall_with_artifacts(query)
    returned_artifacts = sorted(a.id for e in enriched for a in e.artifacts)
    assert seeded["art_b"] not in returned_artifacts
    hit_ids = {str(e.hit.id) for e in enriched}
    assert seeded["ep_b"] not in hit_ids
    # The file's stated policy — "the suite refuses to pass by accident" — was
    # not honoured here: with only the two negative assertions above, a read
    # that returned NOTHING satisfied this test completely, and so did one
    # scoped to the wrong co-tenant. The positive half is asserted in full by
    # test_positive_control_rag_retrieval_returns_the_owner_their_own_rows; this
    # line is the minimum that stops THIS test from passing vacuously.
    assert seeded["art_a"] in returned_artifacts, (
        "the owner's own artifact did not survive the enrichment read, so the "
        "two isolation assertions above prove nothing"
    )
    reset_memory_bus()


# ---------------------------------------------------------------------------
# Required property 7b — ``MemoryBus._ownership`` is the seam every secondary
# read now passes through, and a scope that is WRONG there must be detectable,
# not merely one that is narrower.
#
# The test above is negative-only, and its path cannot be otherwise:
# ``recall_with_artifacts`` runs the user-scoped primary ``recall()`` first and
# hands only those hit ids to the enrichment read, so whatever
# ``_ownership()`` produces can only narrow the answer further. Substituting a
# different user in the SAME tenant left the whole file green (measured: 36
# passed, and 1281 passed across tests/memory + tests/cognitive). Two things
# were missing and are added here:
#
#   1. a positive control — the owner must still RECEIVE their rows, so a
#      change that returned nothing at all stops passing;
#   2. reads that reach ``_ownership()`` with NO user-scoped primary in front
#      of them, where the ownership scope is the only thing narrowing the
#      query and a wrong principal therefore changes the answer.
#
# ``reflections_for``, ``lineage_walk`` and ``decay_log`` are those reads. Each
# takes a ``MemoryScope`` straight from the caller and goes to SQL, so the
# principal the caller supplied is the whole predicate.
#
# The 36 tests above call the read helpers DIRECTLY with hand-built
# ``MemoryOwnershipScope`` objects — ``fetch_edges_for_scope(db,
# scope=_scope_a())``. That proves the helpers' SQL. What it cannot prove is
# that ``bus.py`` carries the *caller's* principal into them, which is the only
# thing #347 added to this module.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_positive_control_rag_retrieval_returns_the_owner_their_own_rows(
    seeded,
) -> None:
    """The missing half of the test above: A must actually GET A's rows.

    Every assertion in ``test_rag_retrieval_respects_ownership_scope`` is
    ``not in``, so a repair that hid memory from its owner — or a scope built
    for the wrong co-tenant, which returns nothing on this path — satisfied it
    completely. Asserted as equality, not membership: an extra hit is as much a
    defect as a missing one.
    """
    from app.memory.bus import MemoryBus, reset_memory_bus
    from app.memory.types import MemoryScope, RecallQuery

    reset_memory_bus()
    bus = MemoryBus()
    query = RecallQuery(
        scope=MemoryScope(tenant_id=TENANT, user_id=USER_A),
        query_text="content",
        kinds=[MemoryKind.EPISODIC],
        limit=8,
    )
    enriched = await bus.recall_with_artifacts(query)
    reset_memory_bus()

    hit_ids = {str(e.hit.id) for e in enriched}
    assert hit_ids == {seeded["ep_a"]}, (
        "the owner did not get their own episodic memory back; every isolation "
        f"assertion on this path is vacuous. got {sorted(hit_ids)}"
    )
    assert sorted(a.id for e in enriched for a in e.artifacts) == [seeded["art_a"]], (
        "the artifact enrichment returned nothing for the row's own owner — "
        "the read is narrower than ownership, not equal to it"
    )


@pytest.mark.asyncio
async def test_reflections_for_is_scoped_to_the_caller_not_to_the_memory_id(
    seeded,
) -> None:
    """The same memory id, two callers, two different answers.

    ``reflections_for`` has no primary ``recall()`` in front of it: the caller
    hands in a ``MemoryRef`` and ``_ownership(scope)`` is the only narrowing.
    That makes it the path where a wrong scope is visible.

    Holding ``ref`` fixed at user A's episodic memory and varying only the
    scope isolates the variable exactly. A must see the reflection that cites
    it; B must see nothing, even though B holds a valid id in its own tenant —
    possessing an id is not authority to learn what was concluded from it.
    """
    from app.memory.bus import MemoryBus, reset_memory_bus
    from app.memory.types import MemoryScope

    reset_memory_bus()
    bus = MemoryBus()
    ref_a = MemoryRef(
        id=uuid.UUID(seeded["ep_a"]),
        kind=MemoryKind.EPISODIC,
        tenant_id=TENANT,
    )
    as_owner = await bus.reflections_for(ref_a, scope=MemoryScope(tenant_id=TENANT, user_id=USER_A))
    as_co_tenant = await bus.reflections_for(
        ref_a, scope=MemoryScope(tenant_id=TENANT, user_id=USER_B)
    )
    reset_memory_bus()

    assert [str(r.id) for r in as_owner] == [
        seeded["refl_a"]
    ], "user A cannot reach the reflection derived from A's own memory"
    assert as_co_tenant == [], (
        "user B learned which reflections cite user A's memory by holding A's "
        "memory id — the read was scoped to the tenant, or to the wrong principal"
    )


@pytest.mark.asyncio
async def test_lineage_walk_scopes_the_edge_set_to_the_calling_principal(
    seeded,
) -> None:
    """``lineage_walk`` fetches the WHOLE visible edge set, then walks it.

    ``fetch_edges_for_scope(db, scope=_ownership(scope))`` takes no id list —
    the ownership scope is the entire ``WHERE`` clause, and the seed id is
    applied afterwards in pure Python by ``walk_edges``. So this is the call
    site where a wrong scope does not merely fail to narrow, it substitutes a
    different graph.

    ``edge_cross`` earns its own assertion: user A is its *consumer*, so a read
    that admitted an edge on either endpoint would return it. It must be absent,
    because its source is user B's memory — visibility of a lineage edge
    requires both endpoints, not one.
    """
    from app.memory.bus import MemoryBus, reset_memory_bus
    from app.memory.types import MemoryScope

    reset_memory_bus()
    bus = MemoryBus()
    ref_a = MemoryRef(
        id=uuid.UUID(seeded["ep_a"]),
        kind=MemoryKind.EPISODIC,
        tenant_id=TENANT,
    )
    as_owner = await bus.lineage_walk(
        ref_a,
        scope=MemoryScope(tenant_id=TENANT, user_id=USER_A),
        direction="backward",
    )
    as_co_tenant = await bus.lineage_walk(
        ref_a,
        scope=MemoryScope(tenant_id=TENANT, user_id=USER_B),
        direction="backward",
    )
    reset_memory_bus()

    owner_edges = [str(e.id) for e in as_owner]
    assert owner_edges == [seeded["edge_a"]], (
        "user A cannot walk the lineage of A's own memory; got "
        f"{owner_edges}, expected [{seeded['edge_a']!r}]"
    )
    assert seeded["edge_cross"] not in owner_edges, (
        "an edge whose source belongs to a co-tenant was returned because its "
        "consumer belongs to the caller — visibility needs BOTH endpoints"
    )
    assert as_co_tenant == [], "user B walked the lineage of user A's memory by holding A's id"


@pytest.mark.asyncio
async def test_decay_log_through_the_bus_is_scoped_to_the_calling_principal(
    seeded,
) -> None:
    """``MemoryBus.decay_log`` reads the audit trail with no primary in front.

    ``test_decay_log_separates_owned_forgets_from_tenant_wide_jobs`` calls
    ``fetch_decay_events_since`` directly with a hand-built scope, so it never
    exercises ``_ownership``. This goes through the bus, and asserts WHOSE
    forget came back rather than only how many: "exactly one manual_forget" is
    true for a read scoped to either user, and so cannot detect a wrong one.
    """
    from app.memory.bus import MemoryBus, reset_memory_bus
    from app.memory.types import MemoryScope

    reset_memory_bus()
    bus = MemoryBus()
    seen: dict[str, list[str]] = {}
    kinds: dict[str, list[str]] = {}
    for who in (USER_A, USER_B):
        events = await bus.decay_log(
            MemoryScope(tenant_id=TENANT, user_id=who),
            since=_now() - timedelta(hours=1),
        )
        kinds[who] = [e.event_kind for e in events]
        seen[who] = [
            e.details.get("forget_actor") for e in events if e.event_kind == "manual_forget"
        ]
    reset_memory_bus()

    assert seen[USER_A] == [
        USER_A
    ], f"user A's decay log carries the wrong principal's forgets: {seen[USER_A]}"
    assert seen[USER_B] == [
        USER_B
    ], f"user B's decay log carries the wrong principal's forgets: {seen[USER_B]}"
    for who in (USER_A, USER_B):
        assert "compaction_completed" not in kinds[who], (
            "a tenant-wide compaction job reached a plain principal's timeline "
            "through the bus, so _ownership widened to organization authority"
        )


@pytest.mark.asyncio
async def test_a_bus_read_with_no_principal_refuses_rather_than_widening(
    seeded,
) -> None:
    """``_ownership``'s own contract, asserted where production reaches it.

    ``MemoryScope.user_id`` and ``agent_id`` are both optional, and a scope
    carrying neither is the tenant-only read ND-09 forbids.
    ``test_scope_cannot_be_built_without_a_principal`` proves
    ``MemoryOwnershipScope.for_principal`` refuses it; this proves the bus
    actually routes through that refusal instead of building a scope some other
    way. Those are different claims, and only the second one is about ``bus.py``.

    An agent-only scope is the deliberate accepted case — an agent acting alone
    is still a principal — and it must not widen either.
    """
    from app.memory.bus import MemoryBus, reset_memory_bus
    from app.memory.types import MemoryScope

    reset_memory_bus()
    bus = MemoryBus()
    ref_a = MemoryRef(
        id=uuid.UUID(seeded["ep_a"]),
        kind=MemoryKind.EPISODIC,
        tenant_id=TENANT,
    )
    principal_less = MemoryScope(tenant_id=TENANT)

    with pytest.raises(OwnershipScopeError, match="no user_id and no agent_id"):
        await bus.decay_log(principal_less)
    with pytest.raises(OwnershipScopeError, match="no user_id and no agent_id"):
        await bus.reflections_for(ref_a, scope=principal_less)

    # Control: the identical calls WITH a principal succeed, so the refusals
    # above are attributable to the missing principal and not to a broken
    # fixture. Inline rather than a separate test — on its own it would pass
    # against every mutation of _ownership, and a test that cannot fail is not
    # evidence.
    assert await bus.reflections_for(
        ref_a, scope=MemoryScope(tenant_id=TENANT, user_id=USER_A)
    ), "control: the same read with a principal returned nothing"

    # An agent principal is accepted, and sees neither user's forgets.
    as_agent = await bus.decay_log(
        MemoryScope(tenant_id=TENANT, agent_id="agent_nd09_lone"),
        since=_now() - timedelta(hours=1),
    )
    reset_memory_bus()
    assert [
        e.details.get("forget_actor") for e in as_agent
    ] == [], "an agent-only scope widened to its co-tenants' forgets"


# ---------------------------------------------------------------------------
# Required property 8 — secondary reads cannot bypass canonical filtering.
# ---------------------------------------------------------------------------


def test_secondary_read_cannot_outlive_its_canonical_parent(seeded) -> None:
    """Delete the parent memory; the secondary rows stop resolving.

    This is the structural proof that the secondary reads derive
    ownership rather than asserting it: with no visible parent, the
    artifact / edge / link / overlay rows are unreachable even though
    they still physically exist with a matching tenant_id.
    """
    with SessionLocal() as db:
        db.execute(sa.delete(MemoryEpisodic).where(MemoryEpisodic.id == seeded["ep_a"]))
        db.commit()
    with SessionLocal() as db:
        still_present = db.execute(
            sa.select(sa.func.count(MemoryArtifact.id)).where(MemoryArtifact.id == seeded["art_a"])
        ).scalar_one()
        assert still_present == 1, "control: the artifact row must still exist"

        assert fetch_artifacts_for_memory_id(db, scope=_scope_a(), memory_id=seeded["ep_a"]) == []
        assert {e.id for e in fetch_edges_for_scope(db, scope=_scope_a())} == set()
        assert (
            fetch_reflections_for_source(db, scope=_scope_a(), source_memory_id=seeded["ep_a"])
            == []
        )
        assert seeded["ep_a"] not in fetch_memory_ids_for_engineering_kind(
            db, scope=_scope_a(), engineering_kind="architectural_decision"
        )


def test_explicitly_shared_artifact_survives_an_invisible_parent(seeded) -> None:
    """The EXPLICITLY_SHARED case, which is the deliberate exception.

    An artifact handed over by id is readable even though its parent
    memory belongs to another principal — and only that artifact is.
    """
    scope = MemoryOwnershipScope(
        tenant_id=TENANT,
        organization_id=TENANT,
        principal_user_id=USER_A,
        visibilities=frozenset({MemoryVisibility.PRIVATE, MemoryVisibility.EXPLICITLY_SHARED}),
        explicitly_shared_artifact_ids=frozenset({seeded["art_b"]}),
    )
    with SessionLocal() as db:
        rows = fetch_artifacts_for_memory_id(db, scope=scope, memory_id=seeded["ep_b"])
        assert [r.id for r in rows] == [seeded["art_b"]]
        # The parent memory itself stays invisible.
        assert fetch_episodic_for_score_breakdown(db, scope=scope, memory_id=seeded["ep_b"]) is None


# ---------------------------------------------------------------------------
# Required property 9 — no query path falls back to tenant-only filtering
# for private memory.
# ---------------------------------------------------------------------------


def test_decay_log_separates_owned_forgets_from_tenant_wide_jobs(seeded) -> None:
    """A principal sees the forgets it caused, not its co-tenants'.

    Compaction-job rows have no owning principal, so they require
    organization authority and are absent from a plain principal's
    timeline.
    """
    with SessionLocal() as db:
        events_a = fetch_decay_events_since(db, scope=_scope_a(), since=_now() - timedelta(hours=1))
    kinds = [e.event_kind for e in events_a]
    assert "manual_forget" in kinds, "user A cannot see its own forget"
    assert (
        "compaction_completed" not in kinds
    ), "a tenant-wide compaction job row reached a plain principal's decay log"
    assert (
        len([k for k in kinds if k == "manual_forget"]) == 1
    ), "user B's forget audit row leaked into user A's decay log"


def test_decay_log_shows_compaction_jobs_to_organization_authority(seeded) -> None:
    """The collaborator/operator half: declared org authority DOES see them."""
    scope = MemoryOwnershipScope.organization_operator(tenant_id=TENANT, principal_user_id=USER_A)
    with SessionLocal() as db:
        events = fetch_decay_events_since(db, scope=scope, since=_now() - timedelta(hours=1))
    assert "compaction_completed" in [e.event_kind for e in events]


def test_scope_cannot_be_built_without_a_principal() -> None:
    """The fallback that produced the defect is now an exception."""
    with pytest.raises(OwnershipScopeError, match="no user_id and no agent_id"):
        MemoryOwnershipScope.for_principal(tenant_id=TENANT, user_id=None)
    with pytest.raises(OwnershipScopeError, match="requires principal_user_id"):
        MemoryOwnershipScope(tenant_id=TENANT, organization_id=TENANT, principal_user_id="  ")


def test_scope_refuses_an_organization_tenant_mismatch() -> None:
    with pytest.raises(OwnershipScopeError, match="organization IS the tenant"):
        MemoryOwnershipScope(
            tenant_id=TENANT,
            organization_id="org_somewhere_else",
            principal_user_id=USER_A,
        )


def test_workspace_visibility_requires_a_snapshot_and_a_workspace() -> None:
    base = dict(
        tenant_id=TENANT,
        organization_id=TENANT,
        principal_user_id=USER_A,
        visibilities=frozenset({MemoryVisibility.PRIVATE, MemoryVisibility.WORKSPACE_SHARED}),
    )
    with pytest.raises(OwnershipScopeError, match="requires workspace_id"):
        MemoryOwnershipScope(**base)
    with pytest.raises(OwnershipScopeError, match="requires an AuthorizationSnapshot"):
        MemoryOwnershipScope(**base, workspace_id="ws_nd09")


def test_authorization_snapshot_refuses_unresolved_authority() -> None:
    with pytest.raises(OwnershipScopeError, match="membership_generation"):
        AuthorizationSnapshot(membership_generation=0, authorization_version=1, workspace_epoch=1)


def test_private_visibility_cannot_be_removed() -> None:
    """Removing PRIVATE would hide memory from its owner, not protect it."""
    with pytest.raises(OwnershipScopeError, match="PRIVATE is unconditional"):
        MemoryOwnershipScope(
            tenant_id=TENANT,
            organization_id=TENANT,
            principal_user_id=USER_A,
            visibilities=frozenset({MemoryVisibility.ORGANIZATION_SHARED}),
        )


def test_empty_grant_set_reads_nothing_rather_than_everything(seeded) -> None:
    """An empty grant renders ``false``, never an absent predicate."""
    scope = _workspace_scope(USER_A, shared_memory_ids=frozenset(), member_user_ids=frozenset())
    with SessionLocal() as db:
        visible = set(db.execute(visible_memory_id_subquery(scope)).scalars().all())
    assert visible == {
        seeded["ep_a"],
        seeded["refl_a"],
    }, "an empty workspace grant must contribute nothing, not widen the read"


def test_cross_tenant_isolation_still_holds(seeded) -> None:
    """The property the old filter did provide must not regress."""
    outsider = MemoryOwnershipScope.private(tenant_id=OUTSIDER_TENANT, principal_user_id=USER_A)
    with SessionLocal() as db:
        assert fetch_artifacts_for_memory_id(db, scope=outsider, memory_id=seeded["ep_a"]) == []
        assert {e.id for e in fetch_edges_for_scope(db, scope=outsider)} == set()
        visible = set(db.execute(visible_memory_id_subquery(outsider)).scalars().all())
    assert seeded["ep_a"] not in visible
    assert seeded["ep_outsider"] in visible


def test_dataclass_replace_keeps_validation(seeded) -> None:
    """``dataclasses.replace`` must re-run ``__post_init__``.

    ``run_scope_clause`` callers build a scope then widen
    ``authorized_run_ids`` with ``replace``; if that bypassed validation
    it would be a hole straight through every check above.
    """
    scope = _scope_a()
    widened = replace(scope, authorized_run_ids=frozenset({"run_1"}))
    assert widened.authorized_run_ids == frozenset({"run_1"})
    with pytest.raises(OwnershipScopeError):
        replace(scope, principal_user_id="")
