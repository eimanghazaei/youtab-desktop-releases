"""Re-indexing is additive, resumable, and non-destructive (ADR-0052).

ND mapping:
* ND-03 — an engine swap leaves the source space's ids and vectors byte-stable;
  only provenance (a new space's rows) is added.
* ND-12 — the operation is additive and resumable: a crash resumes from the
  durable cursor without re-doing finished work or losing progress, and it never
  nulls an existing vector; rollback restores the pre-reindex state.
"""

from __future__ import annotations

import pytest
from app.memory.embedding.engine import DeterministicEngine
from app.memory.embedding.persistence import (
    count_in_space,
    identity_for,
    write_identity_row,
)
from app.memory.embedding.reindex import (
    STATUS_COMPLETED,
    rollback_reindex,
    start_or_resume_reindex,
)
from app.memory.embedding.routing import RouteStatus, route_similarity

from .conftest import POSTGRES_ONLY

pytestmark = POSTGRES_ONLY

ENGINE_A = DeterministicEngine(model="engine-A", dim=4)
ENGINE_B = DeterministicEngine(model="engine-B", dim=4)
SPACE_A = ENGINE_A.descriptor.space_id
SPACE_B = ENGINE_B.descriptor.space_id
N = 6


class CountingEngine:
    """Wraps an engine, counts embeds, and can fire a one-shot crash.

    Reused across a crashed run and its resume so the total embed count proves
    no object was re-embedded.
    """

    def __init__(self, inner, *, fail_after=None):
        self.inner = inner
        self.calls: list[str] = []
        self.fail_after = fail_after
        self._fired = False

    @property
    def descriptor(self):
        return self.inner.descriptor

    def embed(self, texts):
        if self.fail_after is not None and not self._fired and len(self.calls) >= self.fail_after:
            self._fired = True
            raise RuntimeError("simulated crash mid-reindex")
        for t in texts:
            self.calls.append(t)
        return self.inner.embed(texts)


def _seed_space_a(db, tenant) -> dict[str, str]:
    """Seed N objects in space A. Returns {object_id: source_text}."""

    sources: dict[str, str] = {}
    for i in range(N):
        oid = f"obj-{i:03d}"
        text = f"memory number {i} for {tenant}"
        vec = ENGINE_A.embed([text])[0]
        ident = identity_for(ENGINE_A.descriptor, text=text, tenant_id=tenant, user_id="u-1")
        write_identity_row(db, object_kind="episodic", object_id=oid, identity=ident, vector=vec)
        sources[oid] = text
    db.commit()
    return sources


def test_reindex_resumes_after_a_crash_without_redoing_or_losing_work(db, sessions, tenant):
    sources = _seed_space_a(db, tenant)
    source_text_for = lambda kind, oid: sources.get(oid)  # noqa: E731

    # Capture the space-A vectors up front (fresh session) to prove
    # byte-stability against the database later, not an identity-map cache.
    with sessions() as s:
        before = {r.object_id: list(r.vector) for r in _space_a_rows(s, tenant)}

    job = f"job-{tenant}"
    engine = CountingEngine(ENGINE_B, fail_after=3)

    # 1) Crash after 3 objects.
    with pytest.raises(RuntimeError, match="simulated crash"):
        start_or_resume_reindex(
            sessions,
            job_id=job,
            object_kind="episodic",
            from_space_id=SPACE_A,
            to_engine=engine,
            source_text_for=source_text_for,
            tenant_id=tenant,
        )

    # Committed progress: exactly 3 in space B, source space untouched.
    with sessions() as s:
        assert count_in_space(s, embedding_space_id=SPACE_B, tenant_id=tenant) == 3
        assert count_in_space(s, embedding_space_id=SPACE_A, tenant_id=tenant) == N
    assert len(engine.calls) == 3

    # Both spaces are separately queryable during the partial migration.
    with sessions() as s:
        a_mid = route_similarity(
            s, active_space_id=SPACE_A, query_vector=[1, 0, 0, 0], tenant_id=tenant, limit=50
        )
        b_mid = route_similarity(
            s, active_space_id=SPACE_B, query_vector=[1, 0, 0, 0], tenant_id=tenant, limit=50
        )
    assert len(a_mid.hits) == N
    assert len(b_mid.hits) == 3

    # 2) Resume to completion with the SAME engine instance.
    outcome = start_or_resume_reindex(
        sessions,
        job_id=job,
        object_kind="episodic",
        from_space_id=SPACE_A,
        to_engine=engine,
        source_text_for=source_text_for,
        tenant_id=tenant,
    )
    assert outcome.status == STATUS_COMPLETED

    # No progress lost: all N present in space B.
    with sessions() as s:
        assert count_in_space(s, embedding_space_id=SPACE_B, tenant_id=tenant) == N
    # No work redone: each object embedded exactly once across both runs.
    assert len(engine.calls) == N
    assert sorted(engine.calls) == sorted(sources.values())
    assert len(set(engine.calls)) == N

    # ND-03: the source space is byte-stable — never nulled, never rewritten.
    with sessions() as s:
        after = {
            r.object_id: (list(r.vector) if r.vector is not None else None)
            for r in _space_a_rows(s, tenant)
        }
    assert after == before

    # Prior memory stays recallable in its own space after the swap.
    with sessions() as s:
        a_after = route_similarity(
            s, active_space_id=SPACE_A, query_vector=[1, 0, 0, 0], tenant_id=tenant, limit=50
        )
    assert a_after.status is RouteStatus.COMPLETED
    assert len(a_after.hits) == N


def test_rollback_removes_new_space_and_leaves_prior_memory_intact(db, sessions, tenant):
    sources = _seed_space_a(db, tenant)
    source_text_for = lambda kind, oid: sources.get(oid)  # noqa: E731
    job = f"job-rb-{tenant}"

    outcome = start_or_resume_reindex(
        sessions,
        job_id=job,
        object_kind="episodic",
        from_space_id=SPACE_A,
        to_engine=ENGINE_B,
        source_text_for=source_text_for,
        tenant_id=tenant,
    )
    assert outcome.status == STATUS_COMPLETED
    with sessions() as s:
        assert count_in_space(s, embedding_space_id=SPACE_B, tenant_id=tenant) == N

    rb = rollback_reindex(sessions, job_id=job)
    assert rb.status == "rolled_back"

    with sessions() as s:
        # New space is gone …
        assert count_in_space(s, embedding_space_id=SPACE_B, tenant_id=tenant) == 0
        # … the source space is fully intact and recallable.
        assert count_in_space(s, embedding_space_id=SPACE_A, tenant_id=tenant) == N
        a = route_similarity(
            s, active_space_id=SPACE_A, query_vector=[1, 0, 0, 0], tenant_id=tenant, limit=50
        )
        assert len(a.hits) == N
        # A query in the (now empty) new space degrades rather than lying.
        b = route_similarity(
            s, active_space_id=SPACE_B, query_vector=[1, 0, 0, 0], tenant_id=tenant, limit=50
        )
        assert b.status is RouteStatus.DEGRADED


def _space_a_rows(db, tenant):
    import sqlalchemy as sa
    from app.memory.embedding.models import MemoryEmbeddingIdentity

    return list(
        db.execute(
            sa.select(MemoryEmbeddingIdentity).where(
                MemoryEmbeddingIdentity.tenant_id == tenant,
                MemoryEmbeddingIdentity.embedding_space_id == SPACE_A,
            )
        )
        .scalars()
        .all()
    )
