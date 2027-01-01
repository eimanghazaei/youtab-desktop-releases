"""Recall (flag-gated + degraded lexical), deferred embedding, projection outbox
delivery, and erasure propagation (ADR-0068 §5.7/5.9/2.11/2.21/2.22)."""

from __future__ import annotations

from sqlalchemy import func, select

from app.memory_claims.embedding import ClaimEmbeddingWorker
from app.memory_claims.enums import AssertionState, JobState, OutboxState, ProjectionOp
from app.memory_claims.erasure import erase_source
from app.memory_claims.extraction.worker import ExtractionWorker
from app.memory_claims.models import (
    MemoryClaimAssertion,
    MemoryClaimEmbeddingJob,
    MemoryClaimExtractionJob,
    MemoryClaimProjectionOutbox,
)
from app.memory_claims.projection import ClaimProjectionWorker
from app.memory_claims.recall import LEXICAL_METHOD, recall_active_claims
from app.memory_claims.scope import ClaimScope

from _fakes import FakeExtractor, FakeLoader, candidates, grounded, seed_job

SCOPE = ClaimScope(tenant_id="t1", user_id="u1")
SRC = "The user prefers dark mode. The user works in the Berlin office."


def _seed_active(factory, session):
    seed_job(session, content=SRC)
    ExtractionWorker(
        factory,
        extractor=FakeExtractor(
            candidates(
                grounded("user", "prefers", "dark mode", "The user prefers dark mode"),
                grounded(
                    "user",
                    "works_in",
                    "Berlin office",
                    "the user works in the Berlin office",
                    object_type="entity",
                ),
            )
        ),
        source_loader=FakeLoader(SRC),
        worker_id="w1",
    ).run_once()
    session.expire_all()


# -- recall ---------------------------------------------------------------------


def test_recall_off_by_default(claims_session_factory, claims_session, monkeypatch):
    monkeypatch.delenv("MEMORY_CLAIMS_RECALL_ENABLED", raising=False)
    _seed_active(claims_session_factory, claims_session)
    assert recall_active_claims(claims_session, SCOPE) == []


def test_recall_returns_active_and_filters(claims_session_factory, claims_session, monkeypatch):
    monkeypatch.setenv("MEMORY_CLAIMS_RECALL_ENABLED", "1")
    _seed_active(claims_session_factory, claims_session)
    all_claims = recall_active_claims(claims_session, SCOPE)
    assert len(all_claims) == 2
    prefers = recall_active_claims(claims_session, SCOPE, predicate="prefers")
    assert len(prefers) == 1 and prefers[0].object_value == "dark mode"
    lexical = recall_active_claims(claims_session, SCOPE, query_text="works")
    assert len(lexical) == 1
    assert LEXICAL_METHOD == "sql_like_term_overlap"


def test_recall_excludes_other_users(claims_session_factory, claims_session, monkeypatch):
    monkeypatch.setenv("MEMORY_CLAIMS_RECALL_ENABLED", "1")
    _seed_active(claims_session_factory, claims_session)
    other = ClaimScope(tenant_id="t1", user_id="someone_else")
    assert recall_active_claims(claims_session, other) == []


# -- deferred embedding ---------------------------------------------------------


class _FakeEmbedder:
    def __init__(self, fail=False):
        self.fail = fail

    def embed(self, text):
        if self.fail:
            raise RuntimeError("embedding provider down")
        return ([0.1, 0.2, 0.3], "space-v1")


def test_embedding_fills_vector_and_completes(claims_session_factory, claims_session):
    _seed_active(claims_session_factory, claims_session)
    before = claims_session.scalar(select(func.count()).select_from(MemoryClaimEmbeddingJob))
    assert before == 2  # one per ACTIVE assertion
    worker = ClaimEmbeddingWorker(claims_session_factory, embedder=_FakeEmbedder())
    assert worker.process_one() is not None
    claims_session.expire_all()
    embedded = claims_session.scalars(
        select(MemoryClaimAssertion).where(MemoryClaimAssertion.embedding.isnot(None))
    ).all()
    assert len(embedded) == 1
    assert embedded[0].embedding_space_id == "space-v1"


def test_embedding_outage_never_loses_the_claim(claims_session_factory, claims_session):
    _seed_active(claims_session_factory, claims_session)
    worker = ClaimEmbeddingWorker(claims_session_factory, embedder=_FakeEmbedder(fail=True))
    worker.process_one()
    claims_session.expire_all()
    # The claim is untouched and still ACTIVE; the embedding job is retryable.
    active = claims_session.scalars(
        select(MemoryClaimAssertion).where(
            MemoryClaimAssertion.effective_state == AssertionState.ACTIVE.value
        )
    ).all()
    assert len(active) == 2
    job = claims_session.scalars(
        select(MemoryClaimEmbeddingJob).where(
            MemoryClaimEmbeddingJob.state == JobState.RETRYABLE_FAILED.value
        )
    ).all()
    assert len(job) == 1


# -- projection outbox ----------------------------------------------------------


class _FakeSink:
    def __init__(self):
        self.upserts = []
        self.deletes = []

    def upsert(self, *, point_id, vector, payload):
        self.upserts.append(point_id)

    def delete(self, *, point_id):
        self.deletes.append(point_id)


def test_projection_delivers_only_embedded_active(
    claims_session_factory, claims_session, monkeypatch
):
    monkeypatch.setenv("MEMORY_CLAIMS_PROJECTION_ENABLED", "1")
    _seed_active(claims_session_factory, claims_session)
    # Embed exactly one assertion; the other stays vector-less.
    ClaimEmbeddingWorker(claims_session_factory, embedder=_FakeEmbedder()).process_one()
    sink = _FakeSink()
    delivered = ClaimProjectionWorker(claims_session_factory, sink=sink).deliver_once()
    assert delivered == 1
    assert len(sink.upserts) == 1
    # The un-embedded intent is left pending, not delivered without a vector.
    claims_session.expire_all()
    pending = claims_session.scalars(
        select(MemoryClaimProjectionOutbox).where(
            MemoryClaimProjectionOutbox.state == OutboxState.PENDING.value
        )
    ).all()
    assert len(pending) == 1


def test_projection_off_delivers_nothing(claims_session_factory, claims_session, monkeypatch):
    monkeypatch.delenv("MEMORY_CLAIMS_PROJECTION_ENABLED", raising=False)
    _seed_active(claims_session_factory, claims_session)
    ClaimEmbeddingWorker(claims_session_factory, embedder=_FakeEmbedder()).process_one()
    assert ClaimProjectionWorker(claims_session_factory, sink=_FakeSink()).deliver_once() == 0


# -- erasure --------------------------------------------------------------------


def test_erasure_propagates_and_reports(claims_session_factory, claims_session):
    _seed_active(claims_session_factory, claims_session)
    source_id = claims_session.scalars(select(MemoryClaimExtractionJob.source_memory_id)).first()
    report = erase_source(
        claims_session,
        scope=SCOPE,
        source_memory_id=source_id,
        policy_epoch="e",
        reason="user requested erasure",
    )
    claims_session.commit()
    claims_session.expire_all()
    assert report.assertions_erased == 2
    assert report.projection_deletes_enqueued == 2
    # All assertions for the source are ERASED, none ACTIVE.
    states = claims_session.scalars(select(MemoryClaimAssertion.effective_state)).all()
    assert set(states) == {AssertionState.ERASED.value}
    # Jobs and embedding jobs cancelled; convergent DELETE intents queued.
    assert claims_session.scalars(select(MemoryClaimExtractionJob.state)).all() == [
        JobState.ERASED.value
    ]
    deletes = claims_session.scalars(
        select(MemoryClaimProjectionOutbox).where(
            MemoryClaimProjectionOutbox.operation == ProjectionOp.DELETE.value
        )
    ).all()
    assert len(deletes) == 2
