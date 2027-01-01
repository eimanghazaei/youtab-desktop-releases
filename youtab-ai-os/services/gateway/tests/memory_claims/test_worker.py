"""End-to-end extraction worker on SQLite with injected fakes (ADR-0068 §5.4/5.5).

Covers 0/1/N grounded assertions, out-of-span rejection, stale/erased source,
fail-closed Engine retry->terminal, invalid output, idempotent replay, atomic
finalization, and trust-aware supersession.
"""

from __future__ import annotations

from sqlalchemy import func, select

from app.memory_claims.enums import AssertionState, ErrorClass, JobState, TrustSource
from app.memory_claims.extraction.worker import ExtractionWorker
from app.memory_claims.fingerprint import (
    assertion_fingerprint,
    fact_fingerprint,
    slot_fingerprint,
)
from app.memory_claims.models import (
    MemoryClaimAssertion,
    MemoryClaimAuthorityDecision,
    MemoryClaimDerivation,
    MemoryClaimEmbeddingJob,
    MemoryClaimExtractionJob,
    MemoryClaimLifecycleEvent,
    MemoryClaimProjectionOutbox,
    MemorySemanticFact,
)
from app.memory_claims.scope import ClaimScope

from _fakes import (
    SOURCE,
    EngineNotExecutable,
    FakeExtractor,
    FakeLoader,
    candidates,
    grounded,
    seed_job,
)


def _worker(factory, extractor, content=SOURCE):
    return ExtractionWorker(
        factory, extractor=extractor, source_loader=FakeLoader(content), worker_id="w1"
    )


def _count(session, model) -> int:
    return session.scalar(select(func.count()).select_from(model))


def test_two_grounded_assertions_activate(claims_session_factory, claims_session):
    seed_job(claims_session)
    extractor = FakeExtractor(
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
    )
    outcome = _worker(claims_session_factory, extractor).run_once()
    assert outcome.state == JobState.COMPLETED.value
    assert outcome.assertions_created == 2

    claims_session.expire_all()
    assert _count(claims_session, MemoryClaimAssertion) == 2
    states = claims_session.scalars(select(MemoryClaimAssertion.effective_state)).all()
    assert all(s == AssertionState.ACTIVE.value for s in states)
    assert _count(claims_session, MemorySemanticFact) == 2
    assert _count(claims_session, MemoryClaimDerivation) == 2
    # ACTIVATE authority decision recorded for each.
    verbs = claims_session.scalars(select(MemoryClaimAuthorityDecision.decision)).all()
    assert verbs.count("activate") == 2
    # Projection + embedding intents committed atomically for ACTIVE assertions.
    assert _count(claims_session, MemoryClaimProjectionOutbox) == 2
    assert _count(claims_session, MemoryClaimEmbeddingJob) == 2
    # Every assertion is AI_INFERRED — extraction never mints higher trust.
    trusts = claims_session.scalars(select(MemoryClaimAssertion.trust_source)).all()
    assert set(trusts) == {TrustSource.AI_INFERRED.value}
    # Derivation carries Engine identity as provenance (not hard-coded anywhere).
    deriv = claims_session.scalars(select(MemoryClaimDerivation)).first()
    assert deriv.provider_id == "engine.test"
    assert deriv.model_digest == "digest-abc123"


def test_out_of_span_candidate_never_activates(claims_session_factory, claims_session):
    seed_job(claims_session)
    extractor = FakeExtractor(
        candidates(
            grounded("user", "prefers", "dark mode", "The user prefers dark mode"),
            # This quote is NOT in the source -> hallucinated -> rejected.
            grounded("user", "salary", "1000000", "the user earns a million dollars"),
        )
    )
    outcome = _worker(claims_session_factory, extractor).run_once()
    assert outcome.state == JobState.COMPLETED.value
    assert outcome.assertions_created == 1
    claims_session.expire_all()
    assert _count(claims_session, MemoryClaimAssertion) == 1


def test_zero_assertions_is_a_valid_completion(claims_session_factory, claims_session):
    seed_job(claims_session)
    outcome = _worker(claims_session_factory, FakeExtractor(candidates())).run_once()
    assert outcome.state == JobState.COMPLETED.value
    assert outcome.assertions_created == 0
    claims_session.expire_all()
    assert _count(claims_session, MemoryClaimAssertion) == 0


def test_source_changed_is_terminal(claims_session_factory, claims_session):
    seed_job(claims_session, content=SOURCE)
    # Loader now returns different content -> hash mismatch -> stale.
    worker = ExtractionWorker(
        claims_session_factory,
        extractor=FakeExtractor(candidates(grounded("a", "b", "c", "x"))),
        source_loader=FakeLoader("completely different content now"),
        worker_id="w1",
    )
    outcome = worker.run_once()
    assert outcome.state == JobState.TERMINAL_FAILED.value
    claims_session.expire_all()
    job = claims_session.scalars(select(MemoryClaimExtractionJob)).one()
    assert job.error_class == ErrorClass.STALE_SOURCE.value
    assert _count(claims_session, MemoryClaimAssertion) == 0


def test_erased_source_is_terminal(claims_session_factory, claims_session):
    seed_job(claims_session)
    worker = ExtractionWorker(
        claims_session_factory,
        extractor=FakeExtractor(candidates(grounded("a", "b", "c", "x"))),
        source_loader=FakeLoader(SOURCE, erased=True),
        worker_id="w1",
    )
    outcome = worker.run_once()
    assert outcome.state == JobState.TERMINAL_FAILED.value
    claims_session.expire_all()
    job = claims_session.scalars(select(MemoryClaimExtractionJob)).one()
    assert job.error_class == ErrorClass.ERASED_SOURCE.value


def test_engine_not_executable_retries_then_terminal(claims_session_factory, claims_session):
    seed_job(claims_session)
    extractor = FakeExtractor(candidates(), raise_exc=EngineNotExecutable("no engine admitted"))
    worker = _worker(claims_session_factory, extractor)
    # max_attempts=3: attempts 1 and 2 -> retryable, attempt 3 -> terminal.
    o1 = worker.run_once()
    assert o1.state == JobState.RETRYABLE_FAILED.value
    claims_session.expire_all()
    job = claims_session.scalars(select(MemoryClaimExtractionJob)).one()
    assert job.error_class == ErrorClass.PROVIDER_UNAVAILABLE.value
    # Make it claimable again immediately (clear the backoff) and re-run.
    job.next_retry_at = None
    claims_session.commit()
    o2 = worker.run_once()
    assert o2.state == JobState.RETRYABLE_FAILED.value
    claims_session.expire_all()
    job = claims_session.scalars(select(MemoryClaimExtractionJob)).one()
    job.next_retry_at = None
    claims_session.commit()
    o3 = worker.run_once()
    assert o3.state == JobState.TERMINAL_FAILED.value
    # Source memory was never lost or mutated by any of this.
    claims_session.expire_all()
    assert _count(claims_session, MemoryClaimAssertion) == 0


def test_invalid_output_is_terminal(claims_session_factory, claims_session):
    seed_job(claims_session)
    outcome = _worker(claims_session_factory, FakeExtractor("this is not json")).run_once()
    assert outcome.state == JobState.TERMINAL_FAILED.value
    claims_session.expire_all()
    job = claims_session.scalars(select(MemoryClaimExtractionJob)).one()
    assert job.error_class == ErrorClass.INVALID_OUTPUT.value


def test_replay_is_idempotent(claims_session_factory, claims_session):
    extractor = FakeExtractor(
        candidates(grounded("user", "prefers", "dark mode", "The user prefers dark mode"))
    )
    job_id = seed_job(claims_session, source_id="m1", generation=1)
    worker = _worker(claims_session_factory, extractor)
    worker.run_once()
    claims_session.expire_all()
    assert _count(claims_session, MemoryClaimAssertion) == 1
    # Simulate a crash-reclaim: the SAME job is finalized again (at-least-once).
    # The assertion already current for its fingerprint is not duplicated.
    worker.process_job(job_id)
    claims_session.expire_all()
    assert _count(claims_session, MemoryClaimAssertion) == 1


def test_ai_cannot_supersede_a_seeded_higher_trust_active(claims_session_factory, claims_session):
    # Pre-seed a USER_DECLARED ACTIVE assertion for the "office" slot.
    scope = ClaimScope(tenant_id="t1", user_id="u1")
    slot = slot_fingerprint(scope, subject="user", predicate="works_in", qualifiers={})
    fp = assertion_fingerprint(
        scope,
        source_memory_id="seed",
        source_generation=1,
        subject="user",
        predicate="works_in",
        object_type="entity",
        object_value="Munich office",
        polarity="positive",
        qualifiers={},
    )
    fact = MemorySemanticFact(
        **scope.as_row_columns(),
        fingerprint=fact_fingerprint(
            scope,
            subject="user",
            predicate="works_in",
            object_type="entity",
            object_value="Munich office",
            polarity="positive",
            qualifiers={},
        ),
        subject="user",
        predicate="works_in",
        object_type="entity",
        object_value="Munich office",
        polarity="positive",
        qualifiers={},
    )
    claims_session.add(fact)
    claims_session.flush()
    seeded = MemoryClaimAssertion(
        **scope.as_row_columns(),
        job_id="seedjob",
        semantic_fact_id=fact.fact_id,
        source_memory_id="seed",
        source_generation=1,
        source_content_hash="h",
        fingerprint=fp,
        slot_fingerprint=slot,
        subject="user",
        predicate="works_in",
        object_type="entity",
        object_value="Munich office",
        polarity="positive",
        qualifiers={},
        trust_source=TrustSource.USER_DECLARED.value,
        effective_state=AssertionState.ACTIVE.value,
    )
    # A job producing the assertion this seeded row FKs to must exist first.
    claims_session.add(
        MemoryClaimExtractionJob(
            job_id="seedjob",
            **scope.as_row_columns(),
            source_memory_id="seed",
            source_kind="episodic",
            source_generation=1,
            source_content_hash="h",
            purpose="p",
            eligibility_policy_generation=1,
            schema_generation=1,
            idempotency_key="seedk",
            state=JobState.COMPLETED.value,
        )
    )
    claims_session.flush()
    claims_session.add(seeded)
    claims_session.commit()

    # Now extraction produces a conflicting AI claim: office = Berlin.
    seed_job(claims_session, source_id="m9")
    extractor = FakeExtractor(
        candidates(
            grounded(
                "user",
                "works_in",
                "Berlin office",
                "the user works in the Berlin office",
                object_type="entity",
            ),
        )
    )
    _worker(claims_session_factory, extractor).run_once()

    claims_session.expire_all()
    # The user-declared assertion stays ACTIVE; the AI one is REJECTED.
    seeded_row = claims_session.get(MemoryClaimAssertion, seeded.assertion_id)
    assert seeded_row.effective_state == AssertionState.ACTIVE.value
    ai_rows = claims_session.scalars(
        select(MemoryClaimAssertion).where(
            MemoryClaimAssertion.trust_source == TrustSource.AI_INFERRED.value
        )
    ).all()
    assert len(ai_rows) == 1
    assert ai_rows[0].effective_state == AssertionState.REJECTED.value
