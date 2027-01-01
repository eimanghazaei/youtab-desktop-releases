"""Regression tests for the P1 review findings (ADR-0068 §5.5/5.7/5.9 + §6).

- grounding rejects a real quote paired with an unrelated free-text value;
- worker finalization re-verifies the source and aborts if it changed/erased
  during the (untransacted) provider call;
- the deferred-embedding worker never re-populates a non-ACTIVE assertion;
- a relation under a TRAILING reporting matrix ("X, the report claims.") is
  reported speech, not an assertion, and must fail closed (assert-guard-1.2.0).
"""

from __future__ import annotations

from sqlalchemy import func, select

from app.memory_claims.embedding import ClaimEmbeddingWorker
from app.memory_claims.enums import AssertionState, ErrorClass, JobState
from app.memory_claims.extraction.validation import validate_candidate
from app.memory_claims.extraction.contract import parse_candidates
from app.memory_claims.extraction.worker import ExtractionWorker, SourceRecord
from app.memory_claims.config import limits
from app.memory_claims.fingerprint import source_content_hash
from app.memory_claims.models import MemoryClaimAssertion, MemoryClaimExtractionJob

from _fakes import FakeExtractor, FakeLoader, candidates, grounded, seed_job

SRC = "The user prefers dark mode. The user works in the Berlin office."


def test_grounded_quote_with_unrelated_value_is_rejected():
    # The quote is a real span, but the asserted value is not in the source.
    cand = parse_candidates(
        candidates(
            grounded(
                "user",
                "works_in",
                "Tokyo office",
                "the user works in the Berlin office",
                object_type="entity",
            )
        ),
        max_items=32,
    )[0]
    verdict = validate_candidate(cand, source_content=SRC, limits=limits())
    assert verdict.valid is False
    assert verdict.reason == "object_not_in_quote"


def test_trailing_reported_attribution_is_rejected():
    # Greptile P1 (assert-guard-1.2.0): an inverted reporting construction places the
    # reporting matrix AFTER the grounded relation ("… the Berlin office, the report
    # claims."). The relation grounds in the leading clause, so the leading prefix is
    # empty; the guard must also scan the sentence tail, else a merely-reported
    # relation persists/recalls/embeds/projects as an asserted fact.
    src = "The user works in the Berlin office, the report claims."
    cand = parse_candidates(
        candidates(
            grounded(
                "user",
                "works_in",
                "Berlin office",
                "the user works in the berlin office, the report claims",
                object_type="entity",
            )
        ),
        max_items=32,
    )[0]
    verdict = validate_candidate(cand, source_content=src, limits=limits())
    assert verdict.valid is False
    assert verdict.reason == "relation_not_asserted_matrix"


def test_trailing_attribution_with_adjacent_comma_is_rejected():
    # Greptile P1 (assert-guard-1.2.1): the reporting verb is butted against a comma
    # ("… sources say, but …"), so a whitespace-only tokenizer kept "say," and missed
    # it. Edge punctuation is stripped before vocab membership; still fails closed.
    src = "The user works in the Berlin office, sources say, but nobody agrees."
    cand = parse_candidates(
        candidates(
            grounded(
                "user",
                "works_in",
                "Berlin office",
                "the user works in the berlin office, sources say, but nobody agrees",
                object_type="entity",
            )
        ),
        max_items=32,
    )[0]
    verdict = validate_candidate(cand, source_content=src, limits=limits())
    assert verdict.valid is False
    assert verdict.reason == "relation_not_asserted_matrix"


def test_reporting_matrix_in_subject_predicate_gap_is_rejected():
    # Greptile P1 (assert-guard-1.2.2): the reporting verb sits BETWEEN the grounded
    # subject and predicate ("Bob claims he uses Zoom"), landing in the gap that was
    # only checked for non-factive modals. The relation is Bob's claim, not an
    # asserted fact, and must fail closed.
    src = "Bob claims he uses Zoom."
    cand = parse_candidates(
        candidates(
            grounded("Bob", "uses", "Zoom", "bob claims he uses zoom", object_type="entity")
        ),
        max_items=32,
    )[0]
    verdict = validate_candidate(cand, source_content=src, limits=limits())
    assert verdict.valid is False
    assert verdict.reason == "relation_not_asserted_matrix"


def test_valid_assertion_coordinated_with_a_reporting_clause_is_accepted():
    # Greptile P1 (assert-guard-1.2.3): a valid assertion followed by a coordinated
    # independent reporting clause ("… the Berlin office, and the manager says it is
    # temporary.") must NOT be over-refused — the reporting verb governs its own
    # object, not the grounded relation.
    src = "The user works in the Berlin office, and the manager says it is temporary."
    cand = parse_candidates(
        candidates(
            grounded(
                "user",
                "works_in",
                "Berlin office",
                "the user works in the berlin office",
                object_type="entity",
            )
        ),
        max_items=32,
    )[0]
    assert validate_candidate(cand, source_content=src, limits=limits()).valid is True


def test_trailing_matrix_in_a_later_sentence_still_accepts():
    # Scope control: the trailing-tail scan is bounded to the relation's OWN sentence,
    # so a reporting matrix in a LATER sentence must NOT refuse this asserted relation.
    src = "The user works in the Berlin office. The report claims other things."
    cand = parse_candidates(
        candidates(
            grounded(
                "user",
                "works_in",
                "Berlin office",
                "the user works in the berlin office",
                object_type="entity",
            )
        ),
        max_items=32,
    )[0]
    assert validate_candidate(cand, source_content=src, limits=limits()).valid is True


def test_grounded_and_supported_value_is_accepted():
    cand = parse_candidates(
        candidates(
            grounded(
                "user",
                "works_in",
                "Berlin office",
                "the user works in the Berlin office",
                object_type="entity",
            )
        ),
        max_items=32,
    )[0]
    assert validate_candidate(cand, source_content=SRC, limits=limits()).valid is True


class _MidflightChangeLoader:
    """Matches the job hash on the first load, then reports a changed source."""

    def __init__(self, first: str, second: str):
        self._first = first
        self._second = second
        self._calls = 0

    def load(self, session, *, scope, source_memory_id, lock=False) -> SourceRecord:
        self._calls += 1
        content = self._first if self._calls == 1 else self._second
        return SourceRecord(
            exists=True,
            erased=False,
            content=content,
            content_hash=source_content_hash(content),
            generation=1,
        )


def test_finalize_reverifies_source_and_aborts_on_midflight_change(
    claims_session_factory, claims_session
):
    seed_job(claims_session, content=SRC)
    worker = ExtractionWorker(
        claims_session_factory,
        extractor=FakeExtractor(
            candidates(grounded("user", "prefers", "dark mode", "The user prefers dark mode"))
        ),
        source_loader=_MidflightChangeLoader(SRC, "the source was rewritten entirely"),
        worker_id="w1",
    )
    outcome = worker.run_once()
    assert outcome.state == JobState.TERMINAL_FAILED.value
    claims_session.expire_all()
    job = claims_session.scalars(select(MemoryClaimExtractionJob)).one()
    assert job.error_class == ErrorClass.STALE_SOURCE.value
    # No claim was grounded in content that changed under the worker's feet.
    assert claims_session.scalar(select(func.count()).select_from(MemoryClaimAssertion)) == 0


def test_embedding_skips_a_non_active_assertion(claims_session_factory, claims_session):
    # Seed an ACTIVE assertion + its embedding job, then erase it before embedding.
    seed_job(claims_session, content=SRC)
    ExtractionWorker(
        claims_session_factory,
        extractor=FakeExtractor(
            candidates(grounded("user", "prefers", "dark mode", "The user prefers dark mode"))
        ),
        source_loader=FakeLoader(SRC),
        worker_id="w1",
    ).run_once()
    claims_session.expire_all()
    assertion = claims_session.scalars(select(MemoryClaimAssertion)).one()
    assertion.effective_state = AssertionState.ERASED.value
    assertion.embedding = None
    claims_session.commit()

    ClaimEmbeddingWorker(
        claims_session_factory,
        embedder=type("E", (), {"embed": lambda self, t: ([0.1, 0.2], "space-v1")})(),
    ).process_one()

    claims_session.expire_all()
    refreshed = claims_session.get(MemoryClaimAssertion, assertion.assertion_id)
    # No vector was written back onto the erased assertion.
    assert refreshed.embedding is None
    assert refreshed.effective_state == AssertionState.ERASED.value
