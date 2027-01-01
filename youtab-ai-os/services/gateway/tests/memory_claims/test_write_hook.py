"""The atomic, flag-gated, non-aborting write hook (ADR-0068 §5.3).

These exercise the enqueue seam directly against a session, the way
``MemoryStore.insert_episodic`` calls it. Ordinary write behaviour (zero Engine
calls) is guaranteed structurally: the hook imports and calls no provider.
"""

from __future__ import annotations

from sqlalchemy import func, select

from app.memory_claims.enums import JobState
from app.memory_claims.models import MemoryClaimExtractionJob
from app.memory_claims.scope import ClaimScope
from app.memory_claims.write_hook import enqueue_extraction_if_eligible

SCOPE = ClaimScope(tenant_id="t1", user_id="u1")
CONTENT = "The user prefers dark mode and works in the Berlin office."


def _count(session) -> int:
    return session.scalar(select(func.count()).select_from(MemoryClaimExtractionJob))


def _enqueue(session, **overrides):
    args = dict(
        scope=SCOPE,
        source_memory_id="m1",
        source_kind="episodic",
        source_origin="user",
        content=CONTENT,
    )
    args.update(overrides)
    return enqueue_extraction_if_eligible(session, **args)


def test_flag_off_is_a_noop(claims_session, monkeypatch):
    monkeypatch.delenv("MEMORY_CLAIMS_EXTRACTION_ENABLED", raising=False)
    assert _enqueue(claims_session) is None
    assert _count(claims_session) == 0


def test_eligible_enqueues_one_queued_job(claims_session, monkeypatch):
    monkeypatch.setenv("MEMORY_CLAIMS_EXTRACTION_ENABLED", "1")
    job_id = _enqueue(claims_session)
    assert job_id is not None
    assert _count(claims_session) == 1
    row = claims_session.get(MemoryClaimExtractionJob, job_id)
    assert row.state == JobState.QUEUED.value
    assert row.tenant_id == "t1"
    assert row.user_id == "u1"
    assert row.memory_domain == "simorgh"
    assert row.eligibility_reason == "eligible"
    assert row.source_content_hash


def test_ineligible_short_content_enqueues_nothing(claims_session, monkeypatch):
    monkeypatch.setenv("MEMORY_CLAIMS_EXTRACTION_ENABLED", "1")
    assert _enqueue(claims_session, content="hi") is None
    assert _count(claims_session) == 0


def test_duplicate_enqueue_is_idempotent(claims_session, monkeypatch):
    monkeypatch.setenv("MEMORY_CLAIMS_EXTRACTION_ENABLED", "1")
    first = _enqueue(claims_session)
    claims_session.flush()
    second = _enqueue(claims_session)
    assert first is not None
    assert second is None  # same source + generations => no second job
    assert _count(claims_session) == 1


def test_backpressure_records_durable_deferred_job(claims_session, monkeypatch):
    monkeypatch.setenv("MEMORY_CLAIMS_EXTRACTION_ENABLED", "1")
    monkeypatch.setenv("MEMORY_CLAIMS_PER_TENANT_INFLIGHT", "1")
    assert _enqueue(claims_session, source_memory_id="m1") is not None
    claims_session.flush()
    # Second distinct source is at capacity: it is NOT dropped and NOT rejected. It
    # is recorded as a durable DEFERRED job — a queryable repair intent the enqueue
    # reconciler promotes to QUEUED when in-flight work drains. Backpressure throttles
    # optional work; it never silently loses an eligible source (Owner correction 3).
    deferred = _enqueue(claims_session, source_memory_id="m2")
    assert deferred is not None
    assert _count(claims_session) == 2
    row = claims_session.get(MemoryClaimExtractionJob, deferred)
    assert row.state == JobState.DEFERRED.value
    assert row.last_error == "backpressure"


def test_eligible_source_fails_visibly_when_no_durable_outcome_can_be_written(monkeypatch):
    monkeypatch.setenv("MEMORY_CLAIMS_EXTRACTION_ENABLED", "1")

    class _Broken:
        def begin_nested(self, *a, **k):
            raise RuntimeError("db down")

        def scalar(self, *a, **k):
            raise RuntimeError("db down")

    # An ELIGIBLE source whose durable outcome (QUEUED or DEFERRED job) cannot be
    # recorded fails closed: the hook RAISES so the enclosing source write aborts,
    # rather than committing an eligible source with no job and only a log line.
    import pytest

    with pytest.raises(RuntimeError):
        _enqueue(_Broken())


def test_ineligible_source_never_touches_a_bad_session(monkeypatch):
    monkeypatch.setenv("MEMORY_CLAIMS_EXTRACTION_ENABLED", "1")

    class _Broken:
        def begin_nested(self, *a, **k):
            raise RuntimeError("db down")

        def scalar(self, *a, **k):
            raise RuntimeError("db down")

    # Ordinary Memory availability is preserved: an ineligible source returns from
    # the pure deterministic gate before any database work, so a broken session is
    # never touched and the write proceeds unaffected.
    assert _enqueue(_Broken(), content="hi") is None


def test_erasure_propagation_follows_extraction(monkeypatch):
    # It must be IMPOSSIBLE to have extraction on while erasure propagation is off:
    # enabling extraction implies erasure propagation, so a forget always records a
    # durable erasure event and never orphans claims.
    from app.memory_claims import config

    monkeypatch.delenv("MEMORY_CLAIMS_ERASURE_ENABLED", raising=False)
    monkeypatch.setenv("MEMORY_CLAIMS_EXTRACTION_ENABLED", "1")
    assert config.erasure_propagation_enabled() is True

    # With both off, propagation is off (no claims exist to orphan).
    monkeypatch.setenv("MEMORY_CLAIMS_EXTRACTION_ENABLED", "0")
    assert config.erasure_propagation_enabled() is False

    # The dedicated flag still enables it independently (e.g. after extraction off).
    monkeypatch.setenv("MEMORY_CLAIMS_ERASURE_ENABLED", "1")
    assert config.erasure_propagation_enabled() is True
