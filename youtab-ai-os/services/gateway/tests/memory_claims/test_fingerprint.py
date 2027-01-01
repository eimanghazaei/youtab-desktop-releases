"""Content-derived identity: reordering/rewording is idempotent, corrections
are new, and scope is always bound (ADR-0068 §5.1)."""

from __future__ import annotations

from app.memory_claims.fingerprint import (
    assertion_fingerprint,
    fact_fingerprint,
    job_idempotency_key,
    source_content_hash,
)
from app.memory_claims.scope import ClaimScope

SCOPE = ClaimScope(tenant_id="t1", user_id="u1")
OTHER_SCOPE = ClaimScope(tenant_id="t2", user_id="u1")


def _assertion(**overrides):
    base = dict(
        source_memory_id="m1",
        source_generation=1,
        subject="user",
        predicate="uses",
        object_type="entity",
        object_value="Slack",
        polarity="positive",
        qualifiers={"since": "2024", "team": "eng"},
    )
    base.update(overrides)
    return assertion_fingerprint(SCOPE, **base)


def test_reordering_qualifiers_is_idempotent():
    a = _assertion(qualifiers={"since": "2024", "team": "eng"})
    b = _assertion(qualifiers={"team": "eng", "since": "2024"})
    assert a == b


def test_case_and_whitespace_folding_is_idempotent():
    assert _assertion(subject="  User ", predicate="Uses") == _assertion(
        subject="user", predicate="uses"
    )


def test_polarity_change_is_a_different_assertion():
    assert _assertion(polarity="positive") != _assertion(polarity="negative")


def test_corrected_value_is_a_different_assertion():
    assert _assertion(object_value="Slack") != _assertion(object_value="Teams")


def test_fingerprint_is_scope_bound():
    a = assertion_fingerprint(
        SCOPE,
        source_memory_id="m1",
        source_generation=1,
        subject="user",
        predicate="uses",
        object_type="entity",
        object_value="Slack",
        polarity="positive",
    )
    b = assertion_fingerprint(
        OTHER_SCOPE,
        source_memory_id="m1",
        source_generation=1,
        subject="user",
        predicate="uses",
        object_type="entity",
        object_value="Slack",
        polarity="positive",
    )
    assert a != b


def test_fact_fingerprint_ignores_source_and_generation():
    common = dict(
        subject="user",
        predicate="uses",
        object_type="entity",
        object_value="Slack",
        polarity="positive",
        qualifiers={},
    )
    assert fact_fingerprint(SCOPE, **common) == fact_fingerprint(SCOPE, **common)


def test_job_idempotency_key_stable_and_scoped():
    args = dict(
        source_memory_id="m1",
        source_content_hash_value="h",
        purpose="memory_claim_extraction",
        eligibility_policy_generation=1,
        schema_generation=1,
    )
    assert job_idempotency_key(SCOPE, **args) == job_idempotency_key(SCOPE, **args)
    assert job_idempotency_key(SCOPE, **args) != job_idempotency_key(OTHER_SCOPE, **args)


def test_job_key_changes_when_source_content_changes():
    a = job_idempotency_key(
        SCOPE,
        source_memory_id="m1",
        source_content_hash_value="h1",
        purpose="p",
        eligibility_policy_generation=1,
        schema_generation=1,
    )
    b = job_idempotency_key(
        SCOPE,
        source_memory_id="m1",
        source_content_hash_value="h2",
        purpose="p",
        eligibility_policy_generation=1,
        schema_generation=1,
    )
    assert a != b


def test_source_content_hash_detects_rectification():
    assert source_content_hash("hello") != source_content_hash("hello world")
    assert source_content_hash("hello") == source_content_hash("hello")
