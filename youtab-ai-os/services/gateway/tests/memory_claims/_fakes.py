"""Deterministic fakes for the extraction worker tests.

They exercise the full finalization flow without a live Engine or the memory
store. A fake Engine is not a claim that a real provider behaves this way; the
real router path is proven separately (fail-closed) in test_router_fail_closed.
"""

from __future__ import annotations

import json

from app.memory_claims.enums import JobState
from app.memory_claims.extraction.router import ExtractionResult
from app.memory_claims.extraction.worker import SourceRecord
from app.memory_claims.fingerprint import source_content_hash
from app.memory_claims.models import MemoryClaimExtractionJob

SOURCE = "The user prefers dark mode. The user works in the Berlin office."


class EngineNotExecutable(Exception):
    """Stand-in whose class name matches the router's fail-closed type."""


class FakeExtractor:
    def __init__(self, output, *, raise_exc: Exception | None = None):
        self._output = output
        self._raise = raise_exc
        self.calls = 0

    def extract(self, source_text: str) -> ExtractionResult:
        self.calls += 1
        if self._raise is not None:
            raise self._raise
        return ExtractionResult(
            raw_output=self._output,
            provider_id="engine.test",
            model_id="engine.test",
            model_digest="digest-abc123",
            router_decision={"purpose": "memory_claim_extraction", "engine_id": "engine.test"},
        )


class FakeLoader:
    def __init__(self, content: str, *, erased: bool = False, exists: bool = True):
        self._content = content
        self._erased = erased
        self._exists = exists

    def load(self, session, *, scope, source_memory_id, lock=False) -> SourceRecord:
        return SourceRecord(
            exists=self._exists,
            erased=self._erased,
            content=self._content,
            content_hash=source_content_hash(self._content),
            generation=1,
        )


def candidates(*items) -> str:
    return json.dumps(list(items))


def grounded(
    subject, predicate, value, quote, *, polarity="positive", object_type="string", valid_from=None
):
    item = {
        "subject": subject,
        "predicate": predicate,
        "object_type": object_type,
        "object_value": value,
        "polarity": polarity,
        "source_span": {"quote": quote},
    }
    if valid_from:
        item["valid_from"] = valid_from
    return item


def seed_job(
    session,
    *,
    source_id="m1",
    content=SOURCE,
    tenant="t1",
    user="u1",
    generation=1,
) -> str:
    job = MemoryClaimExtractionJob(
        tenant_id=tenant,
        user_id=user,
        workspace_id=None,
        agent_id=None,
        memory_domain="simorgh",
        source_memory_id=source_id,
        source_kind="episodic",
        source_generation=generation,
        source_content_hash=source_content_hash(content),
        purpose="memory_claim_extraction",
        eligibility_policy_generation=1,
        schema_generation=1,
        idempotency_key=f"k-{source_id}-{generation}",
        state=JobState.QUEUED.value,
        max_attempts=3,
    )
    session.add(job)
    session.commit()
    return job.job_id
