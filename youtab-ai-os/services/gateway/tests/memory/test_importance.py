"""Unit tests for the heuristic importance scorer."""

from __future__ import annotations

from app.memory.authority import (
    MemoryConsentBasis,
    MemoryOperation,
    MemoryPurpose,
    MemoryRetentionClass,
    personal_write_authority,
)
from app.memory.importance import HeuristicImportanceScorer
from app.memory.types import MemoryEvent, MemoryKind, MemoryScope


def _event(content: str, kind: MemoryKind = MemoryKind.EPISODIC, **kwargs) -> MemoryEvent:
    return MemoryEvent(
        scope=MemoryScope(tenant_id="t", user_id="u"),
        authority=personal_write_authority(
            tenant_id="t",
            user_id="u",
            agent_id=None,
            operation=MemoryOperation.WRITE,
            purpose=MemoryPurpose.CONSOLIDATION,
            consent_basis=MemoryConsentBasis.GOVERNED_MAINTENANCE,
            retention_class=MemoryRetentionClass.SOURCE_BOUNDED,
            source_surface="importance-test",
            correlation_id="importance-test",
        ),
        kind=kind,
        content=content,
        **kwargs,
    )


def test_importance_within_unit_interval():
    s = HeuristicImportanceScorer()
    score = s.score(_event("hi"))
    assert 0.0 <= score <= 1.0


def test_explicit_hint_wins():
    s = HeuristicImportanceScorer()
    score = s.score(_event("nothing important", importance_hint=0.95))
    assert score == 0.95


def test_user_assertion_scores_higher_than_filler():
    s = HeuristicImportanceScorer()
    filler = s.score(_event("ok"))
    fact = s.score(_event("My name is Eiman and I live in Amsterdam.", tags=["fact"]))
    assert fact > filler


def test_reflection_kind_baseline_is_higher_than_episodic():
    s = HeuristicImportanceScorer()
    ep = s.score(_event("a typical chat turn", kind=MemoryKind.EPISODIC))
    rf = s.score(_event("a typical chat turn", kind=MemoryKind.REFLECTIVE))
    assert rf > ep
