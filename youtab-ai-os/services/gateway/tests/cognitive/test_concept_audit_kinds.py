"""Phase 6.3.1 — registration tests for 5 new Human Concept Understanding audit kinds."""

from __future__ import annotations

import pytest

from app.admin.safety_controls import audit_kinds


_NEW_CONCEPT_AUDIT_KINDS: tuple[tuple[str, str], ...] = (
    ("COGNITIVE_CONCEPT_GOAL_DECLARED", "cognitive_concept_goal_declared"),
    (
        "COGNITIVE_CONCEPT_GOAL_STATUS_CHANGED",
        "cognitive_concept_goal_status_changed",
    ),
    (
        "COGNITIVE_CONCEPT_INTENT_SIGNAL_DETECTED",
        "cognitive_concept_intent_signal_detected",
    ),
    (
        "COGNITIVE_CONCEPT_STRESS_SIGNAL_DETECTED",
        "cognitive_concept_stress_signal_detected",
    ),
    (
        "COGNITIVE_CONCEPT_TRUST_SCORE_UPDATED",
        "cognitive_concept_trust_score_updated",
    ),
)


@pytest.mark.parametrize("symbol, literal", _NEW_CONCEPT_AUDIT_KINDS)
def test_new_concept_audit_kind_registered(symbol: str, literal: str) -> None:
    assert hasattr(audit_kinds, symbol), f"missing audit-kind symbol: {symbol}"
    assert getattr(audit_kinds, symbol) == literal


def test_all_concept_audit_kinds_prefixed_cognitive_concept() -> None:
    """Every audit-kind whose Python symbol starts with
    COGNITIVE_CONCEPT_ SHALL have a literal value prefixed with
    cognitive_concept_."""
    for name in dir(audit_kinds):
        if not name.startswith("COGNITIVE_CONCEPT_"):
            continue
        value = getattr(audit_kinds, name)
        if not isinstance(value, str):
            continue
        assert value.startswith(
            "cognitive_concept_"
        ), f"audit-kind {name!r} = {value!r} violates cognitive_concept_ prefix"


def test_concept_audit_surface_size_is_five() -> None:
    """Phase 6.3 concept-audit surface stabilises at exactly 5
    audit kinds. Future expansion requires a paired
    PHASE_06_3_DESIGN.md update."""
    count = sum(
        1
        for name in dir(audit_kinds)
        if name.startswith("COGNITIVE_CONCEPT_") and isinstance(getattr(audit_kinds, name), str)
    )
    assert count == 5
