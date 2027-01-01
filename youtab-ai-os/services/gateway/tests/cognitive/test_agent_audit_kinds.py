"""Phase 6.5.1 — registration tests for 5 new agent audit kinds."""

from __future__ import annotations

import pytest

from app.admin.safety_controls import audit_kinds


_NEW_AGENT_AUDIT_KINDS: tuple[tuple[str, str], ...] = (
    ("COGNITIVE_ROLE_DECLARED", "cognitive_role_declared"),
    ("COGNITIVE_ROLE_AUTO_SEEDED", "cognitive_role_auto_seeded"),
    ("COGNITIVE_TOOL_REGISTERED", "cognitive_tool_registered"),
    (
        "COGNITIVE_ROLE_RESOLVED_FOR_ACTION",
        "cognitive_role_resolved_for_action",
    ),
    (
        "COGNITIVE_DECISION_PATTERN_FILTERED_BY_ROLE",
        "cognitive_decision_pattern_filtered_by_role",
    ),
)


@pytest.mark.parametrize("symbol, literal", _NEW_AGENT_AUDIT_KINDS)
def test_new_agent_audit_kind_registered(symbol: str, literal: str) -> None:
    assert hasattr(audit_kinds, symbol)
    assert getattr(audit_kinds, symbol) == literal


def test_all_role_audit_kinds_prefixed_cognitive_role_or_tool() -> None:
    """Every audit kind symbol from this commit starts with
    COGNITIVE_ROLE_ / COGNITIVE_TOOL_ / COGNITIVE_DECISION_PATTERN_."""
    expected_prefixes = (
        "COGNITIVE_ROLE_",
        "COGNITIVE_TOOL_",
        "COGNITIVE_DECISION_PATTERN_",
    )
    for symbol, _literal in _NEW_AGENT_AUDIT_KINDS:
        assert symbol.startswith(expected_prefixes), f"unexpected prefix: {symbol}"
