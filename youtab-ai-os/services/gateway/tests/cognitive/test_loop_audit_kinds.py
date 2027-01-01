"""Phase 6.4.1 — registration + naming-pattern tests for the 4 new
cognitive-loop audit kinds.

The 5th cognitive-loop audit kind (``cognitive_loop_step_emitted``)
was reserved in Phase 6.0.9 and is asserted alongside the 4 new ones
to document the full audit-kind surface.
"""

from __future__ import annotations

import pytest
from app.admin.safety_controls import audit_kinds

# ---------------------------------------------------------------------------
# 4 new audit kinds (this commit) — symbol + literal mapping.
# ---------------------------------------------------------------------------


_NEW_LOOP_AUDIT_KINDS: tuple[tuple[str, str], ...] = (
    ("COGNITIVE_LOOP_ITERATION_STARTED", "cognitive_loop_iteration_started"),
    ("COGNITIVE_LOOP_ITERATION_COMPLETED", "cognitive_loop_iteration_completed"),
    ("COGNITIVE_LOOP_ITERATION_ESCALATED", "cognitive_loop_iteration_escalated"),
    ("COGNITIVE_LOOP_ITERATION_STALLED", "cognitive_loop_iteration_stalled"),
)


@pytest.mark.parametrize("symbol, literal", _NEW_LOOP_AUDIT_KINDS)
def test_new_loop_audit_kind_registered(symbol: str, literal: str) -> None:
    assert hasattr(audit_kinds, symbol), f"missing audit-kind symbol: {symbol}"
    assert getattr(audit_kinds, symbol) == literal


# ---------------------------------------------------------------------------
# Pre-existing cognitive-loop audit kind from Phase 6.0.9.
# ---------------------------------------------------------------------------


def test_phase_6_0_9_step_emitted_audit_kind_still_present() -> None:
    """The Phase 6.0.9 reservation must remain — composes with the
    4 iteration-level kinds and the WP-11 CONTINUED kind for the 6-kind
    cognitive-loop audit-surface (per PHASE_06_4_DESIGN.md §6)."""
    assert audit_kinds.COGNITIVE_LOOP_STEP_EMITTED == "cognitive_loop_step_emitted"


def test_wp11_iteration_continued_audit_kind_registered() -> None:
    """WP-11 adds the governed VERIFY→CONTINUE audit kind: a proposed COMPLETE
    that VERIFY downgrades to CONTINUE is an observable, append-only event carrying
    the resumable checkpoint id + bound verdict identity."""
    assert audit_kinds.COGNITIVE_LOOP_ITERATION_CONTINUED == "cognitive_loop_iteration_continued"


# ---------------------------------------------------------------------------
# Naming-pattern invariant.
# ---------------------------------------------------------------------------


def test_all_loop_audit_kinds_prefixed_cognitive_loop() -> None:
    """Every audit-kind whose Python symbol starts with
    ``COGNITIVE_LOOP_`` SHALL have a literal value prefixed with
    ``cognitive_loop_`` — enforces the audit-row naming discipline."""
    for name in dir(audit_kinds):
        if not name.startswith("COGNITIVE_LOOP_"):
            continue
        value = getattr(audit_kinds, name)
        if not isinstance(value, str):
            continue
        assert value.startswith(
            "cognitive_loop_"
        ), f"audit-kind {name!r} = {value!r} violates cognitive_loop_ prefix"


def test_loop_audit_kind_surface_size_is_six() -> None:
    """The cognitive-loop audit-kind surface is exactly 6: 4 iteration-level
    (started/completed/escalated/stalled) + 1 step-level (step_emitted, Phase
    6.0.9) + the WP-11 governed VERIFY→CONTINUE kind (iteration_continued).
    Future expansion requires a paired PHASE_06_4_DESIGN.md update."""
    count = sum(
        1
        for name in dir(audit_kinds)
        if name.startswith("COGNITIVE_LOOP_") and isinstance(getattr(audit_kinds, name), str)
    )
    assert count == 6
