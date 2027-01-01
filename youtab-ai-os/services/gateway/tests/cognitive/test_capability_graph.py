"""Property tests for the capability graph invariant check.

The invariant runs at module import time in production. These tests
mutate a copy of the manifest to exercise the four invariants
independently:

1. Exactly 13 siblings.
2. Every declared dependency resolves to a registered sibling
   (and no self-loops).
3. No cycles.
4. Load-bearing siblings match the Amendment §A-§F lock.
"""

from __future__ import annotations

import importlib
from copy import deepcopy

import pytest

from app.cognitive import capability_graph as cg
from app.cognitive.capability_graph import (
    CapabilityGraphInvariantFailed,
    CognitiveSibling,
    SIBLINGS,
    _EXPECTED_LOAD_BEARING,
    _EXPECTED_TOTAL,
    _check_invariants,
    _detect_cycles,
    get_topological_order,
    load_bearing_siblings,
)


# ---------------------------------------------------------------------------
# Helpers — mutate a snapshot of SIBLINGS, run the check, restore.
# ---------------------------------------------------------------------------


@pytest.fixture
def manifest_snapshot():
    """Snapshot SIBLINGS, yield it, restore on teardown."""
    original = dict(SIBLINGS)
    original_attrs = {name: (sib.depends_on, sib.load_bearing) for name, sib in SIBLINGS.items()}
    yield SIBLINGS
    SIBLINGS.clear()
    SIBLINGS.update(original)
    for name, (deps, lb) in original_attrs.items():
        SIBLINGS[name].depends_on = deps
        SIBLINGS[name].load_bearing = lb


# ---------------------------------------------------------------------------
# Positive: the production manifest passes.
# ---------------------------------------------------------------------------


def test_production_manifest_passes_invariants() -> None:
    """The shipped manifest must pass _check_invariants — same check the
    CI smoke gate runs."""
    _check_invariants()  # raises on failure


def test_thirteen_siblings_registered() -> None:
    assert len(SIBLINGS) == 13
    assert _EXPECTED_TOTAL == 13


def test_six_load_bearing_siblings() -> None:
    lb = load_bearing_siblings()
    assert len(lb) == 6
    assert lb == _EXPECTED_LOAD_BEARING


def test_topological_order_is_consistent() -> None:
    """Every dependency appears before its consumer in the topo order."""
    order = get_topological_order()
    positions = {name: i for i, name in enumerate(order)}
    for name, sib in SIBLINGS.items():
        for dep in sib.depends_on:
            assert positions[dep] < positions[name], (
                f"topological order violation: {dep} (pos {positions[dep]}) "
                f"appears after {name} (pos {positions[name]})"
            )


def test_loop_is_apex() -> None:
    """The cognitive loop sits at the top of the dependency graph."""
    order = get_topological_order()
    assert order[-1] == "loop"


# ---------------------------------------------------------------------------
# Invariant 1: exactly 13 siblings.
# ---------------------------------------------------------------------------


def test_count_mismatch_raises(manifest_snapshot) -> None:
    SIBLINGS["extra_sibling"] = CognitiveSibling(name="extra_sibling")
    with pytest.raises(CapabilityGraphInvariantFailed) as exc:
        _check_invariants()
    assert "count mismatch" in exc.value.reason
    assert exc.value.error_code == "cognitive_capability_graph_invariant_failed"


def test_count_too_few_raises(manifest_snapshot) -> None:
    del SIBLINGS["loop"]
    with pytest.raises(CapabilityGraphInvariantFailed) as exc:
        _check_invariants()
    assert "count mismatch" in exc.value.reason


# ---------------------------------------------------------------------------
# Invariant 2: every declared dep resolves, no self-loops.
# ---------------------------------------------------------------------------


def test_missing_dependency_raises(manifest_snapshot) -> None:
    SIBLINGS["loop"].depends_on = SIBLINGS["loop"].depends_on + ("nonexistent_sibling",)
    with pytest.raises(CapabilityGraphInvariantFailed) as exc:
        _check_invariants()
    assert "nonexistent_sibling" in exc.value.reason
    assert exc.value.offending_node == "loop"


def test_self_loop_raises(manifest_snapshot) -> None:
    SIBLINGS["code"].depends_on = ("code",)
    with pytest.raises(CapabilityGraphInvariantFailed) as exc:
        _check_invariants()
    assert "self-loop" in exc.value.reason.lower() or "self" in exc.value.reason.lower()
    assert exc.value.offending_node == "code"


# ---------------------------------------------------------------------------
# Invariant 3: no cycles.
# ---------------------------------------------------------------------------


def test_cycle_raises(manifest_snapshot) -> None:
    # Introduce: code -> loop, and loop already depends on code (transitively).
    SIBLINGS["code"].depends_on = ("loop",)
    with pytest.raises(CapabilityGraphInvariantFailed) as exc:
        _check_invariants()
    assert "cycle" in exc.value.reason.lower()


def test_two_node_cycle_detected(manifest_snapshot) -> None:
    # memory and timeline currently have no deps; force a cycle between them.
    SIBLINGS["memory"].depends_on = ("timeline",)
    SIBLINGS["timeline"].depends_on = ("memory",)
    cycles = _detect_cycles()
    assert any(set(c) == {"memory", "timeline"} for c in cycles)


def test_no_cycles_in_production_manifest() -> None:
    assert _detect_cycles() == []


# ---------------------------------------------------------------------------
# Invariant 4: load-bearing siblings match the Amendment §A-§F lock.
# ---------------------------------------------------------------------------


def test_load_bearing_mismatch_raises(manifest_snapshot) -> None:
    # Demote a load-bearing sibling.
    SIBLINGS["code"].load_bearing = False
    with pytest.raises(CapabilityGraphInvariantFailed) as exc:
        _check_invariants()
    assert "load-bearing" in exc.value.reason.lower()
    assert "missing" in exc.value.reason.lower()


def test_load_bearing_extra_raises(manifest_snapshot) -> None:
    # Promote a non-load-bearing sibling.
    SIBLINGS["memory"].load_bearing = True
    with pytest.raises(CapabilityGraphInvariantFailed) as exc:
        _check_invariants()
    assert "load-bearing" in exc.value.reason.lower()
    assert "extra" in exc.value.reason.lower()


# ---------------------------------------------------------------------------
# CognitiveSibling shape.
# ---------------------------------------------------------------------------


def test_cognitive_sibling_to_capability() -> None:
    """:meth:`CognitiveSibling.to_capability` returns a CognitiveCapability
    with the right shape."""
    sib = SIBLINGS["code"]
    cap = sib.to_capability()
    assert cap.name == "code"
    assert cap.load_bearing is True
    assert cap.version == sib.version


# ---------------------------------------------------------------------------
# Addendum 6.0.1.1 Option A — learning depends on reflection (because
# ReflectionRow is owned by cognitive/reflection/).
# ---------------------------------------------------------------------------


def test_learning_depends_on_reflection_per_addendum_6_0_1_1() -> None:
    """Per addendum 6.0.1.1 Option A (Commit 6.0.2), learning has a
    declared dep on reflection because ReflectionRow is owned by
    cognitive/reflection/."""
    assert "reflection" in SIBLINGS["learning"].depends_on


def test_topological_order_keeps_reflection_before_learning() -> None:
    order = get_topological_order()
    positions = {name: i for i, name in enumerate(order)}
    assert positions["reflection"] < positions["learning"]


def test_no_new_cycle_after_learning_reflection_edge() -> None:
    """Adding learning→reflection must not introduce a cycle.

    The full topological_order test above already asserts no cycle in
    the production manifest, but this is a focused regression check
    for the addendum 6.0.1.1 change.
    """
    assert _detect_cycles() == []
