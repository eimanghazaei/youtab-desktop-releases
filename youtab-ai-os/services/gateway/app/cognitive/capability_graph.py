"""Capability graph — declarative dependency graph + invariant check at
module load time.

This module:

1. Declares the 13-sibling manifest of the cognitive substrate (Phase 6.0
   design doc §3 + addendum 6.0.0.2).
2. Validates the manifest is internally consistent: every declared
   dependency resolves to a registered sibling, no cycles exist, the six
   load-bearing siblings are present, and the total count is 13.
3. Emits the ``cognitive_capability_graph_invariant_failed`` audit kind
   on any violation (with graceful degradation when the DB is unavailable
   at import time).
4. Runs the invariant check at module import time so the CI smoke gate
   ``python -c "import app.cognitive"`` fails noisily on any breach.

Anti-shrink invariant: this manifest IS the load-bearing structure of
the platform's cognitive layer. Modifying it requires a corresponding
update to ``docs/progress/PHASE_06_0_DESIGN.md`` §3 + §4 and a ROADMAP
scope-amendment row if the change reduces scope. CI grep merge-blocks
guard against silent modifications.
"""
from __future__ import annotations

import json
import logging

from app.cognitive.protocols.errors import CognitiveError
from app.cognitive.protocols.tenant_scope import CognitiveCapability


log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------


class CapabilityGraphInvariantFailed(CognitiveError):
    """Raised at module import time when the manifest fails validation.

    The error carries ``reason`` (which invariant was breached) and
    ``offending_node`` (the sibling name implicated, if applicable).
    """

    error_code: str = "cognitive_capability_graph_invariant_failed"
    http_status: int | None = 500

    def __init__(self, reason: str, offending_node: str | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.offending_node = offending_node


# ---------------------------------------------------------------------------
# Sibling manifest entry (DIFFERENT from CognitiveCapability — that is the
# cross-sibling tag; this is the manifest row with dependency metadata).
# ---------------------------------------------------------------------------


class CognitiveSibling:
    """One row in the 13-sibling manifest.

    Plain class (not a dataclass) so the manifest can hold simple Python
    objects without pulling in Pydantic at import time — capability_graph
    runs during ``app.cognitive`` import, which the CI smoke gate
    exercises in a minimal environment.
    """

    __slots__ = ("name", "version", "load_bearing", "depends_on", "wired_by_phase", "notes")

    def __init__(
        self,
        name: str,
        *,
        load_bearing: bool = False,
        depends_on: tuple[str, ...] = (),
        wired_by_phase: str = "",
        notes: str = "",
        version: str = "0.1.0",
    ) -> None:
        self.name = name
        self.version = version
        self.load_bearing = load_bearing
        self.depends_on = depends_on
        self.wired_by_phase = wired_by_phase
        self.notes = notes

    def to_capability(self) -> CognitiveCapability:
        """Project to the cross-sibling ``CognitiveCapability`` tag."""
        return CognitiveCapability(
            name=self.name,
            version=self.version,
            load_bearing=self.load_bearing,
        )


# ---------------------------------------------------------------------------
# THE 13-SIBLING MANIFEST.
# ---------------------------------------------------------------------------
# Layer 0 — no internal cognitive deps (base substrate adapters).
# Layer 1 — depend on layer 0.
# Layer 2 — depend on layers 0 + 1.
# Layer 3 — depend on everything (the cognitive loop is the apex).
#
# Six are load-bearing per the Amendment §A-§F lock:
#   code, model_router, learning, semantic_build_graph,
#   architecture_intent, constraint_aware_execution.
# ---------------------------------------------------------------------------


SIBLINGS: dict[str, CognitiveSibling] = {
    # ---- Layer 0 — no internal cognitive deps. ----
    "memory": CognitiveSibling(
        name="memory",
        wired_by_phase="6.1, 7.M",
        notes="Adapter over the existing MemoryBus. Delegates basic read/write.",
    ),
    "timeline": CognitiveSibling(
        name="timeline",
        wired_by_phase="6.2",
    ),
    "concepts": CognitiveSibling(
        name="concepts",
        wired_by_phase="6.3",
    ),
    "code": CognitiveSibling(
        name="code",
        load_bearing=True,
        wired_by_phase="6.1, 6.5, 7.6",
        notes="Amendment §A. General SE first; PLC as specialized extension layer.",
    ),
    "model_router": CognitiveSibling(
        name="model_router",
        load_bearing=True,
        wired_by_phase="6.8, 7.R, 9",
        notes="Amendment §B. Sovereignty-aware; local-first; 5-tuple routing.",
    ),
    "learning": CognitiveSibling(
        name="learning",
        load_bearing=True,
        depends_on=("reflection",),
        wired_by_phase="6.4, 6.7, 6.8, 7.6, 8, 9",
        notes=(
            "Amendment §C. 7-plane substrate; tenant-isolated learning boundary. "
            "depends_on=(reflection,) added at Commit 6.0.2 per addendum 6.0.1.1 "
            "Option A — ReflectionRow is owned by cognitive/reflection/."
        ),
    ),

    # ---- Layer 1 — depend on layer 0. ----
    "reflection": CognitiveSibling(
        name="reflection",
        depends_on=("memory",),
        wired_by_phase="6.4, 6.5",
        notes="Delegates to MemoryBus.reflect / recall(REFLECTIVE).",
    ),
    "semantic_build_graph": CognitiveSibling(
        name="semantic_build_graph",
        load_bearing=True,
        depends_on=("code",),
        wired_by_phase="6.7, 6.8, 7.6",
        notes="Amendment §D. Repository-wide semantic dependency graph.",
    ),

    # ---- Layer 2 — depend on layers 0 + 1. ----
    "architecture_intent": CognitiveSibling(
        name="architecture_intent",
        load_bearing=True,
        depends_on=("code", "semantic_build_graph"),
        wired_by_phase="6.4, 6.5, 6.7, 7.6",
        notes="Amendment §E. Machine-readable architectural intent registry.",
    ),
    "constraint_aware_execution": CognitiveSibling(
        name="constraint_aware_execution",
        load_bearing=True,
        depends_on=("architecture_intent",),
        wired_by_phase="6.4, 6.5, 6.7, 6.8, 7.6",
        notes="Amendment §F. Cross-cutting constraint envelopes for execution.",
    ),
    "planning": CognitiveSibling(
        name="planning",
        depends_on=("constraint_aware_execution", "architecture_intent"),
        wired_by_phase="6.4, 6.5, 6.7",
    ),
    "agents": CognitiveSibling(
        name="agents",
        depends_on=("code", "constraint_aware_execution", "learning"),
        wired_by_phase="6.5, 6.6",
        notes="Role contracts. Existing app/agents/registry.py stays canonical.",
    ),

    # ---- Layer 3 — the apex. ----
    "loop": CognitiveSibling(
        name="loop",
        depends_on=(
            "memory",
            "reflection",
            "planning",
            "agents",
            "model_router",
            "learning",
            "semantic_build_graph",
            "architecture_intent",
            "constraint_aware_execution",
        ),
        wired_by_phase="6.4",
        notes="9-step cognitive loop. Top of the dependency graph.",
    ),
}


# ---------------------------------------------------------------------------
# Invariants.
# ---------------------------------------------------------------------------


_EXPECTED_LOAD_BEARING: frozenset[str] = frozenset(
    {
        "code",
        "model_router",
        "learning",
        "semantic_build_graph",
        "architecture_intent",
        "constraint_aware_execution",
    }
)


_EXPECTED_TOTAL: int = 13


def _detect_cycles() -> list[list[str]]:
    """Tarjan's strongly-connected-components algorithm.

    Returns any SCC of size > 1 (a real cycle). Self-loops are detected
    separately by the dependency-resolution check.
    """
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    cycles: list[list[str]] = []
    counter = [0]

    def strongconnect(v: str) -> None:
        indices[v] = counter[0]
        lowlink[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        on_stack.add(v)
        for w in SIBLINGS[v].depends_on:
            if w not in SIBLINGS:
                # Missing dependency — surfaced by the resolution check,
                # not the cycle check.
                continue
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            scc: list[str] = []
            while True:
                w = stack.pop()
                on_stack.discard(w)
                scc.append(w)
                if w == v:
                    break
            if len(scc) > 1:
                cycles.append(list(reversed(scc)))

    for v in SIBLINGS:
        if v not in indices:
            strongconnect(v)

    return cycles


def _check_invariants() -> None:
    """Run all four invariants. Raises on the first failure.

    Order matters: count check fails fast on bulk corruption; dependency
    resolution before cycle detection because cycles assume nodes exist;
    load-bearing check last because it is the most narrowly-scoped.
    """
    # Invariant 1: exactly 13 siblings.
    if len(SIBLINGS) != _EXPECTED_TOTAL:
        _emit_audit(
            "sibling_count_mismatch",
            f"got {len(SIBLINGS)} siblings; expected {_EXPECTED_TOTAL} per addendum 6.0.0.2",
        )
        raise CapabilityGraphInvariantFailed(
            f"sibling count mismatch: got {len(SIBLINGS)}, expected {_EXPECTED_TOTAL}",
        )

    # Invariant 2: every declared dependency resolves AND no self-loop.
    for name, sibling in SIBLINGS.items():
        for dep in sibling.depends_on:
            if dep == name:
                _emit_audit("self_loop", name)
                raise CapabilityGraphInvariantFailed(
                    f"sibling '{name}' declares itself as a dependency (self-loop)",
                    offending_node=name,
                )
            if dep not in SIBLINGS:
                _emit_audit("missing_dependency", f"{name} -> {dep}")
                raise CapabilityGraphInvariantFailed(
                    f"sibling '{name}' depends on '{dep}' which is not registered",
                    offending_node=name,
                )

    # Invariant 3: no cycles.
    cycles = _detect_cycles()
    if cycles:
        cycle_repr = "; ".join(" -> ".join(c) for c in cycles)
        _emit_audit("cycle_detected", cycle_repr)
        raise CapabilityGraphInvariantFailed(
            f"capability graph contains cycle(s): {cycle_repr}",
            offending_node=cycles[0][0],
        )

    # Invariant 4: load-bearing siblings match the Amendment §A-§F lock.
    actual_lb = frozenset(name for name, s in SIBLINGS.items() if s.load_bearing)
    if actual_lb != _EXPECTED_LOAD_BEARING:
        missing = sorted(_EXPECTED_LOAD_BEARING - actual_lb)
        extra = sorted(actual_lb - _EXPECTED_LOAD_BEARING)
        detail = f"missing={missing} extra={extra}"
        _emit_audit("load_bearing_mismatch", detail)
        raise CapabilityGraphInvariantFailed(
            f"load-bearing sibling set mismatch ({detail})",
        )


def _emit_audit(reason: str, detail: str) -> None:
    """Emit the audit row + log line on invariant failure.

    Audit emission is best-effort: the invariant check runs at import
    time and may execute before the DB layer is fully initialised (the
    CI smoke gate ``python -c "import app.cognitive"`` runs against an
    empty environment with no DB available). On DB-side failure the
    function logs at CRITICAL level so the failure is still surfaced.
    """
    payload = {"reason": reason, "detail": detail}
    try:
        from app.admin.safety_controls.audit_kinds import (
            COGNITIVE_CAPABILITY_GRAPH_INVARIANT_FAILED,
        )
        from app.db.database import SessionLocal
        from app.db.user_models import AuthAuditLog

        db = SessionLocal()
        try:
            db.add(
                AuthAuditLog(
                    org_id="_system_",
                    kind=COGNITIVE_CAPABILITY_GRAPH_INVARIANT_FAILED,
                    payload=json.dumps(payload),
                )
            )
            db.commit()
        finally:
            db.close()
    except Exception:  # pragma: no cover — best-effort audit
        pass
    log.critical(
        "cognitive_capability_graph_invariant_failed reason=%s detail=%s",
        reason,
        detail,
    )


# ---------------------------------------------------------------------------
# Public query API.
# ---------------------------------------------------------------------------


def get_topological_order() -> list[str]:
    """Return siblings in dependency order (deps before consumers).

    Useful for downstream phases that need to initialise siblings in a
    safe order (e.g. constructing a composite cognitive runtime).
    """
    visited: set[str] = set()
    order: list[str] = []

    def visit(name: str) -> None:
        if name in visited:
            return
        visited.add(name)
        for dep in SIBLINGS[name].depends_on:
            visit(dep)
        order.append(name)

    for name in SIBLINGS:
        visit(name)
    return order


def load_bearing_siblings() -> frozenset[str]:
    """Return the names of the load-bearing siblings.

    Stable across releases per the Amendment §A-§F lock. Removing or
    adding a load-bearing sibling requires a ROADMAP scope-amendment row.
    """
    return _EXPECTED_LOAD_BEARING


# ---------------------------------------------------------------------------
# Run the invariant check at import time. CI smoke gate consumes this.
# ---------------------------------------------------------------------------
_check_invariants()
