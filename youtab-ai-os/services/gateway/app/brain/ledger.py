"""Cognitive Ledger — the read/projection contract over the Brain journal.

This is the first Simorgh **V2** vertical slice (Cognitive Fabric primitive #1,
[SIMORGH_ROADMAP.md §6]). Per the Phase-0 disposition map it is
``EXTEND_EXISTING``: the Cognitive Ledger *is* the Brain journal grown up, not a
second store. This module adds a **read side** only — a typed, deterministic,
replayable projection over the append-only rows that
:mod:`app.brain.journal` already writes (``brain_run`` + ``brain_trace_event``).

It deliberately does **not**:

* touch the write path, ``runner.py`` or any V1 contract (V1 is frozen —
  ``docs/architecture/simorgh/V1_FREEZE.md``);
* introduce a second truth, a new table, or a migration;
* mutate anything — every function here is a pure read.

Scope of the integrity guarantee — read this before trusting it
---------------------------------------------------------------
This slice proves **structural** integrity only (:class:`StructuralIntegrity`):
contiguous indices, terminal-event uniqueness, terminal-is-last,
outcome/terminal agreement, and deterministic replay. It is **not** tamper
evidence: it cannot detect that a previously persisted event's *content* was
edited in place while its ``step_index`` was preserved. Proving historical
immutability needs a cryptographic hash chain, which must be created at *write*
time (canonical versioned serialization, prev-hash + event-hash chain, a trusted
root, DB constraints, migration/backfill and update/delete protection). That is
the **next authorized write-side slice**, not this read-only one — a hash
computed only during reads would prove nothing about the past. The negative test
``test_content_mutation_is_not_structurally_detectable`` records this boundary
explicitly.

What this slice does provide, and why it is the foundation the other V2
primitives project from:

1. **Deterministic replay.** :func:`replay` folds the ordered events into a
   :class:`LedgerProjection` value with no wall-clock content, so replaying the
   same committed events always yields an equal projection. The Capability
   Graph (scores), Context Compiler (include/exclude trace) and Verifier Mesh
   (recorded evidence) all need a stable, replayable projection to build on.
2. **Structural integrity, derived independently of the DB triggers.** The
   journal's triggers already refuse a second terminal event or a write after
   closure; :class:`StructuralIntegrity` re-checks those *structural* invariants
   from the data itself, so a projection's shape can be trusted even against
   historical rows or a backend whose triggers are absent.
3. **Fail-closed tenant scoping at query time.** :func:`project_run_scoped`
   filters ``brain_run`` by ``brain_run_id`` *and* ``tenant_id`` *and*
   ``user_id`` in the ownership query, and returns ``None`` **without loading
   any trace events** when nothing matches — so an unauthorized or mistyped id
   never causes another principal's payload to be read (ND-09).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from app.brain.contracts import BrainTrace, BrainTraceEvent
from app.brain.journal import STEP_RUN_CLOSED, load_trace
from app.db.brain_models import BrainRun
from app.db.database import SessionLocal
from sqlalchemy import select

#: The single terminal step in the journal's closed vocabulary. A run is
#: "terminal" exactly when this event is on record.
TERMINAL_STEP = STEP_RUN_CLOSED


@dataclass(frozen=True)
class StructuralIntegrity:
    """The **structural** append-only invariants, derived from the event stream.

    Every field is a *shape* property the journal's write path and DB triggers
    already enforce; re-deriving them here means a :class:`LedgerProjection`'s
    structure can be trusted without trusting the backend that produced it.

    This is explicitly **not** tamper evidence: it says nothing about whether a
    persisted event's content was later edited in place with its index kept —
    detecting that requires a write-time hash chain (see the module docstring).
    """

    #: Step indices are exactly ``0, 1, ..., n-1`` with no gap or duplicate.
    contiguous_from_zero: bool
    #: At most one terminal (``run_closed``) event exists.
    single_terminal: bool
    #: When a terminal event exists it is the highest-indexed event, i.e. no
    #: ordinary step was appended after closure.
    terminal_is_last: bool
    #: The presence of a terminal event agrees with the run row's ``outcome``
    #: being set (a closed run has an outcome; an open one does not).
    terminal_agrees_with_outcome: bool

    @property
    def ok(self) -> bool:
        """True only when every *structural* invariant holds."""

        return (
            self.contiguous_from_zero
            and self.single_terminal
            and self.terminal_is_last
            and self.terminal_agrees_with_outcome
        )


@dataclass(frozen=True)
class LedgerProjection:
    """A deterministic, replayable projection of one cognitive run.

    Equality is by content and carries **no wall-clock value**, so two replays
    of the same committed events compare equal. This is what makes the ledger a
    stable substrate for the downstream V2 primitives.
    """

    brain_run_id: str
    #: Scope carried through for the caller's isolation checks. Never widened
    #: here — the projection reports the run's own scope, it does not authorize.
    tenant_id: str | None
    user_id: str | None
    surface: str | None
    #: The run row's terminal outcome, or ``None`` for an open/interrupted run.
    outcome: str | None
    event_count: int
    first_index: int | None
    last_index: int | None
    #: The ordered step names — the replayable spine of the turn.
    steps: tuple[str, ...]
    #: Per-kind projection: how many of each step kind occurred.
    step_counts: Mapping[str, int]
    is_terminal: bool
    #: Structural integrity only — see :class:`StructuralIntegrity`. Not tamper
    #: evidence.
    structural_integrity: StructuralIntegrity


def _structural_integrity(
    events: Sequence[BrainTraceEvent],
    *,
    outcome: str | None,
) -> StructuralIntegrity:
    """Derive the structural append-only invariants from ordered events."""

    indices = [e.step_index for e in events]
    contiguous = indices == list(range(len(indices)))

    terminal_positions = [i for i, e in enumerate(events) if e.step == TERMINAL_STEP]
    single_terminal = len(terminal_positions) <= 1
    # A terminal event, if present, must be the last event in index order.
    terminal_is_last = (not terminal_positions) or (
        single_terminal and terminal_positions[0] == len(events) - 1
    )
    has_terminal = bool(terminal_positions)
    terminal_agrees = has_terminal == (outcome is not None)

    return StructuralIntegrity(
        contiguous_from_zero=contiguous,
        single_terminal=single_terminal,
        terminal_is_last=terminal_is_last,
        terminal_agrees_with_outcome=terminal_agrees,
    )


def replay(
    events: Sequence[BrainTraceEvent],
    *,
    brain_run_id: str,
    tenant_id: str | None = None,
    user_id: str | None = None,
    surface: str | None = None,
    outcome: str | None = None,
) -> LedgerProjection:
    """Fold ordered events into a :class:`LedgerProjection`. Pure and total.

    The events must already be in ``step_index`` order (as
    :func:`app.brain.journal.load_trace` returns them). Folding is
    order-preserving and clock-free, so the same input always yields an equal
    projection — the determinism the downstream primitives rely on.
    """

    ordered = tuple(events)
    steps = tuple(e.step for e in ordered)
    step_counts = dict(Counter(steps))
    is_terminal = TERMINAL_STEP in steps

    return LedgerProjection(
        brain_run_id=brain_run_id,
        tenant_id=tenant_id,
        user_id=user_id,
        surface=surface,
        outcome=outcome,
        event_count=len(ordered),
        first_index=ordered[0].step_index if ordered else None,
        last_index=ordered[-1].step_index if ordered else None,
        steps=steps,
        step_counts=step_counts,
        is_terminal=is_terminal,
        structural_integrity=_structural_integrity(ordered, outcome=outcome),
    )


def _load_run_scope(
    brain_run_id: str,
    *,
    session_factory,
    tenant_id: str | None = None,
    user_id: str | None = None,
) -> tuple[str, str, str, str | None] | None:
    """Read a run row's scope + outcome under an optional ownership filter.

    When ``tenant_id`` / ``user_id`` are given they become part of the ``WHERE``
    clause, so a row that exists but belongs to another principal simply does
    not match and the function returns ``None`` — the isolation decision is made
    by the database, not by post-filtering a wider read. Returns ``None`` for a
    non-existent run too; it never fabricates a row.
    """

    with session_factory() as db:
        stmt = select(
            BrainRun.tenant_id,
            BrainRun.user_id,
            BrainRun.surface,
            BrainRun.outcome,
        ).where(BrainRun.brain_run_id == brain_run_id)
        if tenant_id is not None:
            stmt = stmt.where(BrainRun.tenant_id == tenant_id)
        if user_id is not None:
            stmt = stmt.where(BrainRun.user_id == user_id)
        row = db.execute(stmt).one_or_none()
        # Materialise the columns while the session is still open. The Row is a
        # scalar tuple (not an ORM instance), so it would survive the close, but
        # the read stays inside the owning block so the value never depends on a
        # detached object.
        if row is None:
            return None
        return (row.tenant_id, row.user_id, row.surface, row.outcome)


def project_run(brain_run_id: str, *, session_factory=SessionLocal) -> LedgerProjection | None:
    """Project a persisted run by id, or ``None`` when the run does not exist.

    Unscoped: it does not enforce ownership and is for **trusted** internal
    callers only (e.g. an operator/reaper reading any run). External, per-user
    reads must go through :func:`project_run_scoped`, which filters at query
    time. Reads the run row (scope + terminal outcome) and its append-only
    trace, then folds them with :func:`replay`. Read-only; issues no writes.
    """

    scope = _load_run_scope(brain_run_id, session_factory=session_factory)
    if scope is None:
        return None
    tenant_id, user_id, surface, outcome = scope
    trace: BrainTrace = load_trace(brain_run_id, session_factory=session_factory)
    return replay(
        trace.events,
        brain_run_id=brain_run_id,
        tenant_id=tenant_id,
        user_id=user_id,
        surface=surface,
        outcome=outcome,
    )


def project_run_scoped(
    brain_run_id: str,
    *,
    tenant_id: str,
    user_id: str,
    session_factory=SessionLocal,
) -> LedgerProjection | None:
    """Project a run only when it belongs to ``(tenant_id, user_id)``.

    Fail-closed tenant isolation (ND-09) enforced **at query time**: the
    ownership check is a ``WHERE brain_run_id = … AND tenant_id = … AND
    user_id = …`` on ``brain_run``. If no scoped row matches — another tenant,
    another user, an unknown or malformed id — this returns ``None`` and
    **never loads a single trace event**, so no unauthorized payload is read or
    materialised. Only after the ownership query succeeds is the trace loaded.
    """

    scope = _load_run_scope(
        brain_run_id,
        session_factory=session_factory,
        tenant_id=tenant_id,
        user_id=user_id,
    )
    if scope is None:
        # Ownership not proven: do not touch the trace at all.
        return None
    owner_tenant, owner_user, surface, outcome = scope
    trace: BrainTrace = load_trace(brain_run_id, session_factory=session_factory)
    return replay(
        trace.events,
        brain_run_id=brain_run_id,
        tenant_id=owner_tenant,
        user_id=owner_user,
        surface=surface,
        outcome=outcome,
    )


__all__ = [
    "TERMINAL_STEP",
    "LedgerProjection",
    "StructuralIntegrity",
    "project_run",
    "project_run_scoped",
    "replay",
]
