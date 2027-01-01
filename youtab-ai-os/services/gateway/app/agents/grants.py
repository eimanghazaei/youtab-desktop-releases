"""Conserved grants for recursive Agent delegation (ADR-0045).

The defect this closes
----------------------
:mod:`app.agents.delegation` mints a child :class:`DelegationLease` by a purely
*stateless ceiling* check: ``child.max_cost_microunits <= parent.max_cost_microunits``
and the same for every other budget dimension.  Nothing subtracts a remainder,
nothing sums across siblings, and nothing debits the parent.  Two children can
therefore *each* carry a ceiling equal to the parent's, so ``sum(children)`` is
``2 x parent`` — a fresh full allowance per hop.  Depth was never what made
recursion dangerous; a fresh allowance per hop is.  A depth ceiling is the wrong
instrument entirely.

ADR-0029 states the invariant this module enforces, in its strongest form::

    sum(child.budget_allocations) <= parent.budget

Note what that constrains: the **sum across siblings**, not each child alone.  A
per-process tracker cannot enforce it — two siblings in two processes each stay
inside their own limit while jointly exceeding the parent's.  That is why the
counter has to be durable and linearizable rather than in-memory.

The run row is the ledger
-------------------------
No new table.  ``agent_goal_runs`` (WP-10 / ADR-0042) already carries, per run,
both halves of a ledger in three conserved dimensions:

- ``max_cost_microunits`` / ``max_input_tokens`` / ``max_output_tokens`` — the
  grant this run *holds*.
- ``cost_microunits`` / ``input_tokens`` / ``output_tokens`` — what has been
  *committed* against it (WP-10's own per-iteration reservations, plus the
  shares this run has carved out for its children).

A child reserves its share from its parent's row.  The recursion is uniform: a
child that delegates is itself a parent, and its own share is the grant its
children draw from.  Conservation is then inductive — at every node the database
enforces ``committed <= grant`` (WP-10's ``ck_agent_goal_run_counters`` check),
so a whole subtree can never spend more than the root grant, whatever its shape.

Units: everything here is integer.  WP-10 chose ``BigInteger`` microunits for
cost and ``BigInteger`` tokens, so there is no cents/float to lose precision on.
Registry cost budgets that are quoted in cents are reconciled to microunits by
the runtime's fixed ``* 10_000`` scale (see :func:`app.agents.delegation.derive_child_lease`),
an exact integer conversion; this module never sees cents.

Linearizable
------------
Every drawdown is a single conditional UPDATE::

    UPDATE agent_goal_runs
       SET cost_microunits = cost_microunits + :c, ...
     WHERE id = :ledger
       AND cost_microunits  + :c <= max_cost_microunits
       AND input_tokens     + :i <= max_input_tokens
       AND output_tokens    + :o <= max_output_tokens

The predicate is evaluated *by the database, under the row lock the UPDATE
itself takes*.  Under PostgreSQL READ COMMITTED a statement that blocks on a
concurrent writer re-evaluates its WHERE clause against the newly committed row
before proceeding, so a loser sees ``rowcount == 0`` rather than overwriting the
winner.  Nothing here reads a counter into Python and writes back a computed
total.  All three dimensions move in one statement, so a reservation is never
half-applied: a request that fits in tokens but not in cost commits neither.

Reserve, then settle
--------------------
:func:`reserve_child_share` commits a child's whole carved share up front, so a
sibling cannot spend what another sibling already holds — the reservation is
visible to every other process the moment it commits.  The child then works
against that share on *its own* row, and :func:`settle_child_grant` returns
whatever the child's subtree did not use once the child is terminal.

The failure mode this ordering buys: a child killed mid-run leaves its share
reserved on the parent.  That is deliberately the *conservative* direction — the
grant is over-charged relative to actual spend, never under — and it is why
settlement is exactly-once (a durable ``grant_settled`` flag flipped in the same
transaction as the release) and why the orphan reaper releases the share of a
child it declares dead.

What is *not* here
------------------
No depth ceiling, no width ceiling, no step/turn/iteration/retry/agent-count
ceiling under any name, and no enormous replacement constant standing in for
one.  The only quantity is the grant the user already authorized, conserved
rather than duplicated.  A delegation tree is finite because its resources are
finite — a reason that owes nothing to its shape.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from app.agents.goal_db_models import TERMINAL_GOAL_RUN_STATES, AgentGoalRun
from app.db.database import SessionLocal
from sqlalchemy import case, select
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)


class GrantExhaustedError(RuntimeError):
    """A drawdown was refused because the grant has nothing left to give.

    A *typed* refusal on purpose.  The alternatives a caller must never be
    offered are a silently truncated result or a fabricated success: both tell
    the parent that work happened when the authority to do it did not exist.
    The remaining balance travels with the error so a caller can tell a real
    refusal from a silent zero.
    """

    def __init__(
        self,
        message: str,
        *,
        ledger_run_id: str,
        requested: dict[str, int],
        remaining: dict[str, int],
    ) -> None:
        super().__init__(message)
        self.ledger_run_id = ledger_run_id
        self.requested = requested
        self.remaining = remaining


@dataclass(frozen=True)
class GrantState:
    """A snapshot of one ledger row.  Read-only; never used to compute a write."""

    ledger_run_id: str
    cost_grant_microunits: int
    cost_committed_microunits: int
    input_grant_tokens: int
    input_committed_tokens: int
    output_grant_tokens: int
    output_committed_tokens: int

    @property
    def cost_remaining_microunits(self) -> int:
        return max(0, self.cost_grant_microunits - self.cost_committed_microunits)

    @property
    def input_remaining_tokens(self) -> int:
        return max(0, self.input_grant_tokens - self.input_committed_tokens)

    @property
    def output_remaining_tokens(self) -> int:
        return max(0, self.output_grant_tokens - self.output_committed_tokens)

    @property
    def exhausted(self) -> bool:
        # A grant with no input or output token headroom cannot fund a child at
        # all: WP-10 requires ``max_input_tokens``/``max_output_tokens`` >= 1.
        return self.input_remaining_tokens <= 0 or self.output_remaining_tokens <= 0

    def remaining(self) -> dict[str, int]:
        return {
            "cost_microunits": self.cost_remaining_microunits,
            "input_tokens": self.input_remaining_tokens,
            "output_tokens": self.output_remaining_tokens,
        }


def _floor_at_zero(expression):
    """``max(expression, 0)`` as portable SQL.

    ``GREATEST`` is PostgreSQL-only; the unit suite runs on SQLite.  A CASE
    expression keeps the floor inside the same statement, so a release is not a
    read-modify-write in Python.
    """

    return case((expression < 0, 0), else_=expression)


def grant_state(
    ledger_run_id: str,
    *,
    tenant_id: str,
    user_id: str,
    session_factory=SessionLocal,
) -> GrantState | None:
    """What the database currently knows about a ledger.  ``None`` if no row.

    For observation only — reporting, refusal messages, and choosing a share
    *ceiling*.  The authority on whether a drawdown may happen is
    :func:`reserve_child_share`'s conditional UPDATE, never this read.
    """

    db: Session
    with session_factory() as db:
        row = db.scalar(
            select(AgentGoalRun).where(
                AgentGoalRun.id == ledger_run_id,
                AgentGoalRun.tenant_id == tenant_id,
                AgentGoalRun.user_id == user_id,
            )
        )
        if row is None:
            return None
        return GrantState(
            ledger_run_id=str(row.id),
            cost_grant_microunits=int(row.max_cost_microunits),
            cost_committed_microunits=int(row.cost_microunits or 0),
            input_grant_tokens=int(row.max_input_tokens),
            input_committed_tokens=int(row.input_tokens or 0),
            output_grant_tokens=int(row.max_output_tokens),
            output_committed_tokens=int(row.output_tokens or 0),
        )


def _reserve_into(
    db: Session,
    ledger_run_id: str,
    *,
    tenant_id: str,
    user_id: str,
    cost_microunits: int,
    input_tokens: int,
    output_tokens: int,
) -> bool:
    """The one linearizable drawdown, on a caller-owned transaction.

    Returns whether the reservation fit.  All three dimensions are fenced in the
    same statement, so a reservation can never be half-applied.  ``Query.update``
    is used rather than ``Session.execute(update(...))`` because it returns a
    typed ``int`` rowcount — the value this compare-and-commit turns on.  No
    commit here: the caller composes this with a child-row INSERT so the debit
    and the child are one atomic unit.
    """

    affected = (
        db.query(AgentGoalRun)
        .filter(
            AgentGoalRun.id == ledger_run_id,
            AgentGoalRun.tenant_id == tenant_id,
            AgentGoalRun.user_id == user_id,
            # Evaluated by the database under the row lock, against the newest
            # committed values.  This is the fence, not the read in grant_state().
            AgentGoalRun.cost_microunits + cost_microunits <= AgentGoalRun.max_cost_microunits,
            AgentGoalRun.input_tokens + input_tokens <= AgentGoalRun.max_input_tokens,
            AgentGoalRun.output_tokens + output_tokens <= AgentGoalRun.max_output_tokens,
        )
        .update(
            {
                "cost_microunits": AgentGoalRun.cost_microunits + cost_microunits,
                "input_tokens": AgentGoalRun.input_tokens + input_tokens,
                "output_tokens": AgentGoalRun.output_tokens + output_tokens,
            },
            synchronize_session=False,
        )
    )
    return affected == 1


def reserve_child_share(
    ledger_run_id: str,
    *,
    tenant_id: str,
    user_id: str,
    cost_microunits: int,
    input_tokens: int,
    output_tokens: int,
    session_factory=SessionLocal,
) -> bool:
    """Commit a child's carved share against its parent ledger.  True iff it fit.

    The public, self-contained form of :func:`_reserve_into`: opens a
    transaction, performs the one conditional UPDATE, commits.  A refused
    reservation (``False``) has changed nothing.
    """

    if cost_microunits < 0 or input_tokens < 0 or output_tokens < 0:
        raise ValueError("a reservation cannot be negative")
    if cost_microunits == 0 and input_tokens == 0 and output_tokens == 0:
        return True

    db: Session
    with session_factory() as db:
        won = _reserve_into(
            db,
            ledger_run_id,
            tenant_id=tenant_id,
            user_id=user_id,
            cost_microunits=cost_microunits,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        db.commit()
    return won


def _release_into(
    db: Session,
    ledger_run_id: str,
    *,
    tenant_id: str,
    user_id: str,
    cost_microunits: int,
    input_tokens: int,
    output_tokens: int,
) -> bool:
    """Return an unused share to a ledger, on a caller-owned transaction.

    Additive, never a clobber.  Floored at zero in SQL so a double release — a
    child settling and then the reaper releasing the same share — cannot drive a
    counter negative and hand out allowance that was never granted.
    """

    affected = (
        db.query(AgentGoalRun)
        .filter(
            AgentGoalRun.id == ledger_run_id,
            AgentGoalRun.tenant_id == tenant_id,
            AgentGoalRun.user_id == user_id,
        )
        .update(
            {
                "cost_microunits": _floor_at_zero(AgentGoalRun.cost_microunits - cost_microunits),
                "input_tokens": _floor_at_zero(AgentGoalRun.input_tokens - input_tokens),
                "output_tokens": _floor_at_zero(AgentGoalRun.output_tokens - output_tokens),
            },
            synchronize_session=False,
        )
    )
    return affected == 1


def release_child_share(
    ledger_run_id: str,
    *,
    tenant_id: str,
    user_id: str,
    cost_microunits: int,
    input_tokens: int,
    output_tokens: int,
    session_factory=SessionLocal,
) -> bool:
    """Return an unused share to the ledger.  Additive and unconditional."""

    if cost_microunits < 0 or input_tokens < 0 or output_tokens < 0:
        raise ValueError("a release cannot be negative")
    if cost_microunits == 0 and input_tokens == 0 and output_tokens == 0:
        return True

    db: Session
    with session_factory() as db:
        released = _release_into(
            db,
            ledger_run_id,
            tenant_id=tenant_id,
            user_id=user_id,
            cost_microunits=cost_microunits,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        db.commit()
    return released


def share_ceiling(
    ledger_run_id: str,
    *,
    tenant_id: str,
    user_id: str,
    requested_cost_microunits: int,
    requested_input_tokens: int,
    requested_output_tokens: int,
    session_factory=SessionLocal,
) -> tuple[int, int, int]:
    """The largest share a child may *ask* for: its request, capped by what is left.

    This is where "the child definition's numbers become a cap on the child's
    share, never a new grant" is implemented.  The returned triple is still only
    a proposal — :func:`reserve_child_share` decides, because the remainder can
    shrink between this read and that write.
    """

    state = grant_state(
        ledger_run_id, tenant_id=tenant_id, user_id=user_id, session_factory=session_factory
    )
    if state is None:
        return (0, 0, 0)
    return (
        min(int(requested_cost_microunits), state.cost_remaining_microunits),
        min(int(requested_input_tokens), state.input_remaining_tokens),
        min(int(requested_output_tokens), state.output_remaining_tokens),
    )


def settle_child_grant(
    child_run_id: str,
    *,
    tenant_id: str,
    user_id: str,
    session_factory=SessionLocal,
) -> bool:
    """Return a terminal child's unused carved share to its parent, exactly once.

    The linearization point is the ``grant_settled`` flag: the child row is taken
    ``FOR UPDATE``, and only the transaction that observes ``grant_settled ==
    False`` performs the release and flips it true, in one commit.  A second
    caller blocks on the lock, then sees the flag set and returns ``False`` —
    which is what makes a crash-then-reap sequence neither leak the share nor
    charge it twice.

    Idempotent and recoverable:

    - a **root** run (no parent) has nothing to settle → ``False``;
    - a **non-terminal** child's share is still live → ``False``;
    - an **already-settled** child → ``False``;
    - otherwise the unused remainder ``max_* - committed_*`` of the child's own
      row is released to the parent, and the child keeps whatever it (and its own
      subtree) actually spent charged against the parent.
    """

    db: Session
    with session_factory() as db:
        child = db.scalar(
            select(AgentGoalRun)
            .where(
                AgentGoalRun.id == child_run_id,
                AgentGoalRun.tenant_id == tenant_id,
                AgentGoalRun.user_id == user_id,
            )
            .with_for_update()
        )
        if child is None or child.parent_run_id is None:
            return False
        if str(child.state) not in TERMINAL_GOAL_RUN_STATES or bool(child.grant_settled):
            return False

        unused_cost = max(0, int(child.max_cost_microunits) - int(child.cost_microunits))
        unused_input = max(0, int(child.max_input_tokens) - int(child.input_tokens))
        unused_output = max(0, int(child.max_output_tokens) - int(child.output_tokens))

        # Flip the flag first, in this same transaction, so the release and the
        # record that it happened commit together or not at all.
        child.grant_settled = True
        _release_into(
            db,
            str(child.parent_run_id),
            tenant_id=tenant_id,
            user_id=user_id,
            cost_microunits=unused_cost,
            input_tokens=unused_input,
            output_tokens=unused_output,
        )
        db.commit()
    return True


__all__ = [
    "GrantExhaustedError",
    "GrantExhausted",
    "GrantState",
    "grant_state",
    "release_child_share",
    "reserve_child_share",
    "settle_child_grant",
    "share_ceiling",
]


# ---------------------------------------------------------------------------
# Backward-compatibility aliases (pre-#551 public names).
#
# The canonical names carry the ``Error`` suffix (ruff N818 / PEP 8). The
# historical names below are retained INDEFINITELY as aliases bound to the
# exact same class object: ``Old is NewError`` is True, so old imports keep
# resolving and ``except Old`` catches an instance raised as ``NewError`` and
# vice versa. Do not remove these aliases.
# ---------------------------------------------------------------------------
GrantExhausted = GrantExhaustedError
