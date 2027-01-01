"""SCALE-03 dependent slice: PostgreSQL leasing + dead-letter for the agent-call
scheduler. Design only — see the "DESIGN NOTES" block at the bottom of
``app.workers.call_scheduler`` for the full design this file's skipped tests
are meant to prove once unblocked.

Every test below is skipped, not simulated with mocks. Faking
``FOR UPDATE SKIP LOCKED`` concurrency, lease expiry, or a dead-letter ceiling
against an in-memory fake session would prove nothing about real PostgreSQL
row-lock semantics and would misrepresent this as done. It is not done.

Exact prerequisite (both parts required):

1. PR #724 (SCALE-02, "feat(scale-02): deep /ready readiness + worker
   supervision (migration-free slice)", commit 13463521) merging to
   ``main``. As of this slice #724 is an unmerged Draft PR and is NOT an
   ancestor of ``origin/main``.
2. #724's own commit message names a deferred follow-up this design also
   needs: "compose worker-service extraction; 2-worker real-PG
   no-duplicate-work evidence". Until the scheduler can actually run as 2+
   concurrent instances against one database, there is no concurrent
   claimant for ``SKIP LOCKED`` to protect against, and no real topology to
   prove ``lease_owner``/``lease_expires_at`` recovery against on real PG.

Until both land, this file intentionally contains no executable coverage for
leasing or dead-letter behaviour.
"""

from __future__ import annotations

import pytest

_BLOCKED_REASON = (
    "BLOCKED on SCALE-02 #724: needs (1) #724 merged to main — currently an "
    "unmerged Draft PR, commit 13463521, not an ancestor of origin/main — and "
    "(2) #724's own deferred follow-up, 'compose worker-service extraction; "
    "2-worker real-PG no-duplicate-work evidence', so the scheduler can "
    "actually run as 2+ concurrent instances for SKIP LOCKED / lease-expiry "
    "to have a real concurrent scenario to prove against on PostgreSQL."
)


@pytest.mark.skip(reason=_BLOCKED_REASON)
def test_concurrent_scan_uses_for_update_skip_locked():
    """Two concurrent scheduler instances scanning the same backlog on real PG
    must claim disjoint rows (row lock skips already-locked rows) instead of
    both selecting the same top-N candidates and racing the CAS.

    Needs: migration 0117 (or whichever number is next when #724 lands) adding
    ``lease_owner`` / ``lease_expires_at`` to ``agent_call_tasks``, and the
    claim query changed to ``... FOR UPDATE SKIP LOCKED`` as sketched in the
    design notes in ``app.workers.call_scheduler``. Real PG only — SQLite (used
    by this test module's sibling suite) does not implement SKIP LOCKED.
    """


@pytest.mark.skip(reason=_BLOCKED_REASON)
def test_lease_expiry_recovers_orphaned_claim():
    """A row whose ``lease_owner`` died mid-dispatch (crash, not clean
    cancellation) must become reclaimable once ``lease_expires_at`` passes,
    without waiting for the existing fixed 5-minute
    ``is_agent_call_claim_expired`` window, which is a coarser, single-purpose
    stand-in for a real per-claim lease.

    Needs: the ``lease_expires_at`` column and a recovery path that reclaims
    rows past expiry back into the eligible set, distinct from today's
    ``claimed_at``-based expiry in ``app.learning.call_safety``.
    """


@pytest.mark.skip(reason=_BLOCKED_REASON)
def test_attempts_counter_increments_on_each_failed_dispatch():
    """``attempts`` must increment exactly once per failed dispatch/reconcile
    pass and persist across cycles — today no column tracks this, so a task
    stuck in ``dispatch_unknown`` cycles through reconciliation with no
    ceiling and no record of how many times it has failed.

    Needs: the ``attempts`` column (migration 0117+) and
    ``_process_cycle``/reconciliation wired to increment it on failure.
    """


@pytest.mark.skip(reason=_BLOCKED_REASON)
def test_poison_task_moves_to_dead_letter_after_max_attempts():
    """Once ``attempts`` exceeds a configurable, env-tunable ceiling (same
    fail-safe-to-default pattern as ``_SCAN_BATCH_LIMIT_ENV`` via
    ``resolve_int_required``), the row must transition to the terminal
    ``"dead_letter"`` status instead of re-entering the reconcilable set
    forever — this is the poison-work handling the current scheduler has no
    ceiling for.

    Needs: the ``attempts`` column and the dead-letter transition. The
    ``"dead_letter"`` status *value* itself needs no migration (``status`` is
    already an unconstrained ``String``); only the counter that decides when
    to use it does.
    """


@pytest.mark.skip(reason=_BLOCKED_REASON)
def test_dead_letter_tasks_excluded_from_eligible_scan():
    """A dead-lettered row must be excluded from ``_eligible_predicate()`` —
    terminal, like the existing ``TERMINAL_STATUSES`` — so it stops being
    scanned/counted in the queue-depth gauge, while remaining queryable by
    tenant/operator tooling for manual triage.

    Needs: ``_eligible_predicate()`` in ``app.workers.call_scheduler`` updated
    to treat ``"dead_letter"`` as terminal, mirroring how
    ``TERMINAL_STATUSES``/``RECOVERY_STATUSES`` already partition the status
    space.
    """
