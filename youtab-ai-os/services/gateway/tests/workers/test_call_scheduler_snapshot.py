"""SCALE-03 (Greptile P1) regression: the off-loop dispatch must be handed an
immutable, fully-materialised snapshot of the ``AgentCallTask`` row — never the
live SQLAlchemy ORM object owned by the request session.

Why this matters (the defect these tests pin):

``place_agent_call_task`` runs on a thread-pool thread via ``run_in_executor``
and duck-types many attributes off whatever it is passed (``org_id``,
``user_id``, ``contact_name``, ``phone_number``, ``message``, ``voice_id``,
``language``, ``caller_id_mode``, ``caller_display_name``, ``id``). Meanwhile the
scheduler's ``except``/success handlers commit the session on the main thread,
and SQLAlchemy's default ``expire_on_commit=True`` expires every attribute — so
a pool-thread read would trigger a *lazy refresh* against a session being
committed/closed on another thread → ``DetachedInstanceError`` /
concurrent-session-use, stranding the call in the non-retryable
``dispatch_unknown`` state.

These tests model that expiry with a task double whose dispatch-read attributes
raise once a ``_closed`` flag flips (standing in for the ORM detaching the row on
commit), and prove that:

* the object handed to the executor is ``_AgentCallDispatchView`` (the frozen
  snapshot), not the live ORM stand-in, and dispatch still succeeds because the
  snapshot was materialised *before* the commit;
* on cancellation mid-dispatch the row is marked ``dispatch_unknown`` and the
  CancelledError is re-raised, with NO attribute read against the now-detached
  live row (the handler uses the pre-captured scalars);
* the same holds for a plain exception after the session closes.

Each test doubles as the mutation check for the fix: revert the snapshot (hand
``task`` back to ``run_in_executor`` and read ``task.*`` in the handlers) and
these fail, because the live double raises once ``_closed`` is set.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import pytest
from app.workers import call_scheduler

from tests.workers.test_call_scheduler_bounded import _FakeDB, _FakeTask, _install_spies


class _GuardedTask(_FakeTask):
    """An ``AgentCallTask`` stand-in whose *dispatch-read* attributes raise once
    the owning session is 'closed' — modelling SQLAlchemy expiring the row's
    attributes on commit so any later read triggers a lazy refresh against a
    closed session (``DetachedInstanceError``).

    Scan/claim bookkeeping fields (``status``, ``schedule_type``,
    ``created_at``, ``report``) stay readable so the scheduler can reach the
    dispatch step; only the fields the *executor* reads are guarded, and only
    after ``_closed`` is set.
    """

    _GUARDED = frozenset(
        {
            "id",
            "org_id",
            "user_id",
            "contact_name",
            "phone_number",
            "message",
            "voice_id",
            "language",
            "caller_id_mode",
            "caller_display_name",
        }
    )

    def __init__(self, task_id: str, created_at: datetime):
        super().__init__(task_id, created_at)
        object.__setattr__(self, "_closed", False)

    def __getattribute__(self, name):
        if name in _GuardedTask._GUARDED and object.__getattribute__(self, "_closed"):
            raise RuntimeError(
                f"DetachedInstanceError: attribute {name!r} read after session close"
            )
        return object.__getattribute__(self, name)


def _close(task: _GuardedTask) -> None:
    """Flip the 'session committed/closed' flag, expiring the live row."""
    object.__setattr__(task, "_closed", True)


def test_executor_receives_immutable_snapshot_not_live_orm(monkeypatch):
    base = datetime(2026, 1, 1, tzinfo=UTC)
    live = _GuardedTask("only", base)
    tasks = [live]
    seen: dict[str, object] = {}

    def _record_then_close(view):
        seen["type"] = type(view)
        # The dispatch is 'in flight' on the pool thread; simulate the main
        # thread committing the session, which expires the live ORM row.
        _close(live)
        # Reading every dispatch field off the SNAPSHOT still works — it was
        # materialised before the commit and never touches a session.
        seen["fields"] = (
            view.id,
            view.org_id,
            view.user_id,
            view.contact_name,
            view.phone_number,
            view.message,
            view.voice_id,
            view.language,
            view.caller_id_mode,
            view.caller_display_name,
        )
        return {"status": "completed", "recording_url": None, "transcript": None, "report": None}

    db = _FakeDB(tasks, on_scan=lambda rows: None, principal=object())
    _install_spies(monkeypatch, tasks, dispatch=_record_then_close)

    asyncio.run(call_scheduler._process_cycle(db, datetime.now(UTC)))

    # The executor was handed the frozen snapshot, not the live ORM stand-in.
    assert seen["type"] is call_scheduler._AgentCallDispatchView
    # Dispatch (and the success-path transition) completed on the snapshot even
    # though the live row was 'closed' mid-flight — proof nothing read the row
    # after commit.
    assert live.status == "completed"
    # The decoupling is real: the same field is now unreadable off the live row.
    with pytest.raises(RuntimeError):
        _ = live.phone_number


def test_cancel_during_dispatch_reads_only_snapshot_not_live_orm(monkeypatch):
    base = datetime(2026, 1, 1, tzinfo=UTC)
    live = _GuardedTask("cancelled", base)
    tasks = [live]

    def _cancel_then_close(view):
        # Session commit/close races the still-running executor, then the await
        # is cancelled (gateway shutdown).
        _close(live)
        raise asyncio.CancelledError()

    db = _FakeDB(tasks, on_scan=lambda rows: None, principal=object())
    _install_spies(monkeypatch, tasks, dispatch=_cancel_then_close)

    # Cancellation is honoured (re-raised), not swallowed...
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(call_scheduler._process_cycle(db, datetime.now(UTC)))

    # ...and the row is terminal-uncertain, transitioned via the pre-captured
    # scalars — never a fresh read off the detached live row (which would raise).
    assert live.status == "dispatch_unknown"


def test_exception_after_close_uses_snapshot_scalars(monkeypatch):
    base = datetime(2026, 1, 1, tzinfo=UTC)
    live = _GuardedTask("boom", base)
    tasks = [live]

    def _raise_then_close(view):
        _close(live)
        raise RuntimeError("provider exploded after session close")

    db = _FakeDB(tasks, on_scan=lambda rows: None, principal=object())
    _install_spies(monkeypatch, tasks, dispatch=_raise_then_close)

    # The Exception handler must complete (mark dispatch_unknown, continue)
    # without reading the detached live row — so no exception escapes the cycle.
    asyncio.run(call_scheduler._process_cycle(db, datetime.now(UTC)))
    assert live.status == "dispatch_unknown"


def test_dispatch_view_is_frozen_and_materialises_provider_fields():
    """``_AgentCallDispatchView.from_task`` captures exactly the fields
    ``place_agent_call_task`` reads, and the result is immutable."""
    base = datetime(2026, 1, 1, tzinfo=UTC)
    task = _FakeTask("x1", base)
    task.org_id = "org-9"
    task.user_id = "user-9"
    task.contact_name = "Ada"
    task.phone_number = "+1234567890"
    task.message = "hi"
    task.voice_id = "voice-7"
    task.language = "en"
    task.caller_id_mode = "managed"
    task.caller_display_name = "Youtab"

    view = call_scheduler._AgentCallDispatchView.from_task(task)

    assert view.id == "x1"
    assert view.org_id == "org-9"
    assert view.user_id == "user-9"
    assert view.contact_name == "Ada"
    assert view.phone_number == "+1234567890"
    assert view.message == "hi"
    assert view.voice_id == "voice-7"
    assert view.language == "en"
    assert view.caller_id_mode == "managed"
    assert view.caller_display_name == "Youtab"

    # Frozen: the snapshot cannot be mutated after capture.
    with pytest.raises(AttributeError):
        view.id = "y"  # type: ignore[misc]
