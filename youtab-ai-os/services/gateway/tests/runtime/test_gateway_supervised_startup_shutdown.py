"""SCALE-02 acceptance item (b), production-wiring level.

The unit tests in test_worker_supervisor.py pin ``run_supervised`` in
isolation. This file proves ``app.main``'s actual ``startup_event`` /
``shutdown_event`` wire it in correctly when
``GATEWAY_WORKER_SUPERVISION_ENABLED`` is set: the three supervised loops are
tracked and alive after startup, and shutdown cancels them cleanly (no
lingering task, no exception escaping shutdown) without ever leaving the
default (unsupervised) launch path — used when the flag is unset — changed.

Every dependency startup_event touches before the supervised-launch code
(telephony safety gate, bootstrap admin, continuation signing, the goal
worker itself, the memory outbox) is monkeypatched to a fast no-op/fake so
this test needs no database. What is NOT faked is ``run_supervised``,
``WorkerSupervisor``, or the wiring in ``app.main`` itself — that is the
thing under test.
"""

from __future__ import annotations

import asyncio

import pytest


class _FakeGoalWorker:
    def __init__(self) -> None:
        self.stopped = False

    async def run_forever(self) -> None:
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            raise

    def stop(self) -> None:
        self.stopped = True


async def _fake_loop_forever() -> None:
    await asyncio.sleep(30)


_STATE_ATTRS = (
    "worker_supervisor",
    "supervised_call_scheduler_task",
    "supervised_subscription_renewal_task",
    "supervised_agent_goal_continuation_task",
    "call_scheduler_task",
    "subscription_renewal_task",
    "goal_continuation_task",
    "goal_continuation_worker",
)


def _reset_app_state():
    import app.main as main_mod

    for attr in _STATE_ATTRS:
        if hasattr(main_mod.app.state, attr):
            delattr(main_mod.app.state, attr)


@pytest.fixture
def _patched_startup_dependencies(monkeypatch):
    """Neutralise everything startup_event touches ahead of the supervised
    launch, so it can run to completion with no real database. Also resets
    ``app.state`` before and after — the module-level ``app`` singleton is
    shared across tests in this file, so a prior test's tracked tasks must
    not leak into the next one's assertions."""

    import app.agents.goal_store as goal_store_mod
    import app.agents.orchestration as orchestration_mod
    import app.auth.bootstrap as bootstrap_mod
    import app.core.settings as settings_mod
    import app.memory.outbox_worker as outbox_mod

    monkeypatch.setattr(settings_mod.Settings, "assert_can_serve_calls_safely", lambda self: None)
    monkeypatch.setattr(bootstrap_mod, "ensure_bootstrap_admin", lambda: None)
    monkeypatch.setattr(goal_store_mod, "validate_continuation_signing_config", lambda: None)
    fake_worker = _FakeGoalWorker()
    monkeypatch.setattr(orchestration_mod, "build_goal_continuation_worker", lambda: fake_worker)
    monkeypatch.setattr(outbox_mod, "memory_outbox_worker_enabled", lambda: False)
    monkeypatch.delenv("AUTO_CREATE_TABLES", raising=False)
    _reset_app_state()
    yield fake_worker
    _reset_app_state()


async def _settle() -> None:
    """Yield the loop enough ticks for freshly-created tasks (run_supervised's
    own bootstrap included) to reach their first ``supervisor.track`` call."""

    for _ in range(5):
        await asyncio.sleep(0)


async def test_supervised_startup_tracks_all_three_loops_as_alive(
    monkeypatch, _patched_startup_dependencies
):
    monkeypatch.setenv("GATEWAY_WORKER_SUPERVISION_ENABLED", "1")
    import app.main as main_mod

    monkeypatch.setattr(main_mod, "process_calls", _fake_loop_forever)
    monkeypatch.setattr(main_mod, "process_renewals", _fake_loop_forever)

    await main_mod.startup_event()
    await _settle()
    try:
        supervisor = main_mod.app.state.worker_supervisor
        liveness = supervisor.liveness()
        assert set(liveness) == {
            "call_scheduler",
            "subscription_renewal",
            "agent_goal_continuation",
        }
        assert all(v.alive for v in liveness.values()), liveness
        assert all(not v.died for v in liveness.values()), liveness
        # Non-supervised app.state attrs must NOT be set in supervised mode —
        # the two launch paths are mutually exclusive, not additive.
        assert not hasattr(main_mod.app.state, "call_scheduler_task")
        assert not hasattr(main_mod.app.state, "goal_continuation_task")
    finally:
        await main_mod.shutdown_event()


async def test_supervised_shutdown_cancels_all_three_loops_cleanly(
    monkeypatch, _patched_startup_dependencies
):
    monkeypatch.setenv("GATEWAY_WORKER_SUPERVISION_ENABLED", "1")
    import app.main as main_mod

    monkeypatch.setattr(main_mod, "process_calls", _fake_loop_forever)
    monkeypatch.setattr(main_mod, "process_renewals", _fake_loop_forever)

    await main_mod.startup_event()
    await _settle()
    tasks = [
        main_mod.app.state.supervised_call_scheduler_task,
        main_mod.app.state.supervised_subscription_renewal_task,
        main_mod.app.state.supervised_agent_goal_continuation_task,
    ]
    fake_worker = _patched_startup_dependencies

    await main_mod.shutdown_event()

    # Every supervised task is actually done (cancelled), not abandoned.
    for task in tasks:
        assert task.done(), task
        assert task.cancelled()
    assert fake_worker.stopped is True
    # No exception was left unretrieved on any task (shutdown must not raise
    # and must not leave a task whose exception nobody looked at).
    for task in tasks:
        with pytest.raises(asyncio.CancelledError):
            task.result()


async def test_unsupervised_startup_is_unaffected_by_the_supervised_wiring(
    monkeypatch, _patched_startup_dependencies
):
    # Default-off flag: the ORIGINAL unsupervised launch path must still be
    # exactly what runs — no supervisor object created, no supervised_* attrs.
    monkeypatch.delenv("GATEWAY_WORKER_SUPERVISION_ENABLED", raising=False)
    import app.main as main_mod

    monkeypatch.setattr(main_mod, "process_calls", _fake_loop_forever)
    monkeypatch.setattr(main_mod, "process_renewals", _fake_loop_forever)

    await main_mod.startup_event()
    await _settle()
    try:
        assert not hasattr(main_mod.app.state, "worker_supervisor")
        assert hasattr(main_mod.app.state, "call_scheduler_task")
        assert hasattr(main_mod.app.state, "subscription_renewal_task")
        assert hasattr(main_mod.app.state, "goal_continuation_task")
        assert not hasattr(main_mod.app.state, "supervised_call_scheduler_task")
    finally:
        await main_mod.shutdown_event()
        assert main_mod.app.state.goal_continuation_task.done()
