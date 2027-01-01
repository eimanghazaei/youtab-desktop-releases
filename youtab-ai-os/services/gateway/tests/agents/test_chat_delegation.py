"""Unit tests for Chat -> Agent Runtime delegation (:mod:`app.agents.chat_delegation`).

The engine calls are monkeypatched; the REAL consumer projections run, so the
leak-prevention property (internal event payload never reaches the chat reply) is
exercised, not stubbed. No engine, no DB, no network.
"""

from __future__ import annotations

import asyncio

import pytest
from app.agents import chat_delegation as cd
from app.cognitive.model_router.models import ModelFamily, ModelIdentity
from app.core.brand_lint import find_brand_leaks
from app.youtab_chat.executors.protocol import ExecutorRuntimeError
from app.youtab_chat.schemas import ChatMessageOut


def _cfg(*, enabled=True, agent="youtab-researcher", goal=False, wait=300, run_max=1800):
    class C:
        chat_agent_delegation_enabled = enabled
        chat_delegation_agent = agent
        chat_delegation_goal_mode = goal
        chat_delegation_max_wait_seconds = wait
        chat_delegation_run_max_seconds = run_max

    return C()


def _request(text="research CRMs and build a report"):
    identity = ModelIdentity(
        provider="deepseek", family=ModelFamily("deepseek"), variant="deepseek-v4-flash"
    )
    from app.youtab_chat.executors.protocol import ExecutionRequest

    msg = ChatMessageOut(id="m1", thread_id="t1", sequence=0, role="user", content=text)
    return ExecutionRequest(model_identity=identity, messages=[msg])


def _drain(executor, request):
    async def _run():
        return [frame async for frame in executor.stream(request)]

    return asyncio.run(_run())


def _patch_engine(monkeypatch, *, batches, run, create=None):
    state = {"task": None}

    async def create_run(user, **kw):
        state["task"] = kw.get("task")
        if create is not None:
            return create(user, **kw)
        return {"id": "run_123"}

    queue = list(batches)

    async def get_events(user, run_id, *, after=0, limit=500):
        return (
            queue.pop(0)
            if queue
            else {"events": [], "cursor": after, "terminal": True, "status": "completed"}
        )

    async def get_run(user, run_id):
        return run

    monkeypatch.setattr(cd.engine_delegate, "create_run", create_run)
    monkeypatch.setattr(cd.engine_delegate, "get_events", get_events)
    monkeypatch.setattr(cd.engine_delegate, "get_run", get_run)
    return state


def test_availability_requires_flag_and_agent(monkeypatch):
    monkeypatch.setattr(cd, "get_settings", lambda: _cfg(enabled=True, agent="a"))
    assert cd.is_chat_delegation_available() is True
    monkeypatch.setattr(cd, "get_settings", lambda: _cfg(enabled=True, agent=""))
    assert cd.is_chat_delegation_available() is False
    monkeypatch.setattr(cd, "get_settings", lambda: _cfg(enabled=False, agent="a"))
    assert cd.is_chat_delegation_available() is False


def test_streams_progress_result_and_never_leaks_internal_payload(monkeypatch):
    monkeypatch.setattr(cd, "get_settings", lambda: _cfg())
    state = _patch_engine(
        monkeypatch,
        batches=[
            {
                "events": [
                    {"kind": "AGENT_TEXT", "payload": "Searching the web...", "created_at": 1},
                    # internal dict payload MUST be dropped by the consumer projection
                    {
                        "kind": "HEARTBEAT",
                        "payload": {"tenant": "secret-org", "worker_pid": 999},
                        "created_at": 2,
                    },
                ],
                "cursor": 2,
                "terminal": False,
                "status": "running",
            },
            {
                "events": [
                    {"kind": "AGENT_TEXT", "payload": "Comparing options...", "created_at": 3}
                ],
                "cursor": 3,
                "terminal": True,
                "status": "completed",
            },
        ],
        run={"result": "Final report: CRM A wins.", "status": "completed"},
    )
    frames = _drain(
        cd.ChatAgentDelegationExecutor(user={"tenant_id": "o", "user_id": "u", "roles": []}),
        _request(),
    )
    content = "".join(f.delta for f in frames)
    activity = " | ".join(f.activity or "" for f in frames)
    assert state["task"] == "research CRMs and build a report"

    # Progress is a LIVE STATUS LINE, not part of the answer. It used to be
    # streamed into the reply, which put the whole working trace into the stored
    # message — every later read of that conversation replayed minutes of
    # intermediate chatter as though it were the answer.
    assert "Searching the web" in activity and "Comparing options" in activity
    assert "Searching the web" not in content and "Comparing options" not in content

    # An event whose payload is an internal dict (here HEARTBEAT) is dropped by
    # the consumer projection, so it contributes no text — but the user must
    # still learn that work continues rather than seeing the engine's own word.
    assert "Working" in activity

    # Leak prevention has to hold on BOTH channels now, not just the answer.
    for stream in (content, activity):
        assert "secret-org" not in stream and "worker_pid" not in stream

    assert "Final report: CRM A wins." in content
    assert frames[-1].done is True and frames[-1].finish_reason == "stop"


def test_failed_run_raises_instead_of_answering(monkeypatch):
    """A failed run must reach the endpoint's failure path, not be persisted as a
    successful answer (the SSE writer persists on done=True without checking the
    reason), so the executor raises rather than yielding a terminal frame."""
    monkeypatch.setattr(cd, "get_settings", lambda: _cfg())
    _patch_engine(
        monkeypatch,
        batches=[{"events": [], "cursor": 0, "terminal": True, "status": "failed"}],
        run={"result": "", "status": "failed"},
    )
    with pytest.raises(ExecutorRuntimeError) as ei:
        _drain(
            cd.ChatAgentDelegationExecutor(user={"tenant_id": "o", "user_id": "u", "roles": []}),
            _request(),
        )
    assert ei.value.kind == "delegation_run_failed"


def test_early_exit_cancels_the_run(monkeypatch):
    """A run Chat can no longer follow (a poll error, or an SSE disconnect) is
    cancelled so it does not keep executing tools and incurring cost after Chat
    has stopped owning it.

    The DEADLINE is deliberately no longer in that list. A poll error means the
    run's state is unknown and the turn is failing; a deadline means only that
    the turn's streaming budget ran out while the run was healthy and on track.
    Treating the second like the first is what destroyed finished work -- see
    test_the_deadline_hands_the_run_over_instead_of_killing_it."""
    monkeypatch.setattr(cd, "get_settings", lambda: _cfg())
    cancelled: dict = {"run_id": None}

    async def create_run(user, **kw):
        return {"id": "run_x"}

    async def get_events(user, run_id, *, after=0, limit=500):
        raise RuntimeError("engine hiccup")

    async def cancel_run(user, run_id):
        cancelled["run_id"] = run_id
        return {"status": "canceled"}

    monkeypatch.setattr(cd.engine_delegate, "create_run", create_run)
    monkeypatch.setattr(cd.engine_delegate, "get_events", get_events)
    monkeypatch.setattr(cd.engine_delegate, "cancel_run", cancel_run)

    with pytest.raises(ExecutorRuntimeError) as ei:
        _drain(
            cd.ChatAgentDelegationExecutor(user={"tenant_id": "o", "user_id": "u", "roles": []}),
            _request(),
        )
    assert ei.value.kind == "delegation_poll_failed"
    assert cancelled["run_id"] == "run_x"


def test_result_dict_shape_is_extracted(monkeypatch):
    monkeypatch.setattr(cd, "get_settings", lambda: _cfg())
    _patch_engine(
        monkeypatch,
        batches=[{"events": [], "cursor": 0, "terminal": True, "status": "completed"}],
        run={"result": {"summary": "the answer"}, "status": "completed"},
    )
    frames = _drain(
        cd.ChatAgentDelegationExecutor(user={"tenant_id": "o", "user_id": "u", "roles": []}),
        _request(),
    )
    assert "the answer" in "".join(f.delta for f in frames)


def test_create_failure_maps_to_executor_error(monkeypatch):
    monkeypatch.setattr(cd, "get_settings", lambda: _cfg())

    async def _boom(user, **kw):
        raise RuntimeError("engine unreachable")

    monkeypatch.setattr(cd.engine_delegate, "create_run", _boom)
    with pytest.raises(ExecutorRuntimeError) as ei:
        _drain(
            cd.ChatAgentDelegationExecutor(user={"tenant_id": "o", "user_id": "u", "roles": []}),
            _request(),
        )
    assert ei.value.kind == "delegation_create_failed"
    assert ei.value.provider == "youtab"  # branded, no substrate name


def test_empty_task_is_refused(monkeypatch):
    monkeypatch.setattr(cd, "get_settings", lambda: _cfg())
    with pytest.raises(ExecutorRuntimeError) as ei:
        _drain(
            cd.ChatAgentDelegationExecutor(user={"tenant_id": "o", "user_id": "u", "roles": []}),
            _request(text=""),
        )
    assert ei.value.kind == "empty_task"


def test_expired_run_is_treated_as_failure(monkeypatch):
    """'expired' is terminal but NOT success; only 'completed' is allowlisted, so
    a new terminal status cannot slip through as an answer."""
    monkeypatch.setattr(cd, "get_settings", lambda: _cfg())
    _patch_engine(
        monkeypatch,
        batches=[{"events": [], "cursor": 0, "terminal": True, "status": "expired"}],
        run={"result": "", "status": "expired"},
    )
    with pytest.raises(ExecutorRuntimeError) as ei:
        _drain(
            cd.ChatAgentDelegationExecutor(user={"tenant_id": "o", "user_id": "u", "roles": []}),
            _request(),
        )
    assert ei.value.kind == "delegation_run_failed"


def test_final_result_not_duplicated_when_streamed_as_event(monkeypatch):
    """If the engine emits the final answer as a terminal event AND it is also in
    run.result, the reply must not contain it twice."""
    monkeypatch.setattr(cd, "get_settings", lambda: _cfg())
    _patch_engine(
        monkeypatch,
        batches=[
            {
                "events": [
                    {"kind": "AGENT_MESSAGE", "payload": "THE FINAL ANSWER", "created_at": 1}
                ],
                "cursor": 1,
                "terminal": True,
                "status": "completed",
            }
        ],
        run={"result": "THE FINAL ANSWER", "status": "completed"},
    )
    frames = _drain(
        cd.ChatAgentDelegationExecutor(user={"tenant_id": "o", "user_id": "u", "roles": []}),
        _request(),
    )
    text = "".join(f.delta for f in frames)
    assert text.count("THE FINAL ANSWER") == 1  # streamed once, not appended again


def test_definitive_create_failure_does_not_retry(monkeypatch):
    """A non-timeout create failure (e.g. entitlement) must NOT re-issue create_run
    (which would repeat admission/attachment OCR); only a timeout reconciles."""
    monkeypatch.setattr(cd, "get_settings", lambda: _cfg())
    calls = {"n": 0}

    async def create_run(user, **kw):
        calls["n"] += 1
        raise RuntimeError("entitlement denied")

    monkeypatch.setattr(cd.engine_delegate, "create_run", create_run)
    with pytest.raises(ExecutorRuntimeError) as ei:
        _drain(
            cd.ChatAgentDelegationExecutor(user={"tenant_id": "o", "user_id": "u", "roles": []}),
            _request(),
        )
    assert ei.value.kind == "delegation_create_failed"
    assert calls["n"] == 1  # no reconcile retry on a definitive failure


def test_final_answer_not_dropped_when_it_coincides_with_progress(monkeypatch):
    """A short final answer that also appears in an EARLIER progress event must
    still be delivered (endswith, not substring) — otherwise the reply would show
    only progress and lose the answer."""
    monkeypatch.setattr(cd, "get_settings", lambda: _cfg())
    _patch_engine(
        monkeypatch,
        batches=[
            {
                "events": [
                    {"kind": "AGENT_STEP", "payload": "OK checking OK", "created_at": 1},
                    {"kind": "AGENT_STEP", "payload": "still working", "created_at": 2},
                ],
                "cursor": 2,
                "terminal": True,
                "status": "completed",
            }
        ],
        run={"result": "OK", "status": "completed"},  # 'OK' appeared mid-progress
    )
    frames = _drain(
        cd.ChatAgentDelegationExecutor(user={"tenant_id": "o", "user_id": "u", "roles": []}),
        _request(),
    )
    text = "".join(f.delta for f in frames)
    # The stream does NOT end with 'OK' (ends with 'still working'), so the result
    # is appended — the answer is not lost.
    assert text.rstrip().endswith("OK")


def test_delegated_output_is_bounded_to_the_schema_cap(monkeypatch):
    """A huge delegated report must be bounded below ChatMessageOut's 32768-char
    cap, or persistence (and every later history load of that row) would fail."""
    monkeypatch.setattr(cd, "get_settings", lambda: _cfg())
    _patch_engine(
        monkeypatch,
        batches=[{"events": [], "cursor": 0, "terminal": True, "status": "completed"}],
        run={"result": "Z" * 50_000, "status": "completed"},
    )
    frames = _drain(
        cd.ChatAgentDelegationExecutor(user={"tenant_id": "o", "user_id": "u", "roles": []}),
        _request(),
    )
    total = sum(len(f.delta) for f in frames)
    assert total <= cd._MAX_OUTPUT_CHARS


# --- One-line activity + artifact delivery -----------------------------------
#
# A delegated turn used to stream the agent's whole working trace into the reply,
# so every later read of that conversation replayed minutes of intermediate
# chatter as if it were the answer. Progress is now an ephemeral one-line status
# and the stored message holds the result.


def test_activity_line_reduces_a_url_to_its_host():
    """A status line must not carry query strings or deep paths."""
    line = cd._activity_line("tool_call", "Fetching https://example.com/a/b?token=SECRET&x=1")
    assert "example.com" in line
    assert "SECRET" not in line and "?" not in line


def test_activity_line_reduces_an_absolute_path_to_a_file_name():
    """Workspace layout is internal; the file name is the informative part."""
    line = cd._activity_line("tool_call", "Writing /opt/data/workspaces/t-42/report.pdf")
    assert "report.pdf" in line
    assert "/opt/data" not in line


def test_activity_line_is_one_line_and_bounded():
    line = cd._activity_line("tool_call", "first line\nsecond line\nthird")
    assert line == "first line"
    long_line = cd._activity_line("tool_call", "x" * 500)
    assert len(long_line) <= cd._ACTIVITY_MAX


def test_activity_line_falls_back_to_a_humanised_kind():
    """An event with no text still has to show that something is happening."""
    assert cd._activity_line("tool_call", "") == "tool call"
    assert cd._activity_line(None, "") is None
    # A bare "HEARTBEAT" is the engine's word, not an answer to "is this still
    # working?" — known silent kinds get wording a person can act on.
    assert cd._activity_line("HEARTBEAT", "") == "Working…"


def test_activity_frames_carry_no_content():
    """An activity frame must never become part of the persisted answer: the SSE
    writer only accumulates ``delta``."""
    frame = cd.TokenFrame(activity="Reading example.com")
    assert frame.delta == ""
    assert frame.done is False


def test_artifact_payload_projects_and_uses_basenames_only():
    """An engine-supplied name must not be able to carry a path into a client
    that builds a download filename from it."""
    manifest = cd.artifact_payload(
        {"artifacts": [{"id": "a1", "name": "../../etc/passwd", "kind": "file", "size": 10}]},
        "run-7",
    )
    assert manifest["run_id"] == "run-7"
    assert manifest["artifacts"][0]["name"] == "passwd"


def test_artifact_payload_skips_entries_without_an_id_and_caps_the_list():
    items = [{"name": "no-id.txt"}] + [{"id": f"a{i}", "name": f"f{i}.pdf"} for i in range(50)]
    manifest = cd.artifact_payload({"artifacts": items}, "run-7")
    assert all(a["id"] for a in manifest["artifacts"])
    assert len(manifest["artifacts"]) <= cd._MAX_ARTIFACTS


def test_artifact_payload_is_none_when_the_run_produced_nothing():
    assert cd.artifact_payload({}, "run-7") is None
    assert cd.artifact_payload({"artifacts": []}, "run-7") is None


# ---------------------------------------------------------------------------
# The turn's budget and the RUN's budget are two different things.
#
# They were one thing, and it cost real work. Nothing bounded a delegated run
# (production: max_runtime_seconds was NULL on 32 of 32 recorded tasks), so the
# only brake Chat had was to cancel the run when its own 300s streaming budget
# expired. A measured document job needed 6m34s. It was killed at 5m00s, the
# user was told the request had failed, and everything the run had produced was
# discarded. The run now carries its own ceiling, which is what makes it safe
# for the turn to stop watching without killing anything.
# ---------------------------------------------------------------------------


def test_the_run_is_created_with_its_own_ceiling(monkeypatch):
    """OWASP A04 (unbounded resource consumption). The turn no longer cancels at
    its deadline, so something else has to stop a runaway run: the engine's own
    ``max_runtime_seconds``, which the gateway never used to send."""
    monkeypatch.setattr(cd, "get_settings", lambda: _cfg(run_max=1234))
    seen: dict = {}

    async def create_run(user, **kw):
        seen.update(kw)
        return {"id": "run_ceiling"}

    monkeypatch.setattr(cd.engine_delegate, "create_run", create_run)
    monkeypatch.setattr(
        cd.engine_delegate,
        "get_events",
        lambda *a, **k: _done_batch(),
    )
    monkeypatch.setattr(cd.engine_delegate, "get_run", lambda *a, **k: _ok_run())

    _drain(cd.ChatAgentDelegationExecutor(user=_USER), _request())
    assert seen.get("max_runtime_seconds") == 1234, (
        "a delegated run must be created with a ceiling; without one "
        "enforce_max_runtime() has nothing to enforce"
    )


def test_a_misconfigured_ceiling_still_bounds_the_run(monkeypatch):
    """Fail-closed: a zero/negative setting must not become "no limit"."""
    monkeypatch.setattr(cd, "get_settings", lambda: _cfg(run_max=0))
    seen: dict = {}

    async def create_run(user, **kw):
        seen.update(kw)
        return {"id": "run_zero"}

    monkeypatch.setattr(cd.engine_delegate, "create_run", create_run)
    monkeypatch.setattr(cd.engine_delegate, "get_events", lambda *a, **k: _done_batch())
    monkeypatch.setattr(cd.engine_delegate, "get_run", lambda *a, **k: _ok_run())

    _drain(cd.ChatAgentDelegationExecutor(user=_USER), _request())
    assert isinstance(seen.get("max_runtime_seconds"), int)
    assert seen["max_runtime_seconds"] >= 1, "a ceiling of 0 or None is not a ceiling"


def test_the_deadline_hands_the_run_over_instead_of_killing_it(monkeypatch):
    """The whole point. At the deadline the turn closes cleanly, says so, and
    leaves the run alone."""
    monkeypatch.setattr(cd, "get_settings", lambda: _cfg(wait=1))
    cancelled: dict = {"called": False}

    async def create_run(user, **kw):
        return {"id": "run_slow"}

    async def get_events(user, run_id, *, after=0, limit=500):
        return {"events": [], "cursor": after, "terminal": False, "status": "running"}

    async def cancel_run(user, run_id):
        cancelled["called"] = True
        return {"status": "canceled"}

    monkeypatch.setattr(cd.engine_delegate, "create_run", create_run)
    monkeypatch.setattr(cd.engine_delegate, "get_events", get_events)
    monkeypatch.setattr(cd.engine_delegate, "cancel_run", cancel_run)

    frames = _drain(cd.ChatAgentDelegationExecutor(user=_USER), _request())

    assert cancelled["called"] is False, "the deadline must not destroy work that is still running"
    assert (
        frames[-1].done is True and frames[-1].finish_reason == "stop"
    ), "the turn must close cleanly, not as a failure the user reads as 'it broke'"
    pending = next((f.pending_run for f in frames if f.pending_run), None)
    assert pending, "the client must be handed the run so it can deliver the result later"
    assert pending["run_id"] == "run_slow"
    text = "".join(f.delta for f in frames)
    assert text.strip(), "the user must be told the work continues, not left with silence"


def test_the_handoff_notice_exposes_only_an_opaque_run_id(monkeypatch):
    """A01/A09 + ADR-0020: the handle carries no tenant, user, task, engine,
    provider or model -- a browser gets an id it can only redeem as itself."""
    monkeypatch.setattr(cd, "get_settings", lambda: _cfg(wait=1))
    monkeypatch.setattr(cd.engine_delegate, "create_run", _mk_create("run_opaque"))
    monkeypatch.setattr(cd.engine_delegate, "get_events", _never_terminal)
    monkeypatch.setattr(cd.engine_delegate, "cancel_run", _unexpected_cancel)

    frames = _drain(cd.ChatAgentDelegationExecutor(user=_USER), _request())
    payload = next(f.pending_run for f in frames if f.pending_run)
    assert set(payload) == {
        "schema_version",
        "run_id",
        "status",
    }, f"the handoff must not widen into a disclosure surface: {sorted(payload)}"
    assert find_brand_leaks(" ".join(str(v) for v in payload.values())) == []


def test_the_handoff_frame_carries_no_content(monkeypatch):
    """Same rule the activity and artifact channels follow: a handle is not the
    answer, so it must not be able to enter the persisted message."""
    monkeypatch.setattr(cd, "get_settings", lambda: _cfg(wait=1))
    monkeypatch.setattr(cd.engine_delegate, "create_run", _mk_create("run_quiet"))
    monkeypatch.setattr(cd.engine_delegate, "get_events", _never_terminal)
    monkeypatch.setattr(cd.engine_delegate, "cancel_run", _unexpected_cancel)

    frames = _drain(cd.ChatAgentDelegationExecutor(user=_USER), _request())
    for f in frames:
        if f.pending_run:
            assert f.delta == "" and f.done is False


def test_the_handoff_notice_is_server_authored_and_follows_the_user(monkeypatch):
    """LLM01: like the consent card, this text is ours. A prompt-injected model
    cannot author it. English is the default; a Persian request reads Persian."""
    assert set(cd._HANDOFF_TEXT) == {"en", "fa"}
    assert find_brand_leaks(cd._HANDOFF_TEXT["en"]) == []
    assert find_brand_leaks(cd._HANDOFF_TEXT["fa"]) == []

    def _text_for(task):
        monkeypatch.setattr(cd, "get_settings", lambda: _cfg(wait=1))
        monkeypatch.setattr(cd.engine_delegate, "create_run", _mk_create("run_lang"))
        monkeypatch.setattr(cd.engine_delegate, "get_events", _never_terminal)
        monkeypatch.setattr(cd.engine_delegate, "cancel_run", _unexpected_cancel)
        frames = _drain(cd.ChatAgentDelegationExecutor(user=_USER), _request(task))
        return "".join(f.delta for f in frames)

    assert _text_for("build me a report") == cd._HANDOFF_TEXT["en"]
    assert (
        _text_for("\u06cc\u06a9 \u06af\u0632\u0627\u0631\u0634 \u0628\u0633\u0627\u0632")
        == cd._HANDOFF_TEXT["fa"]
    )


_USER = {"tenant_id": "o", "user_id": "u", "roles": []}


def _mk_create(run_id):
    async def create_run(user, **kw):
        return {"id": run_id}

    return create_run


async def _never_terminal(user, run_id, *, after=0, limit=500):
    return {"events": [], "cursor": after, "terminal": False, "status": "running"}


async def _unexpected_cancel(user, run_id):  # pragma: no cover - failure path
    raise AssertionError("the deadline path must never cancel the run")


async def _done_batch(*a, **k):
    return {"events": [], "cursor": 0, "terminal": True, "status": "completed"}


async def _ok_run(*a, **k):
    return {"id": "r", "status": "completed", "result": "done"}


def test_the_handoff_notice_promises_only_what_is_actually_delivered():
    """The notice may promise exactly what the system does, and no more.

    It first said the result would appear here while nothing delivered it, which
    is worse than the cancel it replaced: the thread reads as answered forever.

    The web client now follows the handed-off run and drops its result and its
    download buttons into the same conversation, so the promise is kept while the
    page is open — and the notice says that condition out loud. A durable
    server-side projection (the stored transcript, and delivery with the page
    closed) is tracked separately.
    """
    for lang in ("en", "fa"):
        text = cd._HANDOFF_TEXT[lang]
        assert "Agent Runtime" in text, "the user must be told where the work actually is"
    assert "appear here" in cd._HANDOFF_TEXT["en"], (
        "the answer belongs in the conversation that asked for it; the web client "
        "follows the handed-off run and delivers the result and its download "
        "buttons there"
    )
    assert "Keep this page open" in cd._HANDOFF_TEXT["en"], (
        "that delivery is client-side until the durable projection exists, so the "
        "one condition it depends on has to be said out loud"
    )
    assert "NOT been cancelled" in cd._HANDOFF_TEXT["en"]
