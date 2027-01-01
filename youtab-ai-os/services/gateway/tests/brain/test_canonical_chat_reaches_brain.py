"""The canonical chat path goes through Simorgh (ADR-0038 §1).

A structural guard, not a style check. The audit's finding was that
``post_chat_message`` assembled context inline and dispatched straight to an
executor — it never called ``MemoryBus`` at all. A Brain that a refactor can
quietly route around is not canonical, and the failure would be invisible:
answers keep arriving, they just stop being informed by memory and stop being
traced.

These assertions read the handler's AST rather than executing it, because
executing it needs a database, an authenticated user, a thread, a model
registry and a live engine. The structure is what has to hold; CP-08's
end-to-end suite exercises the behaviour against real infrastructure.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

_ENDPOINT = pathlib.Path(__file__).resolve().parents[2] / "app" / "youtab_chat" / "endpoint.py"


@pytest.fixture(scope="module")
def endpoint_tree() -> ast.Module:
    return ast.parse(_ENDPOINT.read_text(encoding="utf-8"))


#: The route and the pipeline it delegates to. The route opens the cognitive
#: turn and wraps everything else in the Brain's setup guard; the pipeline is
#: the linear body the OWASP audit walks. Splitting them let the guard wrap the
#: whole request without indenting every step, so a structural check has to
#: look at both or it would "prove" the Brain is absent from a handler that
#: reaches it one call away.
_CHAT_TURN_FUNCTIONS = ("post_chat_message", "_serve_chat_turn")


def _function(tree: ast.Module, name: str) -> ast.AsyncFunctionDef | ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef | ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in endpoint.py — has the handler moved?")


def _chat_turn_calls(tree: ast.Module) -> set[str]:
    """Every call made anywhere on the canonical chat turn."""

    found: set[str] = set()
    for name in _CHAT_TURN_FUNCTIONS:
        found |= _calls(_function(tree, name))
    return found


def _calls(node: ast.AST) -> set[str]:
    """Every callable name invoked inside a node, attribute calls included."""

    found: set[str] = set()
    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        func = child.func
        if isinstance(func, ast.Name):
            found.add(func.id)
        elif isinstance(func, ast.Attribute):
            found.add(func.attr)
    return found


def test_the_handler_imports_the_brain(endpoint_tree):
    modules = {
        node.module
        for node in ast.walk(endpoint_tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "app.brain" in modules
    assert "app.brain.chat_bridge" in modules


def test_the_handler_opens_a_cognitive_turn(endpoint_tree):
    calls = _chat_turn_calls(endpoint_tree)
    assert "get_brain" in calls, "the chat surface must reach the Brain"
    assert "begin" in calls, "every chat turn is a cognitive turn"


def test_the_handler_recalls_before_it_dispatches(endpoint_tree):
    """``prepare`` performs recall; it must run inside the handler."""

    calls = _chat_turn_calls(endpoint_tree)
    assert "prepare" in calls


def test_recalled_memory_is_injected_into_the_engine_messages(endpoint_tree):
    """The specific regression: recall that never reaches the model.

    ``with_recalled_memory`` is the only path by which recalled text becomes an
    engine-visible message. Its absence would recreate the legacy
    ``semantic_context`` behaviour, where the value was computed, returned in
    the response body, and never sent to the provider.
    """

    calls = _chat_turn_calls(endpoint_tree)
    assert "with_recalled_memory" in calls


def test_the_handler_records_the_engine_decision(endpoint_tree):
    calls = _chat_turn_calls(endpoint_tree)
    assert "decide" in calls
    assert "decision_for_chat" in calls


def test_a_refused_turn_is_closed_as_refused(endpoint_tree):
    calls = _chat_turn_calls(endpoint_tree)
    assert "refuse" in calls, "a 503 refusal must close its turn, or the run row is orphaned"


def test_every_stream_exit_closes_the_turn(endpoint_tree):
    """Success, engine failure and empty stream must each close the turn.

    An exit that closes nothing leaves an open run row that no reaper asked
    for and no operator can explain.
    """

    calls = _calls(_function(endpoint_tree, "_sse_token_stream_with_persistence"))
    assert "complete" in calls
    assert "fail" in calls


def test_the_stream_generator_receives_the_turn(endpoint_tree):
    """The turn is threaded in rather than re-derived from module state."""

    stream_fn = _function(endpoint_tree, "_sse_token_stream_with_persistence")
    arg_names = {a.arg for a in stream_fn.args.kwonlyargs} | {a.arg for a in stream_fn.args.args}
    assert "turn" in arg_names


def test_the_route_wraps_the_turn_in_the_setup_guard():
    """The guard is what closes a turn when an ordinary HTTPException fires.

    Without it, a 404 for an unknown thread or a 501 for an unregistered
    executor leaves an open run row — the defect this replaced.
    """

    tree = ast.parse(_ENDPOINT.read_text(encoding="utf-8"))
    assert "guarded_setup" in _calls(_function(tree, "post_chat_message"))


def test_the_stream_generator_has_a_closure_backstop():
    """A client that disconnects tears the generator down with GeneratorExit.

    No `except` branch runs for that, so the `finally` is the only writer on
    that path.
    """

    tree = ast.parse(_ENDPOINT.read_text(encoding="utf-8"))
    assert "close_if_open_sync" in _calls(_function(tree, "_sse_token_stream_with_persistence"))


def test_the_backstop_distinguishes_a_client_disconnect_from_a_server_fault():
    """A failed assistant-row write must not be recorded as "the user left".

    `close_if_open_sync` defaults to CLIENT_DISCONNECTED because a torn-down
    generator is the one exit no `except` branch can catch. Every other
    unwinding path knows better, and misattributing a database failure to the
    network sends an operator to the wrong subsystem — the same class of mistake
    as reporting a journal outage as a memory failure.
    """

    tree = ast.parse(_ENDPOINT.read_text(encoding="utf-8"))
    stream_fn = _function(tree, "_sse_token_stream_with_persistence")
    source = ast.unparse(stream_fn)

    # Cancellation and teardown are re-raised untouched — the default applies.
    assert "asyncio.CancelledError" in source and "GeneratorExit" in source
    # Anything else is classified explicitly before the backstop runs.
    assert "FailureKind.INTERNAL_ERROR" in source, (
        "a server-side fault unwinding the generator must not inherit the "
        "client-disconnect default"
    )
    assert "internal_fault" in source
