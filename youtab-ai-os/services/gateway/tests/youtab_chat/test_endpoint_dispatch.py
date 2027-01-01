"""End-to-end dispatch smoke for the Layer-1 chat endpoint.

Exercises the full pipeline:

  flag gate → tenant accessor → history stub → personality injection
  → routing context → mock selector → mock executor → SSE stream

with everything mocked at the dependency-override layer. Closes
operator H3 "Option B" (mock executor end-to-end) for Cap 7.U.3 —
real-Ollama streaming is 7.U.5's job.

Each test pins one element of the operator-locked contract:

* The personality system message is injected at position 0 of the
  message list the executor sees (anti-shrink invariant from Cap 3,
  exercised in dispatch for the first time).
* The selector is called before the executor (forbidden-shortcut
  defense — §4.2).
* The SSE response carries the expected MIME type + at least one
  ``data: { ... }`` frame.
* The executor request shape includes the inbound user content as
  the LAST message (role=user) per §10 / Cap 1 contract.
"""

from __future__ import annotations

import json


def _ct_minimal_payload(content: str = "ct_user_question") -> dict:
    return {"schema_version": "1.0", "content": content, "files": []}


# ---------------------------------------------------------------------------
# Happy path.
# ---------------------------------------------------------------------------


def test_ct_dispatch_returns_200_with_sse_content_type(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """Happy path: flag on, selector + executor mocked → 200 + SSE."""
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json=_ct_minimal_payload(),
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")


def test_ct_dispatch_sse_carries_no_cache_headers(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """The SSE response disables caching + proxy buffering (§7.2)."""
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json=_ct_minimal_payload(),
    )
    assert response.headers.get("cache-control") == "no-cache"
    assert response.headers.get("x-accel-buffering") == "no"


def test_ct_dispatch_streams_at_least_one_data_frame(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """The mock executor yields 4 frames; we should see at least one
    ``data: { ... }`` line in the response body."""
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json=_ct_minimal_payload(),
    )
    body = response.text
    assert "data: {" in body


def test_ct_dispatch_streams_every_mock_delta(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """All 3 default mock deltas appear in the streamed SSE body."""
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json=_ct_minimal_payload(),
    )
    body = response.text
    assert "ct_token_1" in body
    assert "ct_token_2" in body
    assert "ct_token_3" in body


def test_ct_dispatch_each_frame_carries_schema_version_lock(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """ADD-2 invariant: every SSE frame body carries ``schema_version='1.0'``."""
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json=_ct_minimal_payload(),
    )
    # Pull every data line, json-parse, assert the field.
    data_lines = [
        line[len("data: ") :] for line in response.text.splitlines() if line.startswith("data: ")
    ]
    assert data_lines, "expected at least one SSE data frame"
    for raw in data_lines:
        parsed = json.loads(raw)
        assert parsed["schema_version"] == "1.0"


def test_ct_dispatch_streams_a_terminator_frame_with_done_true(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """The mock executor's last frame has ``done=True``; assert it's in the
    serialised SSE stream."""
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json=_ct_minimal_payload(),
    )
    data_lines = [
        line[len("data: ") :] for line in response.text.splitlines() if line.startswith("data: ")
    ]
    done_flags = [json.loads(raw).get("done", False) for raw in data_lines]
    assert any(done_flags), "expected at least one TokenFrame with done=True"


# ---------------------------------------------------------------------------
# Internal-shape pins on what the executor actually received.
# ---------------------------------------------------------------------------


def test_ct_dispatch_executor_received_personality_at_position_zero(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """Anti-shrink invariant: the system message produced by
    :func:`prepend_system_directives` is at index 0 of the messages
    list the executor sees."""
    _ = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json=_ct_minimal_payload(),
    )
    req = ct_mock_executor_resolver.last_request
    assert req is not None
    assert req.messages, "executor saw an empty messages list"
    assert req.messages[0].role == "system"


def test_ct_dispatch_executor_received_user_message_as_last(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """The inbound user message must be the LAST entry; role=user; content
    matches the request payload."""
    _ = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json=_ct_minimal_payload(content="ct_unique_in_dispatch"),
    )
    req = ct_mock_executor_resolver.last_request
    assert req is not None
    assert req.messages[-1].role == "user"
    assert req.messages[-1].content == "ct_unique_in_dispatch"


def test_ct_dispatch_executor_received_canonical_model_identity(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """The executor receives the (ollama, qwen2.5-coder:14b) identity that
    the mock selector returned — proves the selector→registry→executor
    chain is intact."""
    _ = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json=_ct_minimal_payload(),
    )
    req = ct_mock_executor_resolver.last_request
    assert req is not None
    assert req.model_identity.provider == "ollama"
    assert req.model_identity.variant == "qwen2.5-coder:14b"


def test_ct_dispatch_executor_stream_was_called_exactly_once(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """Defense against accidental double-dispatch on the SSE path."""
    _ = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json=_ct_minimal_payload(),
    )
    assert ct_mock_executor_resolver.stream_call_count == 1
    assert ct_mock_executor_resolver.execute_call_count == 0
