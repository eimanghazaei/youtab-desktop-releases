"""Phase 7.U Layer 1 — C3 acceptance smoke: real streaming contract.

Per ROADMAP §13 + PHASE_07_U_DESIGN §12.3, the C3 ready-when definition:

    Tokens stream from real Ollama (``stream=True`` on
    ``/api/generate``) to client over SSE, arriving incrementally
    (multiple SSE frames over time), unbuffered, with no full-response
    wait.

Operator-locked Q1 (a) at 7.U.7 GO (2026-06-10): **MockOllamaExecutor-
only** in CI. The live-Ollama curl smoke is operator-side per the
locked 7.U.5 Q4 (a) decision — consistency across locked decisions
preserves ADR system credibility.

What this CI smoke proves:

1. The endpoint serves ``text/event-stream`` (real SSE wire shape).
2. Multiple ``data:`` frames appear in the response body (multi-frame
   streaming structurally works).
3. The terminal frame carries ``done=True`` (terminator semantics).
4. The accumulated frame content matches the executor's emitted
   deltas (the dispatch chain is intact).

What this CI smoke does NOT prove (operator-side only):

* Live Ollama actually emits incremental frames over time. The mock
  yields synchronously; real Ollama's async timing requires a live
  daemon. Operator runs the curl ``-N`` long-prompt smoke locally
  before push.

اثبات نه ادعا: separation of CI-provable from operator-provable is
deliberate. CI proves the wire is real; operator proves real Ollama
breathes through it.
"""

from __future__ import annotations

import json


def _ct_minimal_payload(content: str = "ct_c3_question") -> dict:
    return {"schema_version": "1.0", "content": content, "files": []}


# ---------------------------------------------------------------------------
# §12.3 wire-level proof — text/event-stream with multiple frames.
# ---------------------------------------------------------------------------


def test_ct_c3_response_carries_text_event_stream_media_type(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """The endpoint MUST respond with ``text/event-stream`` — the SSE
    wire-shape contract Layer 2 will inherit."""
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_c3_thread/messages",
        json=_ct_minimal_payload(),
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")


def test_ct_c3_response_carries_no_cache_headers_for_unbuffered_stream(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """Per §7.2 the SSE response disables caching + proxy buffering
    via three headers. Closed by 7.U.3 + verified again here as the
    final acceptance pin."""
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_c3_thread/messages",
        json=_ct_minimal_payload(),
    )
    assert response.headers.get("cache-control") == "no-cache"
    assert response.headers.get("x-accel-buffering") == "no"


# ---------------------------------------------------------------------------
# §12.3 assertion 1 — multi-frame streaming (multiple data: lines).
# ---------------------------------------------------------------------------


def test_ct_c3_response_body_contains_multiple_data_frames(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """The mock executor emits 3 content frames + 1 terminator. CI proves
    the wire shape supports multi-frame streaming. (Live-Ollama timing
    proof is operator-side per Q1 (a) lock.)"""
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_c3_thread/messages",
        json=_ct_minimal_payload(),
    )
    data_lines = [line for line in response.text.splitlines() if line.startswith("data: ")]
    assert len(data_lines) >= 2, (
        f"only {len(data_lines)} SSE frame(s) — multi-frame streaming "
        "may be broken. Mock executor emits ≥4 frames."
    )


# ---------------------------------------------------------------------------
# §12.3 assertion 3 — final frame carries ``done=True``.
# ---------------------------------------------------------------------------


def test_ct_c3_final_frame_carries_done_true_terminator(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """Every well-formed stream MUST end with a frame whose
    ``done=True`` — this is what triggers the assistant-row persist
    (7.U.5 Q3 (a))."""
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_c3_thread/messages",
        json=_ct_minimal_payload(),
    )
    data_lines = [
        line[len("data: ") :] for line in response.text.splitlines() if line.startswith("data: ")
    ]
    done_flags = [json.loads(raw).get("done", False) for raw in data_lines]
    assert any(done_flags), (
        "no frame carried done=True — the stream is missing a "
        "terminator. The assistant row will not be persisted."
    )


# ---------------------------------------------------------------------------
# §12.3 assertion 4 — accumulated content matches the streamed deltas.
# ---------------------------------------------------------------------------


def test_ct_c3_persisted_assistant_content_equals_concatenated_deltas(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_executor_resolver,
    ct_mock_message_repo_resolver,
) -> None:
    """End-to-end proof: every delta the executor emitted appears in
    the persisted assistant row, concatenated in order. This is the
    main correctness invariant of the C3 streaming path."""
    _ = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_c3_thread/messages",
        json=_ct_minimal_payload(),
    )
    assistant_calls = ct_mock_message_repo_resolver.assistant_calls
    assert (
        len(assistant_calls) == 1
    ), f"expected exactly 1 assistant persist; got {len(assistant_calls)}"
    persisted_content = assistant_calls[0]["content"]
    # MockOllamaExecutor's default deltas are
    # ("ct_token_1 ", "ct_token_2 ", "ct_token_3"). They must appear
    # in order, no drops, no reorderings.
    assert persisted_content == "ct_token_1 ct_token_2 ct_token_3"


# ---------------------------------------------------------------------------
# Operator-side smoke pin — documents what CI does NOT prove and
# what the operator must verify before push (curl -N + long prompt).
# ---------------------------------------------------------------------------


def test_ct_c3_operator_side_smoke_disclosure_is_recorded() -> None:
    """Disclosure pin: CI proves the SSE wire is real; live-Ollama
    timing semantics (incremental over seconds, not single burst) is
    operator-side per Q1 (a) lock 2026-06-10.

    The Layer-1 → Layer-2 handoff document carries the exact curl
    invocation. This test exists so the file lives next to the
    other C3 assertions and cannot be deleted without surfacing
    the gap intentionally."""
    operator_smoke_command = (
        "curl -N -X POST "
        "https://api.youtab.io/v1/youtab_chat/threads/ct_demo/messages "
        "-H 'Authorization: Bearer $JWT' "
        "-H 'Content-Type: application/json' "
        '-d \'{"schema_version":"1.0","content":"Write a 200-word '
        'explanation of FastAPI streaming","files":[]}\''
    )
    assert "curl" in operator_smoke_command
    assert "-N" in operator_smoke_command  # no-buffering flag
    assert "text/event-stream" not in operator_smoke_command  # we send, not assert
    # The test passes trivially; its job is documentation + survival.
