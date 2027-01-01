"""Strict, atomic ``UsageSnapshot`` validation — the shared usage-integrity contract.

Two layers of coverage:

* **Direct contract** (``UsageSnapshot.record_provider_usage``): the canonical
  validation matrix — field validity, atomicity, presence, consistency,
  idempotency/immutability. These pin the invariant the repair exists for: a
  malformed, negative, non-integer, boolean, over-bound, internally impossible,
  or partially-invalid provider counter must NEVER become a
  ``reported=True`` measurement, and a valid sibling counter must never be
  applied while an invalid one is coerced to a measured-looking zero.

* **Shared executor path** (``OpenAICompatExecutor`` — the base every
  OpenAI-compatible provider runs through, Ollama included): the terminal usage
  chunk flows into a real ``UsageSnapshot``; absence, malformation, duplication,
  cancellation and timeout each leave usage honestly unreported; a rejected
  streaming request fails visibly and is issued EXACTLY ONCE (no blind replay);
  concurrent streams never cross-associate; and no prompt text or PII reaches the
  snapshot or the integrity log line.

All HTTP is mocked with ``httpx.MockTransport``; no live engine is required.
"""

from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest
from app.cognitive.model_router.models import ModelFamily, ModelIdentity
from app.youtab_chat.executors.openai_compat import OpenAICompatExecutor
from app.youtab_chat.executors.protocol import (
    ExecutionRequest,
    ExecutorRuntimeError,
    TokenFrame,
    UsageRecordOutcome,
    UsageSnapshot,
)
from app.youtab_chat.schemas import ChatMessageOut

# --------------------------------------------------------------------------- #
# Direct contract: UsageSnapshot.record_provider_usage                        #
# --------------------------------------------------------------------------- #


def _snap() -> UsageSnapshot:
    return UsageSnapshot()


# --- Case 2: valid positive integer counters ------------------------------- #


def test_ui_valid_positive_counters_accepted() -> None:
    s = _snap()
    outcome = s.record_provider_usage({"prompt_tokens": 100, "completion_tokens": 40})
    assert outcome is UsageRecordOutcome.ACCEPTED
    assert s.reported is True
    assert s.estimated is False
    assert (s.prompt_tokens, s.completion_tokens) == (100, 40)
    assert s.total_tokens == 140


def test_ui_input_output_aliases_accepted() -> None:
    s = _snap()
    outcome = s.record_provider_usage({"input_tokens": 12, "output_tokens": 7})
    assert outcome is UsageRecordOutcome.ACCEPTED
    assert (s.prompt_tokens, s.completion_tokens) == (12, 7)


def test_ui_contradictory_aliases_rejected() -> None:
    # Two names for the same counter disagreeing is an inconsistent payload.
    s = _snap()
    assert (
        s.record_provider_usage({"prompt_tokens": 0, "input_tokens": 100, "completion_tokens": 40})
        is UsageRecordOutcome.INVALID
    )
    assert s.reported is False
    s2 = _snap()
    assert (
        s2.record_provider_usage(
            {"prompt_tokens": 100, "completion_tokens": 40, "output_tokens": 41}
        )
        is UsageRecordOutcome.INVALID
    )
    assert s2.reported is False


def test_ui_redundant_equal_aliases_accepted() -> None:
    # The same value under both names is merely redundant, not contradictory.
    s = _snap()
    outcome = s.record_provider_usage(
        {"prompt_tokens": 100, "input_tokens": 100, "completion_tokens": 40, "output_tokens": 40}
    )
    assert outcome is UsageRecordOutcome.ACCEPTED
    assert (s.prompt_tokens, s.completion_tokens) == (100, 40)


def test_ui_reasoning_and_cache_nested_details_accepted() -> None:
    s = _snap()
    outcome = s.record_provider_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 40,
            "total_tokens": 140,
            "completion_tokens_details": {"reasoning_tokens": 8},
            "prompt_tokens_details": {"cached_tokens": 30},
        }
    )
    assert outcome is UsageRecordOutcome.ACCEPTED
    assert s.reasoning_tokens == 8
    assert s.cached_prompt_tokens == 30


def test_ui_contradictory_nonzero_reasoning_top_level_vs_nested_rejected() -> None:
    s = _snap()
    outcome = s.record_provider_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 40,
            "reasoning_tokens": 5,
            "completion_tokens_details": {"reasoning_tokens": 8},  # disagrees
        }
    )
    assert outcome is UsageRecordOutcome.INVALID
    assert s.reported is False


def test_ui_contradictory_nonzero_cache_top_level_vs_nested_rejected() -> None:
    s = _snap()
    outcome = s.record_provider_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 40,
            "prompt_cache_hit_tokens": 10,
            "prompt_tokens_details": {"cached_tokens": 20},  # disagrees
        }
    )
    assert outcome is UsageRecordOutcome.INVALID
    assert s.reported is False


def test_ui_zero_top_level_vs_nonzero_nested_is_contradiction_rejected() -> None:
    # A top-level 0 present alongside a non-zero nested value for the same
    # quantity is a contradiction (both explicitly present, disagreeing) — not a
    # silent "defer to nested". Presence-based, symmetric with the alias rule.
    s = _snap()
    outcome = s.record_provider_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 40,
            "reasoning_tokens": 0,
            "completion_tokens_details": {"reasoning_tokens": 5},
        }
    )
    assert outcome is UsageRecordOutcome.INVALID
    assert s.reported is False


def test_ui_absent_top_level_reasoning_uses_nested() -> None:
    # The real OpenAI shape: no top-level reasoning field, value nested only.
    s = _snap()
    outcome = s.record_provider_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 40,
            "completion_tokens_details": {"reasoning_tokens": 5},
        }
    )
    assert outcome is UsageRecordOutcome.ACCEPTED
    assert s.reasoning_tokens == 5


# --- Case 1: valid zero-token boundary where semantically allowed ---------- #


def test_ui_zero_completion_with_real_prompt_is_valid_measured_zero() -> None:
    s = _snap()
    outcome = s.record_provider_usage({"prompt_tokens": 25, "completion_tokens": 0})
    assert outcome is UsageRecordOutcome.ACCEPTED
    assert s.reported is True
    assert s.completion_tokens == 0  # a MEASURED zero, distinct from a coerced one


def test_ui_zero_prompt_with_real_completion_is_valid() -> None:
    s = _snap()
    outcome = s.record_provider_usage({"prompt_tokens": 0, "completion_tokens": 12})
    assert outcome is UsageRecordOutcome.ACCEPTED
    assert (s.prompt_tokens, s.completion_tokens) == (0, 12)


# --- Cases 3-5: negative counters ------------------------------------------ #


@pytest.mark.parametrize(
    "usage",
    [
        {"prompt_tokens": -1, "completion_tokens": 40},  # case 3
        {"prompt_tokens": 100, "completion_tokens": -5},  # case 4
        {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": -1},  # case 5
    ],
)
def test_ui_negative_counter_rejected_atomically(usage: dict) -> None:
    s = _snap()
    outcome = s.record_provider_usage(usage)
    assert outcome is UsageRecordOutcome.INVALID
    # Snapshot untouched — NOT a coerced measured zero.
    assert s.reported is False
    assert (s.prompt_tokens, s.completion_tokens) == (0, 0)


# --- Cases 6-9: float / numeric string / arbitrary string / boolean -------- #


@pytest.mark.parametrize(
    "usage",
    [
        {"prompt_tokens": 100, "completion_tokens": 30.0},  # case 6: float
        {"prompt_tokens": "25", "completion_tokens": 30},  # case 7: numeric string
        {"prompt_tokens": 100, "completion_tokens": "lots"},  # case 8: arbitrary string
        {"prompt_tokens": True, "completion_tokens": 30},  # case 9: boolean
        {"prompt_tokens": 100, "completion_tokens": False},  # case 9: boolean (False!=0 here)
    ],
)
def test_ui_non_integer_counter_rejected(usage: dict) -> None:
    s = _snap()
    outcome = s.record_provider_usage(usage)
    assert outcome is UsageRecordOutcome.INVALID
    assert s.reported is False
    assert (s.prompt_tokens, s.completion_tokens) == (0, 0)


# --- Case 10: None --------------------------------------------------------- #


def test_ui_usage_is_none_is_absent() -> None:
    s = _snap()
    assert s.record_provider_usage(None) is UsageRecordOutcome.ABSENT
    assert s.reported is False


def test_ui_all_null_counters_is_absent() -> None:
    s = _snap()
    outcome = s.record_provider_usage({"prompt_tokens": None, "completion_tokens": None})
    assert outcome is UsageRecordOutcome.ABSENT
    assert s.reported is False


def test_ui_null_prompt_present_completion_is_incomplete_absent() -> None:
    # A present completion with a null prompt is NOT a complete measurement:
    # storing prompt 0 would fabricate a value the provider never gave.
    s = _snap()
    outcome = s.record_provider_usage({"prompt_tokens": None, "completion_tokens": 30})
    assert outcome is UsageRecordOutcome.ABSENT
    assert s.reported is False


# --- Cases 11-12: missing prompt / completion ------------------------------ #


def test_ui_missing_prompt_is_absent() -> None:
    s = _snap()
    assert s.record_provider_usage({"completion_tokens": 40}) is UsageRecordOutcome.ABSENT
    assert s.reported is False


def test_ui_missing_completion_is_absent() -> None:
    s = _snap()
    assert s.record_provider_usage({"prompt_tokens": 100}) is UsageRecordOutcome.ABSENT
    assert s.reported is False


# --- Case 13: missing total is fine (total is optional) -------------------- #


def test_ui_missing_total_is_accepted() -> None:
    s = _snap()
    outcome = s.record_provider_usage({"prompt_tokens": 100, "completion_tokens": 40})
    assert outcome is UsageRecordOutcome.ACCEPTED
    assert s.total_tokens == 140  # derived, not required from the provider


# --- Case 14: inconsistent (impossible) total ------------------------------ #


def test_ui_impossible_total_below_components_rejected() -> None:
    s = _snap()
    outcome = s.record_provider_usage(
        {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 50}
    )
    assert outcome is UsageRecordOutcome.INVALID
    assert s.reported is False


def test_ui_total_equal_to_components_accepted() -> None:
    # total == prompt + completion is the ONLY consistent total: every supported
    # OpenAI-compatible provider (OpenAI, DeepSeek, Moonshot) defines it that way.
    s = _snap()
    assert (
        s.record_provider_usage(
            {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140}
        )
        is UsageRecordOutcome.ACCEPTED
    )


def test_ui_total_above_components_rejected() -> None:
    # total > prompt + completion would imply an additive token category no
    # supported provider reports (reasoning is reported INSIDE completion_tokens,
    # not on top of it), so it is an internally inconsistent payload — rejected,
    # not coerced into a measurement. This is the shape the old tolerant `>=`
    # rule wrongly accepted.
    s = _snap()
    outcome = s.record_provider_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 40,
            "reasoning_tokens": 5,
            "total_tokens": 145,  # 140 + 5: reasoning added on top, which no provider does
        }
    )
    assert outcome is UsageRecordOutcome.INVALID
    assert s.reported is False


def test_ui_real_reasoning_shape_with_total_accepted() -> None:
    # The REAL OpenAI/DeepSeek reasoning shape: reasoning is nested in
    # completion_tokens_details and already counted INSIDE completion_tokens, so
    # total_tokens == prompt + completion exactly. Must be accepted, with the
    # reasoning subset recorded.
    s = _snap()
    outcome = s.record_provider_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 40,
            "completion_tokens_details": {"reasoning_tokens": 25},
            "total_tokens": 140,  # == prompt + completion; reasoning is within completion
        }
    )
    assert outcome is UsageRecordOutcome.ACCEPTED
    assert (s.completion_tokens, s.reasoning_tokens) == (40, 25)


# --- Reasoning/completion subset consistency (reasoning is part of completion) - #


def test_ui_reasoning_exceeding_completion_rejected() -> None:
    # Reasoning tokens are a subset of completion tokens, so a reasoning count
    # above completion is internally impossible — rejected, never coerced.
    s = _snap()
    outcome = s.record_provider_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 40,
            "completion_tokens_details": {"reasoning_tokens": 41},  # > completion
        }
    )
    assert outcome is UsageRecordOutcome.INVALID
    assert s.reported is False


def test_ui_reasoning_equal_to_completion_accepted() -> None:
    # The subset boundary: all completion tokens were reasoning (an empty visible
    # answer). Consistent, so accepted.
    s = _snap()
    outcome = s.record_provider_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 40,
            "completion_tokens_details": {"reasoning_tokens": 40},  # == completion
        }
    )
    assert outcome is UsageRecordOutcome.ACCEPTED
    assert s.reasoning_tokens == 40


# --- Cache split consistency (cached is a subset of prompt) ---------------- #


def test_ui_cached_exceeding_prompt_rejected_not_clamped() -> None:
    s = _snap()
    outcome = s.record_provider_usage(
        {
            "prompt_tokens": 10,
            "completion_tokens": 4,
            "prompt_tokens_details": {"cached_tokens": 25},  # impossible: > prompt
        }
    )
    assert outcome is UsageRecordOutcome.INVALID
    # NOT silently clamped to prompt and marked measured.
    assert s.reported is False
    assert s.cached_prompt_tokens == 0


def test_ui_cached_equal_to_prompt_accepted() -> None:
    s = _snap()
    outcome = s.record_provider_usage(
        {
            "prompt_tokens": 30,
            "completion_tokens": 4,
            "prompt_cache_hit_tokens": 30,  # fully cached prompt is valid
        }
    )
    assert outcome is UsageRecordOutcome.ACCEPTED
    assert s.cached_prompt_tokens == 30


# --- Case 15: excessive / overflow-sized value ----------------------------- #


def test_ui_over_bound_counter_rejected() -> None:
    s = _snap()
    outcome = s.record_provider_usage({"prompt_tokens": 10_000_000_000, "completion_tokens": 40})
    assert outcome is UsageRecordOutcome.INVALID
    assert s.reported is False


# --- Case 16: partially valid payload (the core integrity gap) ------------- #


def test_ui_partial_payload_valid_sibling_not_applied() -> None:
    s = _snap()
    # prompt valid, completion malformed. The OLD behaviour coerced completion to
    # 0 and marked reported=True; the contract now rejects the whole payload.
    outcome = s.record_provider_usage({"prompt_tokens": 25, "completion_tokens": -5})
    assert outcome is UsageRecordOutcome.INVALID
    assert s.reported is False
    assert s.prompt_tokens == 0  # the valid 25 was NOT partially applied
    assert s.completion_tokens == 0


def test_ui_malformed_nested_details_block_rejects_whole_payload() -> None:
    s = _snap()
    outcome = s.record_provider_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 40,
            "completion_tokens_details": "not-a-mapping",
        }
    )
    assert outcome is UsageRecordOutcome.INVALID
    assert s.reported is False


def test_ui_usage_not_a_mapping_is_invalid() -> None:
    s = _snap()
    assert s.record_provider_usage("garbage") is UsageRecordOutcome.INVALID
    assert s.record_provider_usage([1, 2, 3]) is UsageRecordOutcome.INVALID
    assert s.reported is False


# --- Cases 17-18: duplicate / conflicting duplicate ------------------------ #


def test_ui_identical_duplicate_is_idempotent_no_double_count() -> None:
    s = _snap()
    payload = {"prompt_tokens": 100, "completion_tokens": 40}
    assert s.record_provider_usage(payload) is UsageRecordOutcome.ACCEPTED
    assert s.record_provider_usage(dict(payload)) is UsageRecordOutcome.DUPLICATE
    # Assignment semantics + duplicate detection => never doubled.
    assert (s.prompt_tokens, s.completion_tokens) == (100, 40)
    assert s.total_tokens == 140


def test_ui_conflicting_duplicate_keeps_first_measurement() -> None:
    s = _snap()
    assert (
        s.record_provider_usage({"prompt_tokens": 100, "completion_tokens": 40})
        is UsageRecordOutcome.ACCEPTED
    )
    outcome = s.record_provider_usage({"prompt_tokens": 100, "completion_tokens": 999})
    assert outcome is UsageRecordOutcome.CONFLICT
    # First accepted measurement is KEPT (fail-closed), not overwritten.
    assert (s.prompt_tokens, s.completion_tokens) == (100, 40)


# --- Cases 19-20: valid-then-malformed / malformed-then-valid -------------- #


def test_ui_valid_then_malformed_does_not_corrupt_measurement() -> None:
    s = _snap()
    assert (
        s.record_provider_usage({"prompt_tokens": 100, "completion_tokens": 40})
        is UsageRecordOutcome.ACCEPTED
    )
    assert (
        s.record_provider_usage({"prompt_tokens": 100, "completion_tokens": -1})
        is UsageRecordOutcome.INVALID
    )
    # Accepted measurement intact.
    assert s.reported is True
    assert (s.prompt_tokens, s.completion_tokens) == (100, 40)


def test_ui_malformed_then_valid_records_the_valid_one() -> None:
    s = _snap()
    assert (
        s.record_provider_usage({"prompt_tokens": "x", "completion_tokens": 40})
        is UsageRecordOutcome.INVALID
    )
    assert s.reported is False
    assert (
        s.record_provider_usage({"prompt_tokens": 100, "completion_tokens": 40})
        is UsageRecordOutcome.ACCEPTED
    )
    assert s.reported is True
    assert (s.prompt_tokens, s.completion_tokens) == (100, 40)


# --- Cases 21-22: estimate/measurement ordering ---------------------------- #


def test_ui_measurement_replaces_prior_estimate() -> None:
    s = _snap()
    s.record_estimate(prompt_tokens=999, completion_tokens=999)
    assert s.reported is False
    assert s.estimated is True
    outcome = s.record_provider_usage({"prompt_tokens": 100, "completion_tokens": 40})
    assert outcome is UsageRecordOutcome.ACCEPTED
    assert s.reported is True
    assert s.estimated is False
    assert (s.prompt_tokens, s.completion_tokens) == (100, 40)


def test_ui_estimate_never_overwrites_a_measurement() -> None:
    s = _snap()
    assert (
        s.record_provider_usage({"prompt_tokens": 100, "completion_tokens": 40})
        is UsageRecordOutcome.ACCEPTED
    )
    s.record_estimate(prompt_tokens=1, completion_tokens=1)
    assert s.reported is True
    assert (s.prompt_tokens, s.completion_tokens) == (100, 40)


# --- Case 31: no PII / prompt content in the snapshot ---------------------- #


def test_ui_snapshot_absorbs_counts_only_no_pii() -> None:
    s = _snap()
    s.record_provider_usage(
        {
            "prompt_tokens": 5,
            "completion_tokens": 2,
            "user": "secret@example.com",
            "prompt": "the raw prompt text",
        }
    )
    text = repr(s)
    assert "secret@example.com" not in text
    assert "the raw prompt text" not in text
    assert "prompt=5" in text and "completion=2" in text


# --- Backwards-compatible truthiness --------------------------------------- #


def test_ui_outcome_truthiness_preserves_old_bool_contract() -> None:
    assert bool(UsageRecordOutcome.ACCEPTED) is True
    assert bool(UsageRecordOutcome.DUPLICATE) is True
    assert bool(UsageRecordOutcome.ABSENT) is False
    assert bool(UsageRecordOutcome.INVALID) is False
    assert bool(UsageRecordOutcome.CONFLICT) is False


# --------------------------------------------------------------------------- #
# Shared executor path: OpenAICompatExecutor (every OpenAI-compatible provider) #
# --------------------------------------------------------------------------- #


def _identity(variant: str = "qwen2.5-coder:14b") -> ModelIdentity:
    return ModelIdentity(provider="ollama", family=ModelFamily.QWEN, variant=variant)


def _request(usage: UsageSnapshot | None = None) -> ExecutionRequest:
    msg = ChatMessageOut(
        id="m",
        thread_id="t",
        sequence=0,
        role="user",
        content="ct_prompt_secret_text",
    )
    return ExecutionRequest(model_identity=_identity(), messages=[msg], usage=usage)


def _executor(handler, *, usage_stream_options: bool = True) -> OpenAICompatExecutor:
    return OpenAICompatExecutor(
        base_url="http://ct.localhost:11434",
        transport=httpx.MockTransport(handler),
        usage_stream_options=usage_stream_options,
    )


def _sse(frames: list[dict]) -> bytes:
    lines = [f"data: {json.dumps(f)}".encode() for f in frames]
    lines.append(b"data: [DONE]")
    return b"\n".join(lines) + b"\n"


async def _drain(stream) -> list[TokenFrame]:
    return [frame async for frame in stream]


def _content_frame(text: str) -> dict:
    return {"choices": [{"delta": {"content": text}, "finish_reason": None}]}


_STOP_FRAME = {"choices": [{"delta": {}, "finish_reason": "stop"}]}


# --- Case 27: content then a valid terminal usage chunk (full path) -------- #


@pytest.mark.asyncio
async def test_ui_stream_terminal_usage_chunk_recorded_end_to_end() -> None:
    frames = [
        _content_frame("Hel"),
        _content_frame("lo"),
        _STOP_FRAME,
        {"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15}},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_sse(frames))

    usage = UsageSnapshot()
    frames_out = await _drain(_executor(handler).stream(_request(usage)))
    assert "".join(f.delta for f in frames_out) == "Hello"
    assert any(f.done for f in frames_out)
    assert usage.reported is True
    assert (usage.prompt_tokens, usage.completion_tokens) == (11, 4)
    assert usage.total_tokens == 15


# --- Case 23: missing terminal usage chunk --------------------------------- #


@pytest.mark.asyncio
async def test_ui_stream_without_usage_chunk_leaves_usage_unreported() -> None:
    frames = [_content_frame("hi"), _STOP_FRAME]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_sse(frames))

    usage = UsageSnapshot()
    await _drain(_executor(handler).stream(_request(usage)))
    assert usage.reported is False


# --- Case 26: malformed terminal usage chunk ------------------------------- #


@pytest.mark.asyncio
async def test_ui_stream_malformed_usage_chunk_not_recorded_and_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    frames = [
        _content_frame("hi"),
        _STOP_FRAME,
        {"choices": [], "usage": {"prompt_tokens": -3, "completion_tokens": "lots"}},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_sse(frames))

    usage = UsageSnapshot()
    with caplog.at_level(logging.WARNING, logger="app.youtab_chat.executors.openai_compat"):
        out = await _drain(_executor(handler).stream(_request(usage)))
    # Stream still completes; usage is honestly unreported (not a coerced zero).
    assert any(f.done for f in out)
    assert usage.reported is False
    # The anomaly is visible, but with no counts and no prompt text (A09).
    integrity_logs = [r.getMessage() for r in caplog.records if "usage_integrity" in r.getMessage()]
    assert integrity_logs, "expected a usage_integrity log line"
    joined = " ".join(integrity_logs)
    assert "outcome=invalid" in joined
    assert "ct_prompt_secret_text" not in joined
    assert "lots" not in joined
    assert "-3" not in joined


# --- Cases 17/29: duplicate usage chunk in a stream ------------------------ #


@pytest.mark.asyncio
async def test_ui_stream_duplicate_usage_chunk_not_double_counted() -> None:
    usage_chunk = {
        "choices": [],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
    }
    frames = [_content_frame("x"), _STOP_FRAME, usage_chunk, dict(usage_chunk)]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_sse(frames))

    usage = UsageSnapshot()
    await _drain(_executor(handler).stream(_request(usage)))
    assert usage.reported is True
    assert usage.total_tokens == 7  # not 14


# --- Case 24: cancellation before usage ------------------------------------ #


@pytest.mark.asyncio
async def test_ui_stream_cancelled_before_usage_does_not_fabricate() -> None:
    frames = [
        _content_frame("a"),
        _content_frame("b"),
        _STOP_FRAME,
        {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12}},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_sse(frames))

    usage = UsageSnapshot()
    stream = _executor(handler).stream(_request(usage))
    async for frame in stream:
        if frame.delta == "a":
            break  # caller disconnects before the terminal usage chunk
    await stream.aclose()
    assert usage.reported is False


# --- Cases 25 + §6: timeout before usage, issued exactly once (no replay) --- #


@pytest.mark.asyncio
async def test_ui_stream_timeout_before_usage_raises_without_fabricating() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        raise httpx.ReadTimeout("ct_timeout", request=request)

    usage = UsageSnapshot()
    with pytest.raises(ExecutorRuntimeError) as exc:
        await _drain(_executor(handler).stream(_request(usage)))
    assert exc.value.kind == "transport_error"
    assert usage.reported is False
    assert calls["n"] == 1  # NOT retried after generation may have begun


# --- §6: a rejected streaming request fails visibly and is issued once ----- #


@pytest.mark.asyncio
async def test_ui_stream_options_rejected_fails_visibly_without_retry() -> None:
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        # An older daemon that does not understand stream_options rejects it.
        return httpx.Response(400, json={"error": {"message": "unknown field stream_options"}})

    usage = UsageSnapshot()
    with pytest.raises(ExecutorRuntimeError) as exc:
        await _drain(_executor(handler, usage_stream_options=True).stream(_request(usage)))
    assert exc.value.http_status == 400
    assert usage.reported is False  # no fabricated usage on a rejected request
    assert len(calls) == 1  # exactly one request; no blind replay
    assert calls[0].get("stream_options") == {"include_usage": True}
    # A09: the provider's body is not leaked into the raised error.
    assert "unknown field stream_options" not in str(exc.value)


# --- Cases 28/30: concurrent streams never cross-associate ------------------ #


@pytest.mark.asyncio
async def test_ui_concurrent_streams_do_not_cross_associate_usage() -> None:
    def make_handler(prompt: int, completion: int):
        def handler(request: httpx.Request) -> httpx.Response:
            frames = [
                _content_frame("z"),
                _STOP_FRAME,
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt,
                        "completion_tokens": completion,
                        "total_tokens": prompt + completion,
                    },
                },
            ]
            return httpx.Response(200, content=_sse(frames))

        return handler

    usage_a = UsageSnapshot()
    usage_b = UsageSnapshot()
    stream_a = _executor(make_handler(5, 2)).stream(_request(usage_a))
    stream_b = _executor(make_handler(11, 4)).stream(_request(usage_b))
    await asyncio.gather(_drain(stream_a), _drain(stream_b))

    assert (usage_a.prompt_tokens, usage_a.completion_tokens) == (5, 2)
    assert (usage_b.prompt_tokens, usage_b.completion_tokens) == (11, 4)


# --- Case 32: the non-streaming path shares the same strict contract ------- #


@pytest.mark.asyncio
async def test_ui_execute_non_streaming_usage_uses_same_contract() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                # Malformed: completion coerced-to-zero must NOT become measured.
                "usage": {"prompt_tokens": 20, "completion_tokens": -1},
            },
        )

    usage = UsageSnapshot()
    result = await _executor(handler).execute(_request(usage))
    assert result.content == "ok"
    assert usage.reported is False
    assert (usage.prompt_tokens, usage.completion_tokens) == (0, 0)
