"""SCALE-01 regression: time-to-first-token is sampled at frame RECEIPT.

If ``ttft_seconds`` were captured after the first frame is yielded downstream,
client/transport backpressure on SSE delivery would inflate the measured TTFT.
This guards the ordering structurally (the streaming function is DB-bound and
covered end-to-end by the Backend tests youtab_chat suite; this pins the ordering
the timing depends on): the assignment to ``ttft_seconds`` must occur BEFORE the
downstream ``yield`` inside the executor loop, from a clock read taken at receipt.

Option B note: there is no per-turn generation window any more (throughput is
derived from ``rate(youtab_llm_tokens_total)``), so only TTFT placement remains
to guard.
"""

from __future__ import annotations

import ast
from pathlib import Path

GATEWAY_ROOT = Path(__file__).resolve().parents[2]
ENDPOINT_PY = GATEWAY_ROOT / "app" / "youtab_chat" / "endpoint.py"


def _stream_loop_source() -> str:
    src = ENDPOINT_PY.read_text()
    tree = ast.parse(src)
    lines = src.splitlines()
    for node in ast.walk(tree):
        # the `async for frame in executor.stream(request):` loop
        if isinstance(node, ast.AsyncFor):
            call = node.iter
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr == "stream"
            ):
                return "\n".join(lines[node.lineno - 1 : node.end_lineno])
    raise AssertionError("executor.stream async-for loop not found (guard is stale)")


def test_ttft_is_captured_before_the_downstream_yield():
    loop = _stream_loop_source()
    assign_idx = loop.find("ttft_seconds =")
    yield_idx = loop.find("yield _sse_frame")
    assert assign_idx != -1, "ttft_seconds assignment not found in the executor loop"
    assert yield_idx != -1, "downstream yield not found in the executor loop"
    assert assign_idx < yield_idx, (
        "ttft_seconds must be captured at frame receipt, BEFORE yielding the frame "
        "downstream, or SSE delivery backpressure inflates the measured TTFT"
    )


def test_no_generation_window_machinery_remains():
    # Option B removed the per-turn tokens/second histogram and its timing.
    loop = _stream_loop_source()
    assert "stream_end" not in loop, "stream_end (generation-window timing) must be gone"
    assert "generation_seconds" not in loop
    assert "generation_window_seconds" not in loop
