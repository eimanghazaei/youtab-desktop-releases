"""Test-only stand-in for :class:`OllamaExecutor`.

Per operator H3 + Q-NEW (2026-06-10): the production Ollama executor
needs a live local Ollama server to stream real tokens; the Layer-1
acceptance smoke does not. ``MockOllamaExecutor`` satisfies the same
:class:`ExecutorProtocol` interface by emitting a deterministic
sequence of :class:`TokenFrame` objects, so the end-to-end SSE wire
path can be exercised by unit tests without any network IO.

This module lives in the tests tree on purpose:

1. **Defense in depth (operator Q-NEW reasoning #1)** — security must
   not depend on an env var. Production code cannot import this file.
2. **Production purity (#2)** — ``app/youtab_chat/executors/``
   contains only real executors.
3. **Least surprise (#3)** — no file named "mock" in the production
   tree.
4. **OWASP A05 (#4)** — env-based switching is an insecure default
   pattern.
5. **Industry standard (#5)** — FastAPI / Django / Flask all keep test
   doubles in the test tree.

Tests inject :class:`MockOllamaExecutor` via FastAPI dependency
override on ``get_executor_resolver`` — see
``tests/youtab_chat/conftest.py``'s ``ct_mock_executor_resolver``
fixture for the wire-up pattern.
"""

from __future__ import annotations

from typing import AsyncIterator

from app.youtab_chat.executors.protocol import (
    ExecutionRequest,
    ExecutionResult,
    TokenFrame,
)


# Deterministic token sequence — small enough to be easy to assert on,
# big enough to exercise multi-frame streaming (3 content frames + 1
# terminator). Matches the SSE long-output tolerance smoke at §7.3.
_DEFAULT_DELTAS: tuple[str, ...] = ("ct_token_1 ", "ct_token_2 ", "ct_token_3")


class MockOllamaExecutor:
    """In-memory executor that emits a fixed token sequence.

    The class deliberately does NOT subclass
    :class:`~app.youtab_chat.executors.ollama.OllamaExecutor` so a
    refactor of the real class never silently changes mock semantics.
    Conforms to :class:`ExecutorProtocol` by structural typing (the
    runtime_checkable protocol's ``isinstance`` accepts any object
    with the right method signatures).
    """

    def __init__(self, deltas: tuple[str, ...] = _DEFAULT_DELTAS) -> None:
        self._deltas = deltas
        # Test-introspection hooks.
        self.execute_call_count = 0
        self.stream_call_count = 0
        self.last_request: ExecutionRequest | None = None

    async def execute(self, request: ExecutionRequest) -> ExecutionResult:
        """Return a single :class:`ExecutionResult` synthesised from deltas."""
        self.execute_call_count += 1
        self.last_request = request
        return ExecutionResult(
            content="".join(self._deltas),
            model_identity=request.model_identity,
            finish_reason="stop",
        )

    async def stream(self, request: ExecutionRequest) -> AsyncIterator[TokenFrame]:
        """Yield one :class:`TokenFrame` per delta + a terminator frame."""
        self.stream_call_count += 1
        self.last_request = request
        for delta in self._deltas:
            yield TokenFrame(delta=delta, done=False)
        yield TokenFrame(delta="", done=True, finish_reason="stop")


__all__ = ["MockOllamaExecutor"]
