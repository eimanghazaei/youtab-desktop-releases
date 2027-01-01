"""Layer-1 swappable model executor substrate.

See :mod:`.protocol` for the ``ExecutorProtocol`` contract + IO shapes,
:mod:`.registry` for the ``EXECUTORS`` lookup table, and :mod:`.ollama`
for the only concrete executor shipped in Cap 2.

ADD-1 module-boundary lock (ROADMAP §13 + YOUTAB_LAYER2_SPEC §2): every
module in this subpackage imports only stdlib, pydantic, httpx, the
parent ``app.youtab_chat`` siblings, and :mod:`app.cognitive.model_router.models`
(for ``ModelIdentity`` — the registry lookup key). No host-specific
imports. The 7.U.6 pytest guard will refuse any leak.
"""
from __future__ import annotations

from .ollama import OllamaExecutor
from .protocol import (
    ExecutionRequest,
    ExecutionResult,
    ExecutorProtocol,
    ExecutorRuntimeError,
    TokenFrame,
)
from .registry import EXECUTORS, ExecutorNotRegistered, lookup, register

__all__ = [
    "EXECUTORS",
    "ExecutionRequest",
    "ExecutionResult",
    "ExecutorNotRegistered",
    "ExecutorProtocol",
    "ExecutorRuntimeError",
    "OllamaExecutor",
    "TokenFrame",
    "lookup",
    "register",
]
