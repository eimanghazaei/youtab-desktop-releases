"""ADR-0047 — handler execution context + handler/port protocols.

A handler is a real callable bound to a :class:`ToolDescriptor`. It
receives a :class:`ToolExecContext` (the scope, its validated arguments,
its descriptor, and any injected capability *port*) and returns a plain
JSON-able ``dict`` — the executor wraps that into the outcome's
``result`` and never lets a handler construct provenance or audit
directly.

Ports keep handlers real yet testable: the default port binds to the
production dependency (e.g. the memory bus for ``rag.search``); a test
injects a fake port with the same protocol. The handler code under test
is identical in both cases — it is not a stub.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from app.cognitive.protocols.tenant_scope import TenantScope

if TYPE_CHECKING:
    from app.agents.tools.models import ToolDescriptor

__all__ = [
    "RagHit",
    "RagSearchPort",
    "ToolExecContext",
    "ToolHandler",
]


@dataclass(frozen=True)
class RagHit:
    """One retrieval hit — the minimal, non-sensitive projection a tool
    result exposes (id + score + snippet + provenance), not the raw row."""

    id: str
    score: float
    snippet: str
    kind: str = ""
    provenance: Mapping[str, Any] = field(default_factory=dict)


class RagSearchPort(Protocol):
    """Retrieval capability behind the ``rag.search`` tool.

    The default implementation binds to
    :meth:`app.memory.bus.MemoryBus.recall`; tests inject a fake with
    this same shape.
    """

    async def search(
        self,
        *,
        scope: TenantScope,
        query: str,
        limit: int,
    ) -> list[RagHit]:  # pragma: no cover - protocol
        ...


@dataclass
class ToolExecContext:
    """What a handler is handed. Built by the executor, per attempt."""

    scope: TenantScope
    arguments: Mapping[str, Any]
    descriptor: ToolDescriptor
    deadline_s: float
    # Injected capability ports. Resolved lazily by the executor; a test
    # supplies fakes. ``None`` means "resolve the production default".
    rag_port: RagSearchPort | None = None


# A handler is an async callable taking the context and returning a
# JSON-able result dict.
ToolHandler = Callable[[ToolExecContext], Awaitable[dict[str, Any]]]
