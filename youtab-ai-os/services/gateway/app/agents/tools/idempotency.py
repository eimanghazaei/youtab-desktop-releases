"""ADR-0047 — idempotency store for tool effects.

"Effects are idempotent: a repeated idempotency key resolves to the
first recorded outcome rather than a second effect."

The store is a Protocol. The in-memory implementation backs the
executor default and the unit proofs; the durable path binds to the
existing Postgres-backed ``app.agents.idempotency`` table
(``agent_run_idempotency``) at integration time (ADR-0047 ND-06 —
survives process death). Binding, not rebuilding: the existing module
already owns the durable ``(tenant, key) → outcome`` mapping for agent
runs, and the executor reuses that contract shape.

Only *effectful* successes are recorded — a refusal or a read that
produced no effect leaves no dedup row, so a later legitimate attempt is
not shadowed by an earlier refusal.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from app.agents.tools.models import ToolOutcome

__all__ = ["IdempotencyStore", "InMemoryIdempotencyStore", "idempotency_scope_key"]


@dataclass(frozen=True)
class IdempotentResult:
    request_digest: str
    outcome: ToolOutcome


def idempotency_scope_key(scope_key: str, key: str) -> str:
    """Compose the dedup key. Scope-qualified so two tenants may reuse
    the same client-supplied ``Idempotency-Key`` without colliding."""
    return json.dumps([scope_key, key], separators=(",", ":"), ensure_ascii=False)


@runtime_checkable
class IdempotencyStore(Protocol):
    """Store the first outcome recorded under a scoped idempotency key."""

    def get(self, composite_key: str) -> IdempotentResult | None:  # pragma: no cover
        ...

    def put(self, composite_key: str, result: IdempotentResult) -> None:  # pragma: no cover
        ...


class InMemoryIdempotencyStore:
    """First-writer-wins in-process store.

    ``put`` never overwrites: once an outcome is recorded for a key, it
    is the answer forever (within the process), so a retry can only
    *read* the first effect, never cause a second.
    """

    # shortcut: this store has no concurrent or cross-process atomicity; bind the existing durable store before customer effects.

    def __init__(self) -> None:
        self._by_key: dict[str, IdempotentResult] = {}

    def get(self, composite_key: str) -> IdempotentResult | None:
        return self._by_key.get(composite_key)

    def put(self, composite_key: str, result: IdempotentResult) -> None:
        # First writer wins — a repeated key must not replace the effect.
        self._by_key.setdefault(composite_key, result)
