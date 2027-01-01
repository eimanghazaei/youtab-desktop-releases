"""Observable — uniform telemetry / audit hook the cognitive substrate
publishes against.

Downstream observers (audit log writer, metrics exporter, router-dashboard
feed, structured logger) register against this protocol. The substrate
itself does not know which observers are wired — they plug in via the
provider abstraction.

Phase 6.0 ships a no-op default observer. Phase 6.4 (cognitive loop) and
Phase 7.R (router dashboard) wire real observers.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field


class ObservableEvent(BaseModel):
    """A single observable event emitted by the cognitive substrate.

    Carries enough metadata that an observer can route + filter + audit
    without inspecting the payload. Payload shape is sibling-specific.
    """

    model_config = ConfigDict(frozen=True)

    kind: str = Field(..., min_length=1, max_length=64)
    """e.g. ``cognitive_loop_step_emitted``, ``cognitive_reflection_written``."""

    tenant_id: str = Field(..., min_length=1, max_length=64)
    emitted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    sibling: str = Field(..., min_length=1, max_length=64)
    """Which sibling produced the event. Must match a registered capability."""

    payload: dict[str, Any] = Field(default_factory=dict)


class Observable(Protocol):
    """The contract every observer implements."""

    def record(self, event: ObservableEvent) -> None:
        """Record an event. Must not raise on observer-side failures —
        observer failures are isolated from substrate operation. If
        recording is critical (e.g. audit-by-construction), the caller
        wraps the substrate operation with the existing audit machinery
        instead.
        """
        ...


class _NoOpObservable:
    """Default no-op observer. Replaced by Phase 7.R wiring."""

    def record(self, event: ObservableEvent) -> None:  # noqa: D401
        return


_DEFAULT_OBSERVER: Observable = _NoOpObservable()


def get_observer() -> Observable:
    """Return the currently registered observer.

    Phase 6.0 returns the no-op default. Downstream phases override via
    a dependency-injection point (Phase 7.R wires the real observer).
    """
    return _DEFAULT_OBSERVER


__all__ = ["Observable", "ObservableEvent", "get_observer"]
