"""Youtab AI OS — Persistent agent memory subsystem.

The memory subsystem is a *first-class citizen* of the agent runtime: every
agent step reads from and writes to the ``MemoryBus`` defined here. There is
no path for an agent to access storage directly. Tenancy, ACLs, PII, and
audit are enforced once, in the bus.

The full design — including the seven-layer hierarchy, retrieval algorithm,
consolidation pipeline, privacy model, and evaluation contract — lives in
``docs/architecture/memory.md`` and is locked in by ADR 0002.

Public surface
--------------
>>> from app.memory import get_memory_bus, MemoryEvent, RecallQuery, MemoryKind
>>> bus = get_memory_bus()
>>> ref = await bus.remember(MemoryEvent(...))
>>> hits = await bus.recall(RecallQuery(...))
"""

from __future__ import annotations

from app.memory.bus import MemoryBus, get_memory_bus
from app.memory.types import (
    Lineage,
    MemoryEvent,
    MemoryHit,
    MemoryKind,
    MemoryRef,
    MemoryScope,
    RecallQuery,
    Reflection,
    ReflectionScope,
)

__all__ = [
    "MemoryBus",
    "MemoryEvent",
    "MemoryHit",
    "MemoryKind",
    "MemoryRef",
    "MemoryScope",
    "RecallQuery",
    "Reflection",
    "ReflectionScope",
    "Lineage",
    "get_memory_bus",
]
