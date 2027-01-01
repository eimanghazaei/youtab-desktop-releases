"""Frozen data shapes that cross the cognitive-memory protocol boundary.

These shapes are stable at Phase 6.0. The 8-category expansion in Phase
6.1 adds field values (new enum members on ``categories``) but does
**not** change the field names or types — that is the anti-shrink
guarantee for the cognitive memory contract.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class CognitiveMemoryQuery(BaseModel):
    """A retrieval request crossing the cognitive memory boundary."""

    model_config = ConfigDict(frozen=True)

    query: str = Field(..., min_length=1)
    """The free-text query the retriever attempts to satisfy."""

    categories: tuple[str, ...] = Field(default=())
    """Memory categories to search. Empty tuple = all categories."""

    limit: int = Field(default=10, ge=1, le=200)
    """Max hits to return."""

    since: datetime | None = Field(default=None)
    """Optional lower bound on memory write timestamp."""

    until: datetime | None = Field(default=None)
    """Optional upper bound on memory write timestamp."""


class CognitiveMemoryWriteRequest(BaseModel):
    """A new-memory request crossing the cognitive memory boundary."""

    model_config = ConfigDict(frozen=True)

    content: str = Field(..., min_length=1)
    """The text payload. PII detection runs at the bus layer."""

    kind: str = Field(..., min_length=1, max_length=32)
    """Memory category. Must be a known category per the registry."""

    source: str = Field(..., min_length=1, max_length=64)
    """Where this memory came from (``chat_turn`` / ``tool_result`` /
    ``user_assertion`` / ``reflection`` / ...). Mirrors
    :class:`app.memory.types.EventSource` values."""

    metadata: dict[str, Any] = Field(default_factory=dict)
    """Arbitrary additional context. Stored alongside the row."""


class MemoryLineageNode(BaseModel):
    """One node in the provenance trail of a memory row.

    Phase 6.0 ships the shape; the lineage *reader* (which actually
    walks the chain) is Phase 6.1 territory — the default implementation
    of :meth:`MemoryInspector.inspect_lineage` raises
    :class:`NotImplementedYet` with ``phase="6.1"``.
    """

    model_config = ConfigDict(frozen=True)

    memory_id: str
    parent_ids: tuple[str, ...] = ()
    derived_by: str = Field(..., description="agent_id / system actor that wrote this row")
    derived_at: datetime
    consolidation_kind: str | None = Field(
        default=None,
        description="None for direct writes; e.g. ``summarised_from`` for consolidations",
    )


class MemoryDecayPolicy(BaseModel):
    """Per-memory decay configuration.

    Phase 6.0 ships the shape; the *applier* (which actually consumes
    the policy at recall scoring time) is Phase 6.1. The default
    implementation of the inspector's decay-admin methods raises
    :class:`NotImplementedYet`.
    """

    model_config = ConfigDict(frozen=True)

    half_life_seconds: float = Field(..., gt=0.0)
    pinned: bool = Field(default=False)
    floor: float = Field(default=0.0, ge=0.0, le=1.0)


__all__ = [
    "CognitiveMemoryQuery",
    "CognitiveMemoryWriteRequest",
    "MemoryDecayPolicy",
    "MemoryLineageNode",
]
