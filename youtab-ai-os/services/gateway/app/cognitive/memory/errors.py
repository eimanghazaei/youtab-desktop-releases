"""Errors raised by the cognitive memory adapter."""
from __future__ import annotations

from app.cognitive.protocols.errors import CognitiveError


class CognitiveMemoryError(CognitiveError):
    """Base for every error raised under ``app.cognitive.memory``."""

    error_code: str = "cognitive_memory_error"


class CrossTenantMemoryAccess(CognitiveMemoryError):
    """Raised when a caller attempts to read or write a memory row whose
    ``tenant_id`` does not match the supplied :class:`TenantScope`.

    This is the cognitive-layer mirror of the MemoryBus tenancy check:
    by surfacing the same defence here, downstream cognitive primitives
    cannot accidentally bypass the tenancy boundary by going through
    the adapter rather than the bus.
    """

    error_code: str = "cognitive_cross_tenant_memory_access"
    http_status: int | None = 403


class MemoryCategoryUnknown(CognitiveMemoryError):
    """Raised when a query or write references a memory category that is
    not registered in the :class:`MemoryCategoryRegistry`.

    The category set is fixed at Phase 6.0 (mirrors ``MemoryKind`` in
    :mod:`app.memory.types`); the 8-category expansion (semantic /
    episodic / procedural / project / preference / temporal /
    relational / emotional) ships in Phase 6.1 along with this error's
    expanded enum.
    """

    error_code: str = "cognitive_memory_category_unknown"
    http_status: int | None = 422

    def __init__(self, category: str) -> None:
        super().__init__(f"unknown memory category: {category!r}")
        self.category = category


__all__ = [
    "CognitiveMemoryError",
    "CrossTenantMemoryAccess",
    "MemoryCategoryUnknown",
]
