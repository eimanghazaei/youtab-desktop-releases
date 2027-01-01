"""Versioned Embedding Engine abstraction (ADR-0052).

Public surface for the rest of the memory subsystem. Business logic imports the
*abstraction* (engine + registry + identity + routing), never a concrete
provider, so switching the embedding engine is a registry change that leaves
prior memory intact and never silently compares vectors across incompatible
spaces.
"""

from __future__ import annotations

from app.memory.embedding.engine import (
    DeterministicEngine,
    EmbeddingEngine,
    FastEmbedEngine,
    NonSemanticFallbackEngine,
    engine_space_id,
)
from app.memory.embedding.identity import (
    DESCRIPTOR_SCHEMA_VERSION,
    SPACE_ID_FIELDS,
    EmbeddingIdentity,
    EngineDescriptor,
    IncompatibleDescriptorVersionError,
    canonical_json,
    compute_space_id,
    require_supported_descriptor,
    source_hash_of,
)
from app.memory.embedding.models import (
    MemoryEmbeddingIdentity,
    MemoryEmbeddingReindexCursor,
)
from app.memory.embedding.persistence import (
    count_in_space,
    delete_all_versions,
    fetch_identity_rows,
    identity_for,
    record_embedding_identity,
    write_identity_row,
)
from app.memory.embedding.registry import (
    active_engine,
    active_space_id,
    register_engine,
    registered_providers,
    reset_active_engine,
    resolve_engine,
)
from app.memory.embedding.reindex import (
    ReindexOutcome,
    rollback_reindex,
    start_or_resume_reindex,
)
from app.memory.embedding.routing import (
    MEMORY_SPACE_DIM_INCONSISTENT,
    MEMORY_SPACE_MISMATCH,
    RoutedHit,
    RouteResult,
    RouteStatus,
    route_similarity,
)

__all__ = [
    # identity
    "EngineDescriptor",
    "EmbeddingIdentity",
    "IncompatibleDescriptorVersionError",
    "DESCRIPTOR_SCHEMA_VERSION",
    "SPACE_ID_FIELDS",
    "canonical_json",
    "compute_space_id",
    "source_hash_of",
    "require_supported_descriptor",
    # engine
    "EmbeddingEngine",
    "FastEmbedEngine",
    "DeterministicEngine",
    "NonSemanticFallbackEngine",
    "engine_space_id",
    # registry
    "register_engine",
    "registered_providers",
    "resolve_engine",
    "active_engine",
    "active_space_id",
    "reset_active_engine",
    # models
    "MemoryEmbeddingIdentity",
    "MemoryEmbeddingReindexCursor",
    # persistence
    "record_embedding_identity",
    "write_identity_row",
    "identity_for",
    "fetch_identity_rows",
    "delete_all_versions",
    "count_in_space",
    # routing
    "route_similarity",
    "RouteResult",
    "RouteStatus",
    "RoutedHit",
    "MEMORY_SPACE_MISMATCH",
    "MEMORY_SPACE_DIM_INCONSISTENT",
    # reindex
    "start_or_resume_reindex",
    "rollback_reindex",
    "ReindexOutcome",
]
