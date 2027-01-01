"""Registry of embedding engines (ADR-0052).

The point of the registry is that no business-logic module ever writes
``if provider == "fastembed"``. Callers ask for the *active* engine (derived
from :class:`~app.memory.config.MemoryConfig`) or resolve a named provider, and
receive an :class:`~app.memory.embedding.engine.EmbeddingEngine`. Adding a
provider is one ``register_engine`` call; nothing downstream changes.

Space selection is therefore *data-derived* (ND-05): the active space id comes
from the resolved engine's descriptor, never from a code branch keyed to a
specific model name.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from app.memory.config import get_memory_config
from app.memory.embedding.engine import (
    DeterministicEngine,
    EmbeddingEngine,
    FastEmbedEngine,
    NonSemanticFallbackEngine,
)

log = logging.getLogger(__name__)

#: An engine factory takes the model name and dimensionality (the two knobs the
#: memory config carries) and returns a ready engine. Keeping the signature
#: uniform is what lets ``resolve_engine`` stay provider-agnostic.
EngineFactory = Callable[..., EmbeddingEngine]


def _fastembed_factory(*, model: str, dim: int) -> EmbeddingEngine:
    return FastEmbedEngine(model=model, dim=dim)


def _hash_factory(*, model: str, dim: int) -> EmbeddingEngine:
    # The historical "hash" fallback, expressed as a first-class, deterministic,
    # explicitly NON-semantic engine so its space never silently compares
    # against a semantic one.
    return DeterministicEngine(provider="hash", model=model, dim=dim, is_semantic=False)


def _deterministic_factory(*, model: str, dim: int) -> EmbeddingEngine:
    return DeterministicEngine(provider="deterministic", model=model, dim=dim)


_REGISTRY: dict[str, EngineFactory] = {
    "fastembed": _fastembed_factory,
    "hash": _hash_factory,
    "deterministic": _deterministic_factory,
}


def register_engine(provider: str, factory: EngineFactory) -> None:
    """Register (or replace) the engine factory for ``provider``.

    Tests use this to add a fixture provider and prove space selection follows
    its descriptor (ND-05) with no code branch keyed to a model name.
    """

    _REGISTRY[provider] = factory


def registered_providers() -> list[str]:
    return sorted(_REGISTRY)


def resolve_engine(provider: str, *, model: str, dim: int) -> EmbeddingEngine:
    """Return the engine for ``provider``.

    An unknown/mistyped provider resolves to the non-semantic fallback engine
    (a distinguishable, excluded-by-default space) rather than raising, so a
    misconfiguration degrades visibly instead of silently comparing garbage
    against real memory (ADR-0052 negative control).
    """

    factory = _REGISTRY.get(provider)
    if factory is None:
        log.warning(
            "unknown embedding provider %r; resolving to the non-semantic "
            "fallback space (excluded from recall by default)",
            provider,
        )
        return NonSemanticFallbackEngine(requested_provider=provider, dim=dim)
    return factory(model=model, dim=dim)


_active: EmbeddingEngine | None = None


def active_engine() -> EmbeddingEngine:
    """The process-wide active engine, derived from the memory config.

    Cached as a singleton so the write path and any read routing agree on the
    same space id within a process. ``reset_active_engine()`` drops it so a
    test can change the configured provider and re-resolve.
    """

    global _active
    if _active is None:
        cfg = get_memory_config()
        _active = resolve_engine(
            cfg.embedding_provider, model=cfg.embedding_model, dim=cfg.embedding_dim
        )
    return _active


def active_space_id() -> str:
    return active_engine().descriptor.space_id


def reset_active_engine() -> None:
    """Test hook — drop the cached active engine so config changes take effect."""

    global _active
    _active = None
