"""The ``EmbeddingEngine`` abstraction (ADR-0052).

Business logic must never name a provider. It asks the registry for the
*active* engine and receives something that satisfies :class:`EmbeddingEngine`:
a thing that can ``embed`` text and can report a :class:`EngineDescriptor` from
which the space id is derived. Swapping ``fastembed`` for another provider is
therefore a registry change, not a change to any caller.

Three implementations ship here:

* :class:`FastEmbedEngine` — the real production engine. It wraps the existing
  ``app.memory.embeddings.FastEmbedProvider`` so the heavy ONNX import stays
  lazy (importing this module never imports ``fastembed``).
* :class:`DeterministicEngine` — a semantic-shaped engine whose vectors are a
  pure function of the text and the engine's ``(model, preprocess_ver)`` seed.
  Two instances with different models occupy different spaces *and* emit
  numerically different vectors, which is exactly what a cross-space test needs
  without downloading a model.
* :class:`NonSemanticFallbackEngine` — what an unknown/mistyped provider name
  resolves to. Its space is non-semantic and *distinguishable* (a distinct
  provider sentinel), so a typo can never make a garbage vector silently
  comparable to a real one (ADR-0052 negative control).
"""

from __future__ import annotations

import hashlib
import math
from typing import Protocol, runtime_checkable

from app.memory.embedding.identity import EngineDescriptor

#: Provider sentinel every unknown/mistyped provider name resolves to. A single
#: fixed value keeps all fallbacks in one non-semantic space that is distinct
#: from every real (semantic) space.
FALLBACK_PROVIDER = "unconfigured"


@runtime_checkable
class EmbeddingEngine(Protocol):
    """A source of vectors that knows which space those vectors belong to."""

    @property
    def descriptor(self) -> EngineDescriptor: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def engine_space_id(engine: EmbeddingEngine) -> str:
    """Convenience: the space id of an engine's descriptor."""

    return engine.descriptor.space_id


# ---------------------------------------------------------------------------
# Real production engine — wraps the existing fastembed provider.
# ---------------------------------------------------------------------------


class FastEmbedEngine:
    """Production engine backed by ``fastembed`` (semantic).

    Wrapping the existing provider keeps the one heavy dependency in one place
    and means this engine inherits its lazy-import behaviour: constructing the
    engine and reading its descriptor never touches the ONNX runtime.
    """

    def __init__(
        self,
        *,
        model: str,
        dim: int,
        normalization: str = "l2",
        preprocess_ver: str = "1",
    ) -> None:
        # Imported here (function scope) so a module import of app.memory.embedding
        # never drags in the provider surface transitively at type-check time.
        from app.memory.embeddings import FastEmbedProvider

        self._provider = FastEmbedProvider(model=model, dim=dim)
        self._descriptor = EngineDescriptor(
            provider="fastembed",
            model=model,
            dim=dim,
            normalization=normalization,
            preprocess_ver=preprocess_ver,
            is_semantic=True,
        )

    @property
    def descriptor(self) -> EngineDescriptor:
        return self._descriptor

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._provider.embed(texts)


# ---------------------------------------------------------------------------
# Deterministic engine — the test-time real-shaped engine.
# ---------------------------------------------------------------------------


def _deterministic_vector(text: str, *, dim: int, seed: str) -> list[float]:
    """A stable L2-normalised vector derived from ``seed`` and ``text``.

    Folding ``seed`` (the engine's model+preprocess identity) into the hash
    means two differently-seeded engines produce *different* vectors for the
    same text — so a cross-space test is not relying on the space id alone; the
    numbers genuinely differ too.
    """

    base = f"{seed}\x00{text}".encode()
    values: list[float] = []
    for i in range(dim):
        digest = hashlib.sha256(base + i.to_bytes(4, "big")).digest()
        number = int.from_bytes(digest[:4], "big")
        values.append((number % 2000 - 1000) / 1000.0)
    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [v / norm for v in values]


class DeterministicEngine:
    """Deterministic, seedable, semantic-shaped engine for tests.

    Not for production retrieval (the vectors carry no real semantics), but it
    is a *first-class* engine: it reports a proper descriptor and occupies a
    real space, so identity, routing and re-index logic can be exercised end to
    end with byte-stable, reproducible vectors and zero external dependencies.
    """

    def __init__(
        self,
        *,
        model: str = "deterministic-v1",
        dim: int = 8,
        normalization: str = "l2",
        preprocess_ver: str = "1",
        is_semantic: bool = True,
        provider: str = "deterministic",
    ) -> None:
        self._descriptor = EngineDescriptor(
            provider=provider,
            model=model,
            dim=dim,
            normalization=normalization,
            preprocess_ver=preprocess_ver,
            is_semantic=is_semantic,
        )
        self._seed = f"{provider}\x00{model}\x00{preprocess_ver}"

    @property
    def descriptor(self) -> EngineDescriptor:
        return self._descriptor

    def embed(self, texts: list[str]) -> list[list[float]]:
        dim = self._descriptor.dim
        return [_deterministic_vector(t, dim=dim, seed=self._seed) for t in texts]


# ---------------------------------------------------------------------------
# Non-semantic fallback — where a mistyped provider lands.
# ---------------------------------------------------------------------------


class NonSemanticFallbackEngine:
    """The space a mistyped/unknown provider name resolves to.

    Deterministic like the hash fallback, but its descriptor advertises the
    fixed :data:`FALLBACK_PROVIDER` sentinel and ``is_semantic=False``, so its
    space id differs from every real engine's. A typo therefore produces a
    *distinguishable, excluded-by-default* space rather than a vector that
    silently compares against real memories.
    """

    def __init__(self, *, requested_provider: str, dim: int) -> None:
        self.requested_provider = requested_provider
        self._descriptor = EngineDescriptor(
            provider=FALLBACK_PROVIDER,
            model="none",
            dim=dim,
            normalization="l2",
            preprocess_ver="1",
            is_semantic=False,
        )

    @property
    def descriptor(self) -> EngineDescriptor:
        return self._descriptor

    def embed(self, texts: list[str]) -> list[list[float]]:
        dim = self._descriptor.dim
        return [_deterministic_vector(t, dim=dim, seed=FALLBACK_PROVIDER) for t in texts]
