"""Embedding providers for the memory subsystem.

The default production provider uses `fastembed` (ONNX runtime, ~80MB,
CPU-friendly). A deterministic hash fallback is provided for environments
where the ONNX models are unavailable (CI containers without disk for the
download, dev sandboxes, etc.). The fallback is **clearly flagged as
non-semantic** so it cannot silently degrade retrieval quality in production.

Adding a provider is a one-method job: implement
``EmbeddingProvider.embed(texts) -> list[list[float]]`` and register it in
``_PROVIDERS``.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import threading
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from typing import Protocol, cast

from app.memory.config import get_memory_config

log = logging.getLogger(__name__)


class EmbeddingProvider(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...

    def source_spans(self, text: str) -> list[tuple[int,int]]: ...

    @property
    def is_semantic(self) -> bool:
        """True if this provider produces semantically meaningful embeddings.

        Used to refuse certain production operations when only the hash
        fallback is available, and to surface a warning in observability.
        """
        ...


# ---------------------------------------------------------------------------


class _TextEmbeddingLike(Protocol):
    """Structural type for the one fastembed method this module calls.

    fastembed is an optional dependency, so it cannot be imported at module
    scope for typing. Declaring the shape we actually use keeps `_impl`
    strongly typed at the call site without a broad `Any`.
    """

    def embed(self, texts: list[str]) -> Iterable[Sequence[float]]: ...


class FastEmbedProvider:
    """Default production provider — wraps the ``fastembed`` library.

    Defers the heavy import to first use so the gateway can boot without the
    model being warm. The model is ~80MB; first call downloads + caches.
    """

    name = "fastembed"
    is_semantic = True

    def __init__(self, model: str, dim: int) -> None:
        self.model = model
        self.dim = dim
        # fastembed.TextEmbedding, imported lazily in _ensure(). Typed as
        # `object | None` (not Any) so the attribute cannot silently absorb
        # arbitrary access; the one real use is narrowed in embed().
        self._impl: object | None = None

    def _ensure(self) -> None:
        if self._impl is not None:
            return
        try:
            import onnxruntime
            onnxruntime.disable_telemetry_events()
            from fastembed import TextEmbedding  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "fastembed is not installed. Either `pip install fastembed` or set "
                "MEMORY_EMBEDDING_PROVIDER=hash for a (non-semantic) fallback."
            ) from exc
        options = {}
        if os.environ.get("MEMORY_EMBEDDING_LOCAL_ONLY", "").lower() in {"1", "true"}:
            options["local_files_only"] = True
        self._impl = TextEmbedding(model_name=self.model, **options)

    def source_spans(self, text: str) -> list[tuple[int,int]]:
        """Use this exact local model tokenizer, including all overflow segments.

        Offsets address the canonical source text; chunks are only projections.
        Never silently truncate a document to the embedding model's128tokens.
        """
        if not text or len(text)>200000:
            raise ValueError("document text bounds")
        self._ensure()
        model=getattr(self._impl,"model",None)
        if model is None:raise RuntimeError("local source tokenizer unavailable")
        model._ensure_tokenizer()
        encoded=model.tokenizer.encode(text,add_special_tokens=False)
        spans=[]
        for part in [encoded,*encoded.overflowing]:
            offsets=[(a,b) for a,b in part.offsets if b>a]
            for i in range(0,len(offsets),96):
                group=offsets[i:i+96]
                spans.append((group[0][0],group[-1][1]))
        spans=sorted(set(spans))
        if not spans or len(spans)>2048:
            raise ValueError("document chunk capacity exceeded")
        if text[spans[-1][1]:].strip():
            raise ValueError("document tokenizer lost source tail")
        return spans

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self._ensure()
        assert self._impl is not None
        impl = cast("_TextEmbeddingLike", self._impl)
        out = list(impl.embed(texts))
        return [list(map(float, v)) for v in out]


# ---------------------------------------------------------------------------


class HashFallbackProvider:
    """Deterministic non-semantic fallback.

    Produces an L2-normalised pseudo-vector from sha256 of the text. Useful
    for CI, tests, and offline boot. **Never** rely on this in production:
    cosine similarity between any two distinct strings is essentially noise.

    The bus exposes ``provider.is_semantic`` so callers (and observability)
    can refuse semantically-meaningful work when this provider is active.
    """

    name = "hash"
    is_semantic = False

    def __init__(self, dim: int) -> None:
        self.dim = dim

    def source_spans(self, text: str) -> list[tuple[int,int]]:
        raise RuntimeError("non-semantic fallback cannot index document sources")

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            seed = text.encode("utf-8")
            values: list[float] = []
            for i in range(self.dim):
                digest = hashlib.sha256(seed + i.to_bytes(4, "big")).digest()
                number = int.from_bytes(digest[:4], "big")
                values.append((number % 2000 - 1000) / 1000.0)
            norm = math.sqrt(sum(v * v for v in values)) or 1.0
            out.append([v / norm for v in values])
        return out


# ---------------------------------------------------------------------------


class CachingProvider:
    """Wraps any provider with an in-memory LRU cache.

    Many callsites (chat completions, agent steps) embed the same query
    repeatedly. The cache is bounded in *entries*, not bytes, but each entry
    is at most ``dim * 8`` bytes so the bound is good enough for now.
    """

    is_semantic = True  # delegated below

    def __init__(self, inner: EmbeddingProvider, max_entries: int) -> None:
        self._inner = inner
        self._work_lock=threading.RLock()
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._max = max_entries
        self.is_semantic = inner.is_semantic
        self.dim = inner.dim
        self.name = f"cached({inner.name})"

    def source_spans(self, text: str) -> list[tuple[int,int]]:
        with self._work_lock:
            return self._inner.source_spans(text)

    def embed(self, texts: list[str]) -> list[list[float]]:
        with self._work_lock:
            return self._embed(texts)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        # Single-pass: collect cache misses, embed in one batch, splice back.
        result: list[list[float] | None] = [None] * len(texts)
        misses_idx: list[int] = []
        misses_text: list[str] = []
        for i, t in enumerate(texts):
            cached = self._cache.get(t)
            if cached is not None:
                self._cache.move_to_end(t)
                result[i] = cached
            else:
                misses_idx.append(i)
                misses_text.append(t)
        if misses_text:
            fresh = self._inner.embed(misses_text)
            for idx, text, vec in zip(misses_idx, misses_text, fresh, strict=True):
                self._cache[text] = vec
                result[idx] = vec
                if len(self._cache) > self._max:
                    self._cache.popitem(last=False)
        return [v for v in result if v is not None]


# ---------------------------------------------------------------------------


_PROVIDERS = {
    "fastembed": FastEmbedProvider,
    "hash": HashFallbackProvider,
}


_singleton: EmbeddingProvider | None = None


def get_embedding_provider() -> EmbeddingProvider:
    """Return the configured embedding provider as a process-wide singleton.

    Falls back to the hash provider with a loud warning if the configured
    provider raises on instantiation.
    """
    global _singleton
    if _singleton is not None:
        return _singleton

    cfg = get_memory_config()
    base: EmbeddingProvider
    if cfg.embedding_provider == "fastembed":
        base = FastEmbedProvider(model=cfg.embedding_model, dim=cfg.embedding_dim)
    elif cfg.embedding_provider == "hash":
        base = HashFallbackProvider(dim=cfg.embedding_dim)
    else:
        log.warning(
            "Unknown MEMORY_EMBEDDING_PROVIDER=%r; using hash fallback (non-semantic).",
            cfg.embedding_provider,
        )
        base = HashFallbackProvider(dim=cfg.embedding_dim)

    _singleton = CachingProvider(base, max_entries=cfg.embedding_cache_size)

    if not _singleton.is_semantic:
        log.warning(
            "Memory embeddings are NON-SEMANTIC (provider=%s). Production retrieval "
            "quality will be effectively random until a real provider is configured.",
            base.name,
        )
    return _singleton


def reset_embedding_provider() -> None:
    """Test hook — drops the singleton so tests can swap config."""
    global _singleton
    _singleton = None
