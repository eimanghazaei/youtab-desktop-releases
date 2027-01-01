"""Embedding provider tests — only the deterministic hash fallback runs in CI.

The fastembed provider is exercised in an integration job that has the
disk + bandwidth to download the ONNX model.
"""

from __future__ import annotations

import math

import pytest

from app.memory.embeddings import CachingProvider, HashFallbackProvider


def test_hash_fallback_is_deterministic():
    p = HashFallbackProvider(dim=128)
    a = p.embed(["hello"])[0]
    b = p.embed(["hello"])[0]
    assert a == b


def test_hash_fallback_is_unit_norm():
    p = HashFallbackProvider(dim=64)
    v = p.embed(["any text"])[0]
    norm = math.sqrt(sum(x * x for x in v))
    assert norm == pytest.approx(1.0, abs=1e-6)


def test_hash_fallback_is_not_semantic_flag():
    p = HashFallbackProvider(dim=8)
    assert p.is_semantic is False


def test_caching_provider_returns_correct_results_for_mixed_batch():
    inner = HashFallbackProvider(dim=16)
    cached = CachingProvider(inner, max_entries=100)

    first = cached.embed(["a", "b"])
    second = cached.embed(["b", "c", "a"])  # b and a should hit cache

    # Embeddings for "a" must be the same in both calls.
    assert first[0] == second[2]
    # Embeddings for "b" must be the same in both calls.
    assert first[1] == second[0]
    # "c" was never seen before; deterministic so we can verify against inner.
    assert second[1] == inner.embed(["c"])[0]


def test_local_tokenizer_uses_overflow_offsets_and_rejects_lost_tail():
    from types import SimpleNamespace
    from app.memory.embeddings import FastEmbedProvider
    provider=FastEmbedProvider(model="local-fixture",dim=3)
    tokenized=SimpleNamespace(offsets=[(0,0),(0,5)],overflowing=[SimpleNamespace(offsets=[(6,10)])])
    model=SimpleNamespace(_ensure_tokenizer=lambda:None,tokenizer=SimpleNamespace(encode=lambda *a,**kw:tokenized))
    provider._impl=SimpleNamespace(model=model)
    assert provider.source_spans("alpha beta")==[(0,5),(6,10)]
    with pytest.raises(ValueError,match="lost source tail"):
        provider.source_spans("alpha beta omitted")
    with pytest.raises(RuntimeError,match="non-semantic"):
        CachingProvider(HashFallbackProvider(3),2).source_spans("alpha")
