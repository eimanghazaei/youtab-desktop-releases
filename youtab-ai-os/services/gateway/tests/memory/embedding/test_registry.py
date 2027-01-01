"""Registry: provider-agnostic resolution, data-derived selection, fallback.

ND mapping:
* ND-02 — each engine preserves its own descriptor and yields a distinct space.
* ND-05 — a fixture provider is selected by its descriptor, with no code branch
  keyed to a model name.
"""

from __future__ import annotations

from app.memory.embedding.engine import (
    DeterministicEngine,
    EmbeddingEngine,
    FastEmbedEngine,
    NonSemanticFallbackEngine,
)
from app.memory.embedding.identity import EngineDescriptor
from app.memory.embedding.registry import (
    register_engine,
    reset_active_engine,
    resolve_engine,
)


def test_known_providers_resolve_to_their_engines():
    fe = resolve_engine("fastembed", model="BAAI/bge-small-en-v1.5", dim=384)
    det = resolve_engine("deterministic", model="det-v1", dim=8)
    assert isinstance(fe, FastEmbedEngine)
    assert isinstance(det, DeterministicEngine)
    # ND-02: distinct providers occupy distinct spaces.
    assert fe.descriptor.space_id != det.descriptor.space_id
    assert isinstance(fe, EmbeddingEngine)  # runtime protocol check


def test_engines_preserve_their_native_descriptor():
    """ND-02: the descriptor an engine reports round-trips its own identity."""

    det = DeterministicEngine(model="det-v1", dim=8, preprocess_ver="7")
    d = det.descriptor
    assert d.provider == "deterministic"
    assert d.model == "det-v1"
    assert d.dim == 8
    assert d.preprocess_ver == "7"
    assert d.is_semantic is True


def test_fixture_provider_is_selected_by_its_descriptor(monkeypatch):
    """ND-05: register a fixture provider; selection follows its descriptor.

    No branch anywhere says ``if model == "fixture-model"``; the space id is a
    pure function of whatever descriptor the fixture engine reports.
    """

    class FixtureEngine:
        def __init__(self, *, model: str, dim: int) -> None:
            self._descriptor = EngineDescriptor(
                provider="fixture", model=model, dim=dim, preprocess_ver="fix"
            )

        @property
        def descriptor(self) -> EngineDescriptor:
            return self._descriptor

        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[float(len(t))] * dim for t in texts]

    dim = 4
    register_engine("fixture", lambda *, model, dim: FixtureEngine(model=model, dim=dim))
    try:
        eng = resolve_engine("fixture", model="anything", dim=dim)
        expected = EngineDescriptor(
            provider="fixture", model="anything", dim=dim, preprocess_ver="fix"
        ).space_id
        assert eng.descriptor.space_id == expected
    finally:
        reset_active_engine()


def test_mistyped_provider_falls_back_to_a_distinguishable_nonsemantic_space():
    """ADR negative control: a typo never becomes silently comparable.

    The fallback engine is non-semantic and its space id differs from every real
    engine's, so a misconfiguration degrades visibly instead of ranking garbage
    against real memory.
    """

    real = resolve_engine("fastembed", model="BAAI/bge-small-en-v1.5", dim=384)
    typo = resolve_engine("fastembeed", model="BAAI/bge-small-en-v1.5", dim=384)

    assert isinstance(typo, NonSemanticFallbackEngine)
    assert typo.descriptor.is_semantic is False
    assert typo.descriptor.space_id != real.descriptor.space_id
    # It still produces a vector (so a write does not crash) — just in a space
    # that recall excludes by default.
    assert len(typo.embed(["hello"])[0]) == 384
