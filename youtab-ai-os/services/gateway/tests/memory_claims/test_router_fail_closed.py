"""The extraction Engine is fail-closed and model-neutral (ADR-0068 §2.23/ND-08).

With no selection policy and no legacy provider assigned, resolving the
MEMORY_CLAIM_EXTRACTION purpose raises EngineNotExecutable — there is no stub,
no silent provider fallback, and no hard-coded model. This is the real router
path, not a mock: the claim worker treats this as "optional feature, not
configured" and leaves the source Memory unextracted.
"""

from __future__ import annotations

from pathlib import Path

import pytest


def _force_unconfigured(monkeypatch, tmp_path: Path) -> None:
    import app.core.engine_selection as engine_selection

    monkeypatch.delenv("AI_PROVIDER", raising=False)
    # Point resolution at a policy file that does not exist -> no assignment.
    monkeypatch.setattr(
        engine_selection, "ENGINE_SELECTION_POLICY_PATH", tmp_path / "no_policy.json"
    )


def test_get_provider_raises_engine_not_executable(monkeypatch, tmp_path):
    _force_unconfigured(monkeypatch, tmp_path)
    from app.brain.errors import EngineNotExecutable
    from app.core.router import CognitivePurpose, get_provider

    with pytest.raises(EngineNotExecutable):
        get_provider(CognitivePurpose.MEMORY_CLAIM_EXTRACTION)


def test_router_extractor_propagates_fail_closed(monkeypatch, tmp_path):
    _force_unconfigured(monkeypatch, tmp_path)
    from app.brain.errors import EngineNotExecutable
    from app.memory_claims.extraction.router import RouterExtractor

    with pytest.raises(EngineNotExecutable):
        RouterExtractor().extract("The user prefers dark mode.")


def test_purpose_value_is_the_model_neutral_constant():
    from app.core.router import CognitivePurpose
    from app.memory_claims.config import extraction_purpose_name

    assert CognitivePurpose.MEMORY_CLAIM_EXTRACTION.value == extraction_purpose_name()
    assert extraction_purpose_name() == "memory_claim_extraction"
