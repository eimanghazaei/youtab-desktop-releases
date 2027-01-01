"""Governance fixtures for the Engine-resolution tests.

These tests must reach the real resolution path — Owner selection policy, the
versioned Registry, the append-only activation journal and the model-gateway
executor registry — because the defect they cover was precisely a path that
looked governed and was not. So nothing here fakes ``get_provider``; the
fixtures build a real journal and a real policy file on disk and let the
production code read them.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from app.engine_registry.activation import GovernanceState
from app.engine_registry.contracts import OWNER_IDENTITY

#: Engines that exist in ``registry.v1.json`` AND have an executor bound in the
#: model-gateway registry. Both halves matter: admission without a binding is
#: refused, and that refusal has its own test.
#:
#: Exposed as fixtures rather than imported across test modules — ``tests/core``
#: is not a package, and adding an ``__init__.py`` to it would change collection
#: for the four suites already living there.
_ADMITTABLE_ENGINE = "ollama.qwen3_5_9b"
_SECOND_ADMITTABLE_ENGINE = "ollama.qwen2.5-coder-14b"


@pytest.fixture
def admittable_engine() -> str:
    return _ADMITTABLE_ENGINE


@pytest.fixture
def second_admittable_engine() -> str:
    return _SECOND_ADMITTABLE_ENGINE


def _attestation(engine_id: str, state: GovernanceState) -> str:
    return json.dumps(
        {
            "engine_id": engine_id,
            "state": state.value,
            "value": True,
            "actor": OWNER_IDENTITY,
            "recorded_at": "2026-08-17T00:00:00+00:00",
            "evidence_ref": "test/engine-resolution",
            "reason": "",
        },
        sort_keys=True,
    )


@pytest.fixture
def admit_engines(tmp_path: pytest.TempPathFactory, monkeypatch) -> Callable[..., Path]:
    """Write a real activation journal admitting the named engines.

    All seven governance states are attested for each engine, because
    ``is_routable`` is the derived conjunction of all seven and a partial
    attestation is (correctly) not routable. Writing the journal rather than
    stubbing ``routable_engine_ids`` keeps the admission half of the resolution
    chain under test.
    """
    base = Path(str(tmp_path))

    def _admit(*engine_ids: str) -> Path:
        journal = base / "engine_activation_journal.jsonl"
        lines = [
            _attestation(engine_id, state) for engine_id in engine_ids for state in GovernanceState
        ]
        journal.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        monkeypatch.setenv("ENGINE_ACTIVATION_JOURNAL", str(journal))
        return journal

    return _admit


@pytest.fixture
def selection_policy_path(tmp_path, monkeypatch) -> Path:
    """Point the selection policy at a path that does not exist yet.

    Absent is the deployed starting state, and it must fail closed rather than
    default to anything. ``load_selection_policy`` reads the module global at
    call time, so redirecting it here redirects every production caller.
    """
    from app.core import engine_selection

    target = Path(str(tmp_path)) / "engine_selection.v1.json"
    monkeypatch.setattr(engine_selection, "ENGINE_SELECTION_POLICY_PATH", target)
    return target


@pytest.fixture
def no_legacy_provider(monkeypatch) -> None:
    """Remove ``AI_PROVIDER`` so the compatibility path cannot mask a refusal."""
    monkeypatch.delenv("AI_PROVIDER", raising=False)
