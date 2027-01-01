"""The selection policy is Superadmin-controlled configuration, not a constant.

Requirement 7: the Engine choice must come from the runtime Engine registry and
Owner-controlled configuration, mirroring
:mod:`app.youtab_chat.routing_policy` — persisted, versioned, re-read per call.
These tests pin those four properties, plus the one place this module
deliberately diverges from ``routing_policy`` (a malformed file raises rather
than falling back).
"""

from __future__ import annotations

import json

import pytest
from app.core import engine_selection
from app.core.engine_selection import (
    UNCONFIGURED_POLICY,
    CognitivePurpose,
    EngineSelectionError,
    EngineSelectionPolicy,
    load_selection_policy,
    save_selection_policy,
)


def test_an_absent_policy_is_unconfigured_and_assigns_nothing(selection_policy_path) -> None:
    """Absent is the deployed starting state and must not default to anything."""
    assert not selection_policy_path.exists()
    policy = load_selection_policy(path=selection_policy_path)
    assert policy == UNCONFIGURED_POLICY
    for purpose in CognitivePurpose:
        assert policy.engine_id_for(purpose) is None


def test_saving_advances_the_revision_and_the_version(selection_policy_path) -> None:
    first = save_selection_policy(
        EngineSelectionPolicy(inference_engine_id="ollama.qwen3_5_9b"),
        path=selection_policy_path,
    )
    assert first.revision == 2
    assert first.policy_version == "1.0.1"

    second = save_selection_policy(
        first.with_assignment(CognitivePurpose.AGENT_REASONING, "ollama.qwen2.5-coder-14b"),
        path=selection_policy_path,
    )
    assert second.revision == 3
    assert second.policy_version == "1.0.2"
    assert second.inference_engine_id == "ollama.qwen3_5_9b"
    assert second.agent_reasoning_engine_id == "ollama.qwen2.5-coder-14b"


def test_the_policy_is_re_read_on_every_call(selection_policy_path) -> None:
    """No process-lifetime cache.

    An Owner who reassigns a purpose expects the next request to use the new
    Engine. A cache would make the console look broken until somebody restarted
    the container, which is exactly the complaint that put the chat routing order
    into a file in the first place.
    """
    save_selection_policy(
        EngineSelectionPolicy(inference_engine_id="ollama.qwen3_5_9b"),
        path=selection_policy_path,
    )
    assert load_selection_policy(path=selection_policy_path).inference_engine_id == (
        "ollama.qwen3_5_9b"
    )

    save_selection_policy(
        EngineSelectionPolicy(inference_engine_id="ollama.qwen2.5-coder-14b"),
        path=selection_policy_path,
    )
    assert load_selection_policy(path=selection_policy_path).inference_engine_id == (
        "ollama.qwen2.5-coder-14b"
    )


def test_the_written_document_is_deterministic_and_reviewable(selection_policy_path) -> None:
    """Sorted keys and a trailing newline, so a diff of two revisions is readable."""
    save_selection_policy(
        EngineSelectionPolicy(inference_engine_id="ollama.qwen3_5_9b"),
        path=selection_policy_path,
    )
    raw = selection_policy_path.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    document = json.loads(raw)
    assert list(document) == sorted(document)
    assert document["inference_engine_id"] == "ollama.qwen3_5_9b"


def test_an_unknown_purpose_key_is_refused_rather_than_ignored(selection_policy_path) -> None:
    """A typo'd key must not read as a deliberate omission.

    With ``extra="ignore"`` a hand-edited ``inferenc_engine_id`` would parse
    cleanly, assign nothing, and be indistinguishable from an Owner who had not
    configured that purpose yet.
    """
    selection_policy_path.write_text(
        json.dumps({"inferenc_engine_id": "ollama.qwen3_5_9b"}),
        encoding="utf-8",
    )
    with pytest.raises(EngineSelectionError):
        load_selection_policy(path=selection_policy_path)


@pytest.mark.parametrize("bad", ["", "   ", "Ollama.Qwen", "ollama qwen", "a", "-leading-dash"])
def test_a_malformed_engine_id_is_refused(bad) -> None:
    # Pydantic wraps a validator's ValueError in a ValidationError, which is
    # itself a ValueError. Asserting the base class keeps the test honest about
    # what direct construction actually raises; ``load_selection_policy`` is the
    # seam that normalises it to EngineSelectionError, tested below.
    with pytest.raises(ValueError):
        EngineSelectionPolicy(inference_engine_id=bad)


def test_null_is_how_a_purpose_is_unassigned() -> None:
    """``None`` unassigns; a blank string is a refusal. The distinction matters.

    A cleared console field that read as "unassigned" would silently re-enable
    the legacy environment variable for that purpose — a substitution nobody
    asked for.
    """
    policy = EngineSelectionPolicy(inference_engine_id="ollama.qwen3_5_9b")
    cleared = policy.with_assignment(CognitivePurpose.INFERENCE, None)
    assert cleared.inference_engine_id is None
    with pytest.raises(EngineSelectionError):
        policy.with_assignment(CognitivePurpose.INFERENCE, "")


def test_a_malformed_policy_raises_rather_than_falling_back(selection_policy_path) -> None:
    """The deliberate divergence from ``routing_policy.load_policy``.

    Chat's routing policy falls back to a working ladder because failing closed
    would take chat down over a bad edit. These paths had a STUB to fall back to,
    and its answers were indistinguishable from real ones — one of them
    (``MemoryBus.reflect``) wrote them into long-term memory. So a bad edit here
    is an error, not a fallback.
    """
    selection_policy_path.write_text("not json at all", encoding="utf-8")
    with pytest.raises(EngineSelectionError):
        load_selection_policy(path=selection_policy_path)


def test_a_save_can_recover_from_an_unreadable_policy(selection_policy_path) -> None:
    """Refusing to save over a corrupt file would make a bad edit unfixable."""
    selection_policy_path.write_text("{{{", encoding="utf-8")
    saved = save_selection_policy(
        EngineSelectionPolicy(inference_engine_id="ollama.qwen3_5_9b"),
        path=selection_policy_path,
    )
    assert saved.inference_engine_id == "ollama.qwen3_5_9b"
    assert load_selection_policy(path=selection_policy_path) == saved


def test_the_policy_is_immutable_once_built() -> None:
    policy = EngineSelectionPolicy(inference_engine_id="ollama.qwen3_5_9b")
    with pytest.raises(Exception):
        policy.inference_engine_id = "ollama.qwen2.5-coder-14b"


def test_the_write_is_atomic_and_leaves_no_temporary_file(selection_policy_path) -> None:
    """A half-written governance file read by a concurrent request is an outage."""
    save_selection_policy(
        EngineSelectionPolicy(inference_engine_id="ollama.qwen3_5_9b"),
        path=selection_policy_path,
    )
    leftovers = [
        item.name
        for item in selection_policy_path.parent.iterdir()
        if item.name.startswith(".engine-selection-")
    ]
    assert leftovers == []


def test_the_default_path_lives_outside_the_image_tree_when_governance_exists(
    monkeypatch, tmp_path
) -> None:
    """Anything under the application package is discarded by the next rebuild.

    The activation journal already lost every attestation that way once. The
    resolution here mirrors ``routing_policy._resolve_path`` so the two
    governance documents cannot end up on different sides of the volume boundary.
    """
    monkeypatch.setenv("ENGINE_SELECTION_POLICY_PATH", str(tmp_path / "override.json"))
    assert engine_selection._resolve_path() == tmp_path / "override.json"

    monkeypatch.delenv("ENGINE_SELECTION_POLICY_PATH", raising=False)
    governance = tmp_path / "governance"
    governance.mkdir()
    monkeypatch.setattr(engine_selection, "_GOVERNANCE_DIR", governance)
    assert engine_selection._resolve_path() == governance / "engine_selection.v1.json"
