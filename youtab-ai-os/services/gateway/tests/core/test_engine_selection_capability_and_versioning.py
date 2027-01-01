"""ADR-0048 completion — typed capability lookup, ordered fallback, immutable
version history, rollback, effective-configuration readback, and fail-visible
refusals.

These reach the REAL resolution path — the Owner selection policy, the versioned
Registry, the append-only activation journal and the model-gateway executor
registry — exactly like the ``tests/core`` suite the fixtures come from, because
the whole point of ADR-0048 is that selection is governed data and not a code
path that merely looks governed.

The two real engines used throughout, both defined in ``registry.v1.json`` and
both executor-bound in the model gateway:

* ``ollama.qwen3_5_9b`` — modality ``text`` only.
* ``openai.gpt_4o``     — modalities ``text`` and ``image``.

That difference is what makes a capability lookup provable against real fleet
data: the text-only engine is refused for ``embedding``/``multimodal``/``voice``
and the image engine resolves for ``multimodal``, with no provider name anywhere
in the decision.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from app.core.engine_selection import (
    CognitivePurpose,
    EngineSelectionPolicy,
    ReasoningEffort,
    load_selection_policy,
    save_selection_policy,
)
from app.core.engine_selection_mutate import (
    SelectionCommandError,
    describe_effective,
    list_history,
    run_assignment,
    run_cognition,
    run_fallback,
    run_rollback,
)
from app.core.engine_selection_resolve import (
    SelectionResolutionError,
    effective_configuration,
    engine_availability,
    resolve_effective,
)

TEXT_ENGINE = "ollama.qwen3_5_9b"
IMAGE_ENGINE = "openai.gpt_4o"


# ---------------------------------------------------------------------------
# Per-purpose assignment resolves the bound engine — not a provider-name branch.
# ---------------------------------------------------------------------------


def test_a_per_purpose_assignment_resolves_the_bound_engine(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    admit_engines(TEXT_ENGINE)
    save_selection_policy(
        EngineSelectionPolicy(inference_engine_id=TEXT_ENGINE), path=selection_policy_path
    )

    resolved = resolve_effective(CognitivePurpose.INFERENCE)
    assert resolved.engine_id == TEXT_ENGINE
    assert resolved.provider_id == "ollama"
    assert resolved.source == "primary"


def test_resolution_follows_the_binding_across_providers(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    """The same purpose resolves to whatever engine it is bound to — including a
    different provider — which is only possible if nothing branches on provider."""
    admit_engines(TEXT_ENGINE, IMAGE_ENGINE)

    save_selection_policy(
        EngineSelectionPolicy(inference_engine_id=TEXT_ENGINE), path=selection_policy_path
    )
    first = resolve_effective(CognitivePurpose.INFERENCE)
    assert (first.engine_id, first.provider_id) == (TEXT_ENGINE, "ollama")

    save_selection_policy(
        EngineSelectionPolicy(inference_engine_id=IMAGE_ENGINE), path=selection_policy_path
    )
    second = resolve_effective(CognitivePurpose.INFERENCE)
    assert (second.engine_id, second.provider_id) == (IMAGE_ENGINE, "openai")


def test_the_resolver_has_no_provider_name_branch_in_its_source() -> None:
    """Structural proof for ND-05: resolution names no provider anywhere.

    A capability lookup that resolved by testing for a specific provider would
    rot as the fleet changes; this asserts the resolver contains no provider
    literal at all, the way the ``get_provider`` source test does for the request
    path.
    """
    from app.core import engine_selection_resolve

    source = Path(engine_selection_resolve.__file__).read_text(encoding="utf-8")
    # A provider-name branch is a provider used as a STRING LITERAL. Checking the
    # quoted forms rather than a bare substring avoids the ``app.youtab_chat``
    # import path (a module name, not a decision) while still catching any
    # ``provider == "openai"`` style branch.
    for provider in ("ollama", "openai", "anthropic", "deepseek", "moonshot", "vllm", "youtab"):
        assert f'"{provider}"' not in source, f"resolution must not name provider {provider!r}"
        assert f"'{provider}'" not in source, f"resolution must not name provider {provider!r}"


# ---------------------------------------------------------------------------
# Typed capability lookup — an incapable engine is refused for a purpose.
# ---------------------------------------------------------------------------


def test_a_text_only_engine_is_refused_for_embedding_at_the_write(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    """The write path fails closed on a capability mismatch, visibly and typed.

    The engine is admitted and bound — so the refusal is unambiguously about
    capability, not admission — and the message names the capability, never the
    engine id (A09).
    """
    admit_engines(TEXT_ENGINE)
    with pytest.raises(SelectionCommandError) as caught:
        run_assignment(
            purpose=CognitivePurpose.EMBEDDING, engine_id=TEXT_ENGINE, apply=True, actor="owner"
        )
    assert "embedding modality" in str(caught.value)
    assert TEXT_ENGINE not in str(caught.value)
    # Nothing was written: the capability gate is before the disk.
    assert not selection_policy_path.exists()


def test_a_text_only_engine_is_refused_for_embedding_at_resolution(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    admit_engines(TEXT_ENGINE)
    policy = EngineSelectionPolicy(embedding_engine_id=TEXT_ENGINE)
    with pytest.raises(SelectionResolutionError) as caught:
        resolve_effective(CognitivePurpose.EMBEDDING, policy=policy)
    assert caught.value.reason == "no_admitted_capable_engine"
    assert caught.value.tried[0]["reason"] == "capability_mismatch"


def test_an_image_engine_resolves_for_multimodal(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    admit_engines(IMAGE_ENGINE)
    save_selection_policy(
        EngineSelectionPolicy(multimodal_engine_id=IMAGE_ENGINE), path=selection_policy_path
    )
    resolved = resolve_effective(CognitivePurpose.MULTIMODAL)
    assert resolved.engine_id == IMAGE_ENGINE
    assert resolved.source == "primary"


# ---------------------------------------------------------------------------
# An unadmitted engine is a visible, typed refusal.
# ---------------------------------------------------------------------------


def test_an_unadmitted_engine_assignment_is_refused_at_the_write(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    admit_engines()  # an empty journal — nothing is admitted
    with pytest.raises(SelectionCommandError) as caught:
        run_assignment(
            purpose=CognitivePurpose.INFERENCE, engine_id=TEXT_ENGINE, apply=True, actor="owner"
        )
    assert "not admitted" in str(caught.value).lower()
    assert not selection_policy_path.exists()


def test_an_unadmitted_engine_is_a_visible_refusal_at_resolution(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    admit_engines()
    policy = EngineSelectionPolicy(inference_engine_id=TEXT_ENGINE)
    with pytest.raises(SelectionResolutionError) as caught:
        resolve_effective(CognitivePurpose.INFERENCE, policy=policy)
    assert caught.value.reason == "no_admitted_capable_engine"
    assert caught.value.tried[0]["reason"] == "not_admitted"


# ---------------------------------------------------------------------------
# Ordered fallback — applied only when the fallback is itself admitted.
# ---------------------------------------------------------------------------


def test_an_admitted_fallback_is_applied_when_the_primary_is_unavailable(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    # Primary IMAGE_ENGINE is not admitted; the fallback TEXT_ENGINE is.
    admit_engines(TEXT_ENGINE)
    policy = EngineSelectionPolicy(inference_engine_id=IMAGE_ENGINE).with_fallback(
        CognitivePurpose.INFERENCE, [TEXT_ENGINE]
    )
    resolved = resolve_effective(CognitivePurpose.INFERENCE, policy=policy)
    assert resolved.engine_id == TEXT_ENGINE
    assert resolved.source == "fallback"


def test_an_unadmitted_fallback_is_not_applied(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    # Neither primary nor fallback is admitted: the well-formed, capable, bound
    # fallback must NOT be applied, because it is not admitted.
    admit_engines()
    policy = EngineSelectionPolicy(inference_engine_id=IMAGE_ENGINE).with_fallback(
        CognitivePurpose.INFERENCE, [TEXT_ENGINE]
    )
    with pytest.raises(SelectionResolutionError) as caught:
        resolve_effective(CognitivePurpose.INFERENCE, policy=policy)
    assert caught.value.reason == "no_admitted_capable_engine"
    reasons = {entry["engine_id"]: entry["reason"] for entry in caught.value.tried}
    assert reasons[TEXT_ENGINE] == "not_admitted"


def test_the_write_path_refuses_an_incapable_fallback(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    admit_engines(TEXT_ENGINE)
    with pytest.raises(SelectionCommandError) as caught:
        run_fallback(
            purpose=CognitivePurpose.EMBEDDING,
            engine_ids=[TEXT_ENGINE],
            apply=True,
            actor="owner",
        )
    assert "embedding modality" in str(caught.value)


# ---------------------------------------------------------------------------
# Version history — a change writes a new immutable version; the old stays.
# ---------------------------------------------------------------------------


def test_a_policy_change_writes_a_new_immutable_version(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    admit_engines(TEXT_ENGINE, IMAGE_ENGINE)
    run_assignment(
        purpose=CognitivePurpose.INFERENCE, engine_id=TEXT_ENGINE, apply=True, actor="alice"
    )
    run_assignment(
        purpose=CognitivePurpose.INFERENCE, engine_id=IMAGE_ENGINE, apply=True, actor="bob"
    )

    history = list_history()
    assert history["count"] == 2
    v1, v2 = history["versions"]
    # The old version is STILL readable, with its own actor and assignment.
    assert v1["actor"] == "alice"
    assert v1["assignments"]["inference"] == TEXT_ENGINE
    assert v2["actor"] == "bob"
    assert v2["assignments"]["inference"] == IMAGE_ENGINE
    # It chains: v2 references v1, and v2 is the active head.
    assert v2["prior_version_ref"] == v1["version_id"]
    assert v2["is_active"] is True
    assert v1["is_active"] is False


def test_the_prior_version_body_survives_a_later_change(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    admit_engines(TEXT_ENGINE, IMAGE_ENGINE)
    run_assignment(
        purpose=CognitivePurpose.INFERENCE, engine_id=TEXT_ENGINE, apply=True, actor="alice"
    )
    run_assignment(
        purpose=CognitivePurpose.INFERENCE, engine_id=IMAGE_ENGINE, apply=True, actor="bob"
    )
    loaded = load_selection_policy(path=selection_policy_path)
    # The immutable snapshot of v1 still says TEXT_ENGINE even though the active
    # body now says IMAGE_ENGINE.
    assert loaded.history[0].snapshot["inference_engine_id"] == TEXT_ENGINE
    assert loaded.inference_engine_id == IMAGE_ENGINE


# ---------------------------------------------------------------------------
# Rollback — a prior version is reactivated atomically, audited, without mutating
# history; a de-admitted version cannot be reactivated (ND-12).
# ---------------------------------------------------------------------------


def test_rollback_reactivates_a_prior_version_without_mutating_history(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    admit_engines(TEXT_ENGINE, IMAGE_ENGINE)
    run_assignment(
        purpose=CognitivePurpose.INFERENCE, engine_id=TEXT_ENGINE, apply=True, actor="alice"
    )
    run_assignment(
        purpose=CognitivePurpose.INFERENCE, engine_id=IMAGE_ENGINE, apply=True, actor="bob"
    )
    versions = list_history()["versions"]
    v1_id = versions[0]["version_id"]
    v2_id = versions[1]["version_id"]

    report = run_rollback(target_version_id=v1_id, apply=True, actor="carol")
    assert report["applied"] is True

    after = list_history()
    # A NEW version was appended; v1 and v2 are untouched and still present.
    assert after["count"] == 3
    assert [v["version_id"] for v in after["versions"][:2]] == [v1_id, v2_id]
    head = after["versions"][2]
    assert head["rolled_back_from"] == v1_id
    assert head["prior_version_ref"] == v2_id
    assert head["actor"] == "carol"
    assert head["is_active"] is True

    # The active policy now resolves to v1's engine.
    assert resolve_effective(CognitivePurpose.INFERENCE).engine_id == TEXT_ENGINE
    # Atomic single-file write: no temp files left behind.
    leftovers = [
        p.name
        for p in selection_policy_path.parent.iterdir()
        if p.name.startswith(".engine-selection-")
    ]
    assert leftovers == []


def test_rollback_is_audited(
    selection_policy_path, admit_engines, no_legacy_provider, caplog
) -> None:
    import logging

    from app.admin import engine_selection_service as service

    admit_engines(TEXT_ENGINE, IMAGE_ENGINE)
    run_assignment(
        purpose=CognitivePurpose.INFERENCE, engine_id=TEXT_ENGINE, apply=True, actor="alice"
    )
    run_assignment(
        purpose=CognitivePurpose.INFERENCE, engine_id=IMAGE_ENGINE, apply=True, actor="bob"
    )
    v1_id = list_history()["versions"][0]["version_id"]

    with caplog.at_level(logging.WARNING):
        service.do_rollback(target_version_id=v1_id, actor="carol@owner", apply=True)

    assert any(
        "outcome=rollback_written" in rec.message and "actor=carol@owner" in rec.message
        for rec in caplog.records
    )


def test_a_de_admitted_version_cannot_be_reactivated(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    """ND-12: rolling back to a version whose engine is no longer admitted refuses."""
    admit_engines(TEXT_ENGINE, IMAGE_ENGINE)
    run_assignment(
        purpose=CognitivePurpose.INFERENCE, engine_id=IMAGE_ENGINE, apply=True, actor="alice"
    )
    run_assignment(
        purpose=CognitivePurpose.INFERENCE, engine_id=TEXT_ENGINE, apply=True, actor="bob"
    )
    v1_id = list_history()["versions"][0]["version_id"]

    # Withdraw admission for IMAGE_ENGINE (v1's engine); TEXT_ENGINE stays admitted.
    admit_engines(TEXT_ENGINE)
    with pytest.raises(SelectionCommandError) as caught:
        run_rollback(target_version_id=v1_id, apply=True, actor="carol")
    assert "cannot be reactivated" in str(caught.value)
    # History was not touched by the refused rollback.
    assert list_history()["count"] == 2


# ---------------------------------------------------------------------------
# Effective-configuration readback matches what selection resolves.
# ---------------------------------------------------------------------------


def test_effective_readback_matches_resolution_including_a_fallback(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    # Primary unavailable, admitted fallback applied — the readback must report
    # the fallback engine, i.e. what resolution actually returns, not the stored
    # primary.
    admit_engines(TEXT_ENGINE)
    save_selection_policy(
        EngineSelectionPolicy(inference_engine_id=IMAGE_ENGINE).with_fallback(
            CognitivePurpose.INFERENCE, [TEXT_ENGINE]
        ),
        path=selection_policy_path,
    )

    resolved = resolve_effective(CognitivePurpose.INFERENCE)
    readback = describe_effective()
    entry = {row["purpose"]: row for row in readback["purposes"]}["inference"]

    assert entry["servable"] is True
    assert entry["engine_id"] == resolved.engine_id == TEXT_ENGINE
    assert entry["source"] == resolved.source == "fallback"


def test_effective_readback_reports_the_cognition_policy(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    admit_engines(TEXT_ENGINE)
    run_assignment(
        purpose=CognitivePurpose.INFERENCE, engine_id=TEXT_ENGINE, apply=True, actor="owner"
    )
    run_cognition(reasoning_effort="high", embedding_space_id="space-v2", apply=True, actor="owner")
    readback = describe_effective()
    assert readback["reasoning_effort"] == "high"
    assert readback["embedding_space_id"] == "space-v2"
    entry = {row["purpose"]: row for row in readback["purposes"]}["inference"]
    assert entry["reasoning_effort"] == "high"


# ---------------------------------------------------------------------------
# Malformed config fails closed — never a stub, never a crash.
# ---------------------------------------------------------------------------


def test_a_malformed_policy_fails_closed_in_resolution(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    admit_engines(TEXT_ENGINE)
    selection_policy_path.write_text("not json at all", encoding="utf-8")
    with pytest.raises(SelectionResolutionError) as caught:
        resolve_effective(CognitivePurpose.INFERENCE)
    assert caught.value.reason == "selection_policy_invalid"


def test_a_malformed_policy_fails_closed_in_the_readback(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    admit_engines(TEXT_ENGINE)
    selection_policy_path.write_text("{ broken", encoding="utf-8")
    readback = effective_configuration()
    assert readback["policy_readable"] is False
    assert all(row["servable"] is False for row in readback["purposes"])
    assert all(row["refusal"] == "selection_policy_invalid" for row in readback["purposes"])


# ---------------------------------------------------------------------------
# Health / availability readback.
# ---------------------------------------------------------------------------


def test_availability_reports_admission_binding_and_eligibility(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    admit_engines(TEXT_ENGINE)  # IMAGE_ENGINE defined+bound but NOT admitted
    report = engine_availability()
    engines = {e["engine_id"]: e for e in report["engines"]}

    text = engines[TEXT_ENGINE]
    assert text["admitted"] is True
    assert text["executor_bound"] is True
    assert text["available"] is True
    # A text-only engine is eligible for text purposes, not for embedding/voice.
    assert "inference" in text["eligible_purposes"]
    assert "embedding" not in text["eligible_purposes"]
    assert "voice" not in text["eligible_purposes"]

    image = engines[IMAGE_ENGINE]
    assert image["admitted"] is False
    assert image["available"] is False
    # Its capabilities still make it eligible for multimodal.
    assert "multimodal" in image["eligible_purposes"]


def test_reasoning_effort_write_refuses_an_unknown_value(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    admit_engines(TEXT_ENGINE)
    with pytest.raises(SelectionCommandError) as caught:
        run_cognition(reasoning_effort="turbo", embedding_space_id=None, apply=True, actor="owner")
    assert "unknown reasoning effort" in str(caught.value)
    # And a legal value is accepted.
    report = run_cognition(
        reasoning_effort=ReasoningEffort.LOW.value,
        embedding_space_id=None,
        apply=True,
        actor="owner",
    )
    assert report["applied"] is True
    assert report["reasoning_effort_after"] == "low"


# ---------------------------------------------------------------------------
# Verification is a real, independently-assignable cognitive purpose (FINAL-B).
# An Owner points the Verifier/Evidence path (ADR-0053/0056) at its own Engine —
# distinct from the one that produced the work, which is the point of an
# independent check — through the same governed control plane every purpose uses.
# ---------------------------------------------------------------------------


def test_verification_is_a_real_assignable_purpose_resolving_to_a_text_engine(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    admit_engines(TEXT_ENGINE)
    save_selection_policy(
        EngineSelectionPolicy(verification_engine_id=TEXT_ENGINE),
        path=selection_policy_path,
    )

    resolved = resolve_effective(CognitivePurpose.VERIFICATION)
    assert resolved.engine_id == TEXT_ENGINE
    assert resolved.provider_id == "ollama"
    assert resolved.source == "primary"


def test_verification_is_fail_closed_when_unassigned(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    """No default verification Engine: an unassigned purpose is a visible refusal,
    never a silent fallback to a legacy default (ADR-0048/0056)."""
    admit_engines(TEXT_ENGINE)
    save_selection_policy(EngineSelectionPolicy(), path=selection_policy_path)

    with pytest.raises(SelectionResolutionError) as caught:
        resolve_effective(CognitivePurpose.VERIFICATION)
    assert "no_engine_assigned" in str(caught.value)


def test_verification_is_assigned_independently_of_agent_reasoning(
    selection_policy_path, admit_engines, no_legacy_provider
) -> None:
    """The verifier must not be forced to be the Engine that produced the work:
    pointing verification at one Engine leaves agent reasoning unassigned, and the
    two are separately governed."""
    admit_engines(TEXT_ENGINE, IMAGE_ENGINE)
    save_selection_policy(
        EngineSelectionPolicy(
            agent_reasoning_engine_id=IMAGE_ENGINE,
            verification_engine_id=TEXT_ENGINE,
        ),
        path=selection_policy_path,
    )

    verification = resolve_effective(CognitivePurpose.VERIFICATION)
    agent = resolve_effective(CognitivePurpose.AGENT_REASONING)
    assert verification.engine_id == TEXT_ENGINE
    assert agent.engine_id == IMAGE_ENGINE
    assert verification.engine_id != agent.engine_id
