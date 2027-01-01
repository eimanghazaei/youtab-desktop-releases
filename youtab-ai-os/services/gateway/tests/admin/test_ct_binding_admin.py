"""Contract tests — the Owner console can say which engine answers as which tier.

``Amour v0.3`` is a product identity. Which engine answers to that name used to
live in ``profiles.v1.json``, so changing it meant a commit and a deploy. These
pin the console path that replaces that, and — more importantly — pin that the
console inherits every refusal the governed mutation already enforces.

The catalogue is copied to a temp file per test, so nothing here can rewrite a
real deployment's bindings.
"""

from __future__ import annotations

import shutil

import pytest
from app.admin import binding_service as svc
from app.engine_registry import profiles as profiles_mod
from app.engine_registry.profiles import PROFILES_PATH, LogicalProfileCatalogue

#: Rebind target, chosen deliberately: gpt-4o carries NO product alias.
#:
#: The catalogue refuses to bind an engine that already publishes one — one
#: engine, one public name — which the first draft of this file discovered by
#: trying to point Amour at kimi-k3 and being told it already answers as
#: "Pirouz v2.0". That refusal is pinned below rather than worked around.
CLOUD_ENGINE = "deepseek.v4_flash"
#: Aliasless, so binding it does not collide with a name already published.
#: ``openai.gpt_4o`` filled this role until it took over "Homa" on 2026-08-08.
OTHER_CLOUD_ENGINE = "openai.gpt_4o_mini"
LOCAL_ENGINE = "ollama.qwen3_5_9b"
#: Already published as "Pirouz v2.0".
ALIASED_ENGINE = "moonshot.kimi_k3"

CLOUD_PROFILE = "amour.v03"
LOCAL_PROFILE = "eco.v01"


@pytest.fixture(autouse=True)
def catalogue(tmp_path, monkeypatch):
    """Point every write at a copy. The real catalogue is never touched."""
    path = tmp_path / "profiles.v1.json"
    shutil.copyfile(PROFILES_PATH, path)
    monkeypatch.setattr(profiles_mod, "PROFILES_PATH", path)
    monkeypatch.setattr(svc, "PROFILES_PATH", path)
    return path


def _binding(profile_id: str, path) -> str | None:
    profile = LogicalProfileCatalogue.load(path=path).profile(profile_id)
    current = profile.current_binding()
    return current.primary_engine_id if current else None


# ---------------------------------------------------------------------------
# Reads.
# ---------------------------------------------------------------------------


def test_ct_every_tier_reports_the_engine_behind_it() -> None:
    """The console's central question, answered without naming a file."""
    result = svc.list_bindings()
    by_id = {p["profile_id"]: p for p in result["profiles"]}

    assert by_id[CLOUD_PROFILE]["public_label"] == "Amour v0.3"
    assert by_id[CLOUD_PROFILE]["primary_engine_id"] == CLOUD_ENGINE
    assert by_id[CLOUD_PROFILE]["bound_model_id"], "the bound model must be reported"
    assert result["catalogue_version"], "the console must show which revision it is editing"


def test_ct_candidates_exclude_pairings_the_governed_path_would_refuse() -> None:
    """A dropdown that offers an illegal choice only produces a refusal later.

    Sovereignty is checked at mutation time: a local-only identity cannot take a
    cloud engine. Filtering the candidate list here means the form offers only
    what will actually be accepted, and the filter is derived by ASKING the
    catalogue rather than by re-implementing its rule.
    """
    by_id = {p["profile_id"]: p for p in svc.list_bindings()["profiles"]}

    local_candidates = by_id[LOCAL_PROFILE]["candidate_engine_ids"]
    assert LOCAL_ENGINE in local_candidates
    assert CLOUD_ENGINE not in local_candidates, (
        "a local-only tier must not be offered a cloud engine — the mutation "
        "would refuse it, so the console must not suggest it"
    )


# ---------------------------------------------------------------------------
# Writes.
# ---------------------------------------------------------------------------


def test_ct_preview_reports_the_change_without_making_it(catalogue) -> None:
    before = _binding(CLOUD_PROFILE, catalogue)
    result = svc.rebind(
        profile_id=CLOUD_PROFILE,
        primary_engine_id=OTHER_CLOUD_ENGINE,
        alternate_engine_ids=[],
        actor="owner@youtab.io",
        apply=False,
    )
    assert result["applied"] is False
    assert _binding(CLOUD_PROFILE, catalogue) == before, "a preview must not write"


def test_ct_a_rebind_changes_which_engine_answers_as_that_tier(catalogue) -> None:
    """The capability the console exists for."""
    svc.rebind(
        profile_id=CLOUD_PROFILE,
        primary_engine_id=OTHER_CLOUD_ENGINE,
        alternate_engine_ids=[],
        actor="owner@youtab.io",
        apply=True,
    )
    assert _binding(CLOUD_PROFILE, catalogue) == OTHER_CLOUD_ENGINE


def test_ct_the_catalogue_version_advances_on_every_write(catalogue) -> None:
    """Monotonic by construction, not by an operator typing a semver.

    The mutation refuses a version that does not increase, so the console
    computes the next one. Two people inventing versions in a form field is how
    you get a collision that looks like a stale write.
    """
    before = svc.list_bindings()["catalogue_version"]
    svc.rebind(
        profile_id=CLOUD_PROFILE,
        primary_engine_id=OTHER_CLOUD_ENGINE,
        alternate_engine_ids=[],
        actor="owner@youtab.io",
        apply=True,
    )
    after = svc.list_bindings()["catalogue_version"]
    assert after != before
    assert [int(x) for x in after.split(".")] > [int(x) for x in before.split(".")]


def test_ct_a_rebind_onto_an_unknown_engine_is_refused(catalogue) -> None:
    """The Engine Registry is the only authority on what an engine is."""
    with pytest.raises(svc.BindingAdminError):
        svc.rebind(
            profile_id=CLOUD_PROFILE,
            primary_engine_id="acme.not-a-real-engine",
            alternate_engine_ids=[],
            actor="owner@youtab.io",
            apply=True,
        )
    assert _binding(CLOUD_PROFILE, catalogue) == CLOUD_ENGINE, "a refusal must not write"


def test_ct_sovereignty_is_enforced_through_the_console(catalogue) -> None:
    """A local-only identity cannot be pointed at a cloud engine.

    This is the refusal that matters most: the profile's deployment scope is a
    data-residency promise, and a console able to break it would make that
    promise a suggestion.
    """
    with pytest.raises(svc.BindingAdminError):
        svc.rebind(
            profile_id=LOCAL_PROFILE,
            primary_engine_id=CLOUD_ENGINE,
            alternate_engine_ids=[],
            actor="owner@youtab.io",
            apply=True,
        )
    assert _binding(LOCAL_PROFILE, catalogue) == LOCAL_ENGINE


def test_ct_binding_an_engine_does_not_offer_the_tier(catalogue) -> None:
    """Two decisions, two audit lines.

    Attaching an engine and putting the tier in front of users are separate,
    and collapsing them is how a half-configured tier reaches production. A
    rebind must leave the tier's state exactly as it found it.
    """
    before = {p["profile_id"]: p["state"] for p in svc.list_bindings()["profiles"]}
    svc.rebind(
        profile_id=CLOUD_PROFILE,
        primary_engine_id=OTHER_CLOUD_ENGINE,
        alternate_engine_ids=[],
        actor="owner@youtab.io",
        apply=True,
    )
    after = {p["profile_id"]: p["state"] for p in svc.list_bindings()["profiles"]}
    assert after == before


def test_ct_a_tier_can_be_retired_and_brought_back(catalogue) -> None:
    """The second decision, exercised on its own."""
    svc.set_state(profile_id=CLOUD_PROFILE, state="inactive", actor="owner@youtab.io", apply=True)
    states = {p["profile_id"]: p["state"] for p in svc.list_bindings()["profiles"]}
    assert states[CLOUD_PROFILE] == "inactive"

    svc.set_state(profile_id=CLOUD_PROFILE, state="enabled", actor="owner@youtab.io", apply=True)
    states = {p["profile_id"]: p["state"] for p in svc.list_bindings()["profiles"]}
    assert states[CLOUD_PROFILE] == "enabled"


def test_ct_an_unknown_profile_state_is_refused_with_the_legal_set() -> None:
    with pytest.raises(svc.BindingAdminError) as excinfo:
        svc.set_state(
            profile_id=CLOUD_PROFILE, state="switched_on", actor="owner@youtab.io", apply=True
        )
    assert "enabled" in str(excinfo.value)


def test_ct_the_console_never_returns_a_provider_or_model_name_as_a_tier_label() -> None:
    """ADR-0020 Layer 1 holds even on an Owner surface.

    The console legitimately shows engine ids — that is what it is for — but a
    tier's PUBLIC LABEL is a product name and must stay one, because the same
    string is what a user sees.
    """
    forbidden = ("deepseek", "moonshot", "zai", "glm", "kimi", "qwen", "ollama", "gpt")
    for profile in svc.list_bindings()["profiles"]:
        lowered = profile["public_label"].lower()
        for token in forbidden:
            assert token not in lowered, f"{profile['public_label']!r} leaks {token!r}"


def test_ct_an_engine_that_already_has_a_public_name_cannot_take_a_second(catalogue) -> None:
    """One engine, one public name.

    Found by writing this file: pointing Amour at kimi-k3 is refused because
    that engine already publishes "Pirouz v2.0". The rule matters more than it
    looks — two tiers backed by one engine would make the tier names a
    fiction, and a user picking between them would be choosing between two
    labels for the same thing.
    """
    with pytest.raises(svc.BindingAdminError) as excinfo:
        svc.rebind(
            profile_id=CLOUD_PROFILE,
            primary_engine_id=ALIASED_ENGINE,
            alternate_engine_ids=[],
            actor="owner@youtab.io",
            apply=True,
        )
    assert "Pirouz" in str(excinfo.value)
    assert _binding(CLOUD_PROFILE, catalogue) == CLOUD_ENGINE


def test_ct_the_candidate_list_already_excludes_that_engine() -> None:
    """The console must not offer what the mutation will refuse.

    Same property as the sovereignty test above, and the reason the candidate
    list is derived by ASKING the catalogue instead of by re-deriving its rules:
    this refusal was not one I knew about, and the filter handled it anyway.
    """
    by_id = {p["profile_id"]: p for p in svc.list_bindings()["profiles"]}
    assert ALIASED_ENGINE not in by_id[CLOUD_PROFILE]["candidate_engine_ids"]
    assert OTHER_CLOUD_ENGINE in by_id[CLOUD_PROFILE]["candidate_engine_ids"]
