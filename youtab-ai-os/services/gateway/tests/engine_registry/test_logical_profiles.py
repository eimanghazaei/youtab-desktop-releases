"""Typed contract, resolver and governed-mutation tests for logical profiles.

The companion to ``tests/engine_bindings``: that suite proves things about the
artifact with no dependencies, this one drives the real contracts, the real
resolver and the real activation journal.

The property under test throughout is one sentence: **replacing the engine
behind a Youtab identity must be invisible to everything above it.** Every test
below is a way for that to be false.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from app.engine_registry import get_engine_registry
from app.engine_registry.activation import EngineActivationService, GovernanceState
from app.engine_registry.contracts import OWNER_IDENTITY, ProvenanceRecord
from app.engine_registry.profiles import (
    PROFILES_PATH,
    BindingContractError,
    DeploymentScope,
    EngineBinding,
    LogicalProfile,
    LogicalProfileCatalogue,
    LogicalProfileCatalogueSnapshot,
    PolicyReferences,
    ProfileMutation,
    ProfileMutationAction,
    ProfileRole,
    ProfileState,
    PublicProfileView,
    SovereigntyConstraint,
    canonical_profiles_bytes,
    get_profile_catalogue,
)
from pydantic import ValidationError

FIXED_TIME = datetime(2026, 8, 1, tzinfo=UTC)
LATER = datetime(2026, 9, 1, tzinfo=UTC)

ECO = "eco.v01"
PIROUZ = "pirouz.v20"
AMOUR = "amour.v03"
ALPHA = "alpha.v06"

#: Still reserved-but-unbound: their provider has not been integrated yet. Used
#: wherever a test needs an identity that exists and resolves to nothing, which
#: Amour and Alpha stopped being once DeepSeek was bound to them.
PIROUZ_V3 = "pirouz.v30"
HOMA_V09 = "homa.v09"

K3 = "moonshot.kimi_k3"
FLASH = "deepseek.v4_flash"
PRO = "deepseek.v4_pro"

#: A registered cloud engine that carries no ``product_alias``, so binding it
#: to an identity does not collide with one the legacy projection already
#: publishes.
#:
#: This was ``openai.gpt_4o`` until the Z.AI decommission on 2026-08-08, when
#: that engine took over the ``Homa`` name and stopped being unaliased. Two of
#: these are needed — one to bind and one to rebind AWAY from — and they must
#: both be aliasless, which is the whole property being exercised.
UNALIASED_CLOUD = "openai.gpt_4o_mini"
SECOND_UNALIASED_CLOUD = "anthropic.claude_sonnet_4_6"

AUDIT = "owner/test/binding"


# ---------------------------------------------------------------------------
# Fixtures.
# ---------------------------------------------------------------------------


@pytest.fixture
def catalogue() -> LogicalProfileCatalogue:
    return LogicalProfileCatalogue.load()


@pytest.fixture
def journal(tmp_path: Path) -> EngineActivationService:
    return EngineActivationService(journal_path=tmp_path / "journal.jsonl")


def _admit(journal: EngineActivationService, engine_id: str) -> None:
    """Walk the whole governed sequence so an engine becomes routable."""

    for state in (
        GovernanceState.OWNER_AUTHORIZATION,
        GovernanceState.CREDENTIAL_INSTALLATION,
        GovernanceState.EVALUATION,
        GovernanceState.RUNTIME_ACTIVATION,
        GovernanceState.ROUTE_ELIGIBILITY,
        GovernanceState.PRODUCTION_ADMISSION,
        GovernanceState.ENABLED,
    ):
        journal.record(
            engine_id=engine_id,
            state=state,
            actor=OWNER_IDENTITY,
            evidence_ref=f"owner/test/{state.value}",
        )


def _bump(version: str) -> str:
    """A version strictly greater than `version`.

    Derived, never hardcoded. Every governed mutation raises the catalogue
    version, so a literal here would fail the next time a tier was legitimately
    rebound — a test asserting the calendar rather than the behaviour. That is
    not hypothetical: binding DeepSeek to Amour and Alpha moved the catalogue
    from 1.0.0 to 1.1.3 and would have broken every mutation test written
    against a literal.
    """

    major, minor, patch = (int(part) for part in version.split("."))
    return f"{major}.{minor}.{patch + 1}"


def _mutation(
    catalogue: LogicalProfileCatalogue,
    action: ProfileMutationAction,
    *,
    profile_id: str,
    next_version: str | None = None,
    **payload: object,
) -> ProfileMutation:
    return ProfileMutation(
        base_revision=catalogue.snapshot.revision,
        next_catalogue_version=next_version or _bump(catalogue.snapshot.catalogue_version),
        action=action,
        actor_identity=OWNER_IDENTITY,
        authenticated=True,
        authorized=True,
        authorization_transition="GovernanceMutation",
        audit_ref=AUDIT,
        profile_id=profile_id,
        **payload,
    )


def _profile(**overrides: object) -> LogicalProfile:
    base: dict[str, object] = {
        "profile_id": "fixture.v01",
        "display_name": "Fixture",
        "display_version": "v0.1",
        "public_label": "Fixture v0.1",
        "role": ProfileRole.GENERAL,
        "state": ProfileState.ENABLED,
        "sovereignty": SovereigntyConstraint(
            deployment_scope=DeploymentScope.CLOUD_PERMITTED,
            data_egress_permitted=True,
        ),
        "policies": PolicyReferences(
            cost_policy_ref="cost:cloud/metered-low",
            quality_policy_ref="quality:tier/fixture",
        ),
        "bindings": (
            EngineBinding(
                binding_version=1,
                primary_engine_id=K3,
                effective_at=FIXED_TIME,
                audit_ref=AUDIT,
            ),
        ),
        "current_binding_version": 1,
        "provenance": ProvenanceRecord(
            source="owner_control_plane",
            source_ref="owner/test/fixture",
            recorded_at=FIXED_TIME,
        ),
    }
    base.update(overrides)
    return LogicalProfile(**base)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# One Brain, and the absence of a second anything.
# ---------------------------------------------------------------------------


def test_one_brain_remains_the_only_selection_authority(
    catalogue: LogicalProfileCatalogue,
) -> None:
    snapshot = catalogue.snapshot
    assert snapshot.one_brain is True
    assert snapshot.selection_authority == "one_brain"
    assert snapshot.binding_authority == "versioned_engine_bindings"
    # The catalogue names the Registry as the physical authority rather than
    # becoming one.
    assert snapshot.physical_inventory_authority == "versioned_engine_registry"
    assert get_engine_registry().snapshot.one_brain is True

    # The literals are pinned by the contract, so a "temporary" second
    # authority cannot be introduced by editing the artifact.
    for field, value in (
        ("one_brain", False),
        ("selection_authority", "binding_resolver"),
        ("physical_inventory_authority", "versioned_engine_bindings"),
    ):
        data = json.loads(canonical_profiles_bytes(snapshot).decode("utf-8"))
        data[field] = value
        with pytest.raises((ValidationError, BindingContractError)):
            LogicalProfileCatalogueSnapshot.model_validate(data)


def test_the_resolver_never_chooses_between_identities(
    catalogue: LogicalProfileCatalogue, journal: EngineActivationService
) -> None:
    """Given an unresolvable identity it returns nothing — not a substitute.

    A resolver that quietly answered with a different tier would be making a
    selection decision, which is the One Brain's job. ``None`` is what keeps
    the caller's existing decision intact.
    """

    _admit(journal, K3)
    admitted = journal.routable_engine_ids()
    assert catalogue.resolve_engine_id(PIROUZ, admitted_engine_ids=admitted) == K3
    # Amour is enabled nowhere and bound to nothing: no fallback, no guess.
    assert catalogue.resolve_engine_id(AMOUR, admitted_engine_ids=admitted) is None
    assert catalogue.resolve(AMOUR, admitted_engine_ids=admitted) is None


def test_an_unknown_profile_fails_closed(catalogue: LogicalProfileCatalogue) -> None:
    with pytest.raises(BindingContractError):
        catalogue.profile("nope.v01")
    with pytest.raises(BindingContractError):
        catalogue.profile_for_label("Nope v0.1")
    with pytest.raises(BindingContractError):
        catalogue.resolve_engine_id("nope.v01", admitted_engine_ids={K3})


# ---------------------------------------------------------------------------
# Logical identity is not a physical engine.
# ---------------------------------------------------------------------------


def test_the_seven_required_identities_exist(
    catalogue: LogicalProfileCatalogue,
) -> None:
    assert {p.public_label for p in catalogue.snapshot.profiles} == {
        "Eco v.01",
        "Amour v0.3",
        "Alpha v0.6",
        "Pirouz v2.0",
        "Pirouz v3",
        "Homa",
        "Homa v0.9",
    }


def test_display_name_and_version_compose_the_public_label() -> None:
    profile = _profile()
    assert profile.public_label == f"{profile.display_name} {profile.display_version}"

    with pytest.raises((ValidationError, BindingContractError)):
        _profile(public_label="Something Else v0.1")

    # A version-less identity is legal — "Homa" has no version today.
    unversioned = _profile(
        profile_id="fixture.plain",
        display_version=None,
        public_label="Fixture",
    )
    assert unversioned.display_version is None


def test_a_public_profile_view_carries_no_provider_model_or_engine(
    catalogue: LogicalProfileCatalogue,
) -> None:
    views = catalogue.public_profiles()
    assert len(views) == len(catalogue.snapshot.profiles)

    # Structural: the type has no field that could hold one.
    assert set(PublicProfileView.model_fields) == {
        "profile_id",
        "display_name",
        "display_version",
        "public_label",
        "role",
        "state",
    }

    registry = get_engine_registry().snapshot
    forbidden = {p.provider_id.lower() for p in registry.providers}
    for engine in registry.engines:
        forbidden |= {
            engine.engine_id.lower(),
            engine.model_id.lower(),
            engine.variant.lower(),
            engine.family.lower(),
        }
    blob = json.dumps([v.model_dump(mode="json") for v in views]).lower()
    for token in forbidden:
        assert token not in blob, f"public profile response leaks {token!r}"


def test_a_display_name_containing_a_provider_is_refused(
    catalogue: LogicalProfileCatalogue,
) -> None:
    """The runtime leak check bites even though the type cannot see prose."""

    poisoned = _profile(
        display_name="Ollama",
        public_label="Ollama v0.1",
        state=ProfileState.INACTIVE,
        bindings=(),
        current_binding_version=None,
    )
    snapshot = LogicalProfileCatalogueSnapshot(
        schema_version="1.0.0",
        catalogue_version="9.0.0",
        revision=1,
        generated_at=FIXED_TIME,
        one_brain=True,
        selection_authority="one_brain",
        binding_authority="versioned_engine_bindings",
        physical_inventory_authority="versioned_engine_registry",
        profiles=(poisoned,),
    )
    with pytest.raises(BindingContractError, match="leaks the physical identifier"):
        LogicalProfileCatalogue(snapshot).public_profiles()


def test_profile_ids_never_collide_with_engine_or_provider_ids(
    catalogue: LogicalProfileCatalogue,
) -> None:
    registry = get_engine_registry().snapshot
    profile_ids = {p.profile_id for p in catalogue.snapshot.profiles}
    assert not profile_ids & {e.engine_id for e in registry.engines}
    assert not profile_ids & {p.provider_id for p in registry.providers}


# ---------------------------------------------------------------------------
# Rebinding: the engine moves, the identity does not.
# ---------------------------------------------------------------------------


def test_binding_replacement_does_not_alter_the_public_identity(
    catalogue: LogicalProfileCatalogue, journal: EngineActivationService
) -> None:
    """Rebinding moves the engine and leaves everything a client can see.

    Asserted RELATIVE to the profile's current binding version rather than
    against a literal. This test used to say ``== 2``, which quietly encoded
    "the shipped catalogue has rebound this identity exactly zero times" — an
    assumption the first real rebind in production broke, for no reason
    connected to what the test is about.
    """
    before = catalogue.profile(PIROUZ)
    _admit(journal, K3)
    _admit(journal, SECOND_UNALIASED_CLOUD)
    admitted = journal.routable_engine_ids()
    assert catalogue.resolve_engine_id(PIROUZ, admitted_engine_ids=admitted) == K3

    rebound = catalogue.apply_mutation(
        _mutation(
            catalogue,
            ProfileMutationAction.REBIND_PROFILE,
            profile_id=PIROUZ,
            primary_engine_id=SECOND_UNALIASED_CLOUD,
            alternate_engine_ids=(K3,),
        ),
        clock=lambda: LATER,
    )
    after = rebound.profile(PIROUZ)

    # The physical engine changed...
    assert rebound.resolve_engine_id(PIROUZ, admitted_engine_ids=admitted) == SECOND_UNALIASED_CLOUD
    assert after.current_binding_version == before.current_binding_version + 1
    assert after.current_binding().primary_engine_id == SECOND_UNALIASED_CLOUD

    # ...and nothing a client can observe did.
    for field in ("profile_id", "display_name", "display_version", "public_label", "role"):
        assert getattr(before, field) == getattr(after, field)
    assert before.state is after.state
    before_view = next(v for v in catalogue.public_profiles() if v.profile_id == PIROUZ)
    after_view = next(v for v in rebound.public_profiles() if v.profile_id == PIROUZ)
    assert before_view == after_view


def test_binding_rollback_restores_the_previous_engine(
    catalogue: LogicalProfileCatalogue, journal: EngineActivationService
) -> None:
    """AMOUR, not PIROUZ: an identity that has been bound exactly once.

    The version arithmetic below only reads clearly from a known starting
    point, and pirouz.v20 stopped being one when the Z.AI decommission rebound
    it. Amour is the same shape of identity — cloud-permitted, one binding —
    so the mechanics being exercised are unchanged.
    """
    _admit(journal, FLASH)
    _admit(journal, SECOND_UNALIASED_CLOUD)
    admitted = journal.routable_engine_ids()

    rebound = catalogue.apply_mutation(
        _mutation(
            catalogue,
            ProfileMutationAction.REBIND_PROFILE,
            profile_id=AMOUR,
            primary_engine_id=SECOND_UNALIASED_CLOUD,
        ),
        clock=lambda: LATER,
    )
    assert rebound.resolve_engine_id(AMOUR, admitted_engine_ids=admitted) == SECOND_UNALIASED_CLOUD

    rolled_back = rebound.apply_mutation(
        _mutation(
            rebound,
            ProfileMutationAction.ROLLBACK_PROFILE,
            profile_id=AMOUR,
        ),
        clock=lambda: LATER,
    )
    profile = rolled_back.profile(AMOUR)

    # The engine that was in force before the rebind is serving again...
    assert rolled_back.resolve_engine_id(AMOUR, admitted_engine_ids=admitted) == FLASH
    assert profile.current_binding().primary_engine_id == FLASH
    assert profile.current_binding().alternate_engine_ids == ()
    # ...as a NEW version, so the history records that a rollback happened
    # rather than a pointer quietly moving backwards.
    assert [b.binding_version for b in profile.bindings] == [1, 2, 3]
    assert profile.current_binding_version == 3
    assert profile.current_binding().rollback_to_binding_version == 2
    # And the public identity survived both moves untouched.
    assert profile.public_label == "Amour v0.3"


def test_rollback_is_refused_when_there_is_nothing_to_roll_back_to(
    catalogue: LogicalProfileCatalogue,
) -> None:
    with pytest.raises(BindingContractError, match="nothing to roll back to"):
        catalogue.apply_mutation(
            _mutation(
                catalogue,
                ProfileMutationAction.ROLLBACK_PROFILE,
                profile_id=AMOUR,
            )
        )
    with pytest.raises(BindingContractError, match="no binding to roll back"):
        catalogue.apply_mutation(
            _mutation(
                catalogue,
                ProfileMutationAction.ROLLBACK_PROFILE,
                profile_id=PIROUZ_V3,
            )
        )


def test_the_rollback_pointer_is_readable_without_performing_one(
    catalogue: LogicalProfileCatalogue,
) -> None:
    assert catalogue.profile(AMOUR).rollback_binding() is None
    rebound = catalogue.apply_mutation(
        _mutation(
            catalogue,
            ProfileMutationAction.REBIND_PROFILE,
            profile_id=AMOUR,
            primary_engine_id=SECOND_UNALIASED_CLOUD,
        ),
        clock=lambda: LATER,
    )
    target = rebound.profile(AMOUR).rollback_binding()
    assert target is not None
    assert target.binding_version == 1
    assert target.primary_engine_id == FLASH


def test_binding_an_engine_does_not_also_offer_it(
    catalogue: LogicalProfileCatalogue, journal: EngineActivationService
) -> None:
    """Attaching an engine and putting a tier in front of users are two acts.

    This is also the shape the DeepSeek work will take: bind ``Alpha v0.6`` to
    its engine in one governed mutation, offer it in a second. Here it is
    rehearsed against an already-registered engine, since PR 2 adds none.
    """

    _admit(journal, UNALIASED_CLOUD)
    admitted = journal.routable_engine_ids()

    bound = catalogue.apply_mutation(
        _mutation(
            catalogue,
            ProfileMutationAction.REBIND_PROFILE,
            profile_id=PIROUZ_V3,
            primary_engine_id=UNALIASED_CLOUD,
        ),
        clock=lambda: LATER,
    )
    assert bound.profile(PIROUZ_V3).current_binding_version == 1
    # Still inactive, so still unresolvable — a binding is not an offer.
    assert bound.profile(PIROUZ_V3).state is ProfileState.INACTIVE
    assert bound.resolve_engine_id(PIROUZ_V3, admitted_engine_ids=admitted) is None

    offered = bound.apply_mutation(
        _mutation(
            bound,
            ProfileMutationAction.SET_PROFILE_STATE,
            profile_id=PIROUZ_V3,
            state=ProfileState.ENABLED,
        ),
        clock=lambda: LATER,
    )
    assert offered.resolve_engine_id(PIROUZ_V3, admitted_engine_ids=admitted) == UNALIASED_CLOUD
    # The public identity was never touched by either mutation.
    assert offered.profile(PIROUZ_V3).public_label == "Pirouz v3"


# ---------------------------------------------------------------------------
# Admission: this path can only narrow.
# ---------------------------------------------------------------------------


def test_an_unadmitted_engine_cannot_be_selected(
    catalogue: LogicalProfileCatalogue, journal: EngineActivationService
) -> None:
    assert journal.routable_engine_ids() == set()
    assert catalogue.resolve_engine_id(PIROUZ, admitted_engine_ids=set()) is None
    # Partially attested is still not admitted.
    journal.record(
        engine_id=K3,
        state=GovernanceState.OWNER_AUTHORIZATION,
        actor=OWNER_IDENTITY,
        evidence_ref="owner/test/partial",
    )
    assert (
        catalogue.resolve_engine_id(PIROUZ, admitted_engine_ids=journal.routable_engine_ids())
        is None
    )


def test_revoking_enabled_makes_the_identity_unresolvable(
    catalogue: LogicalProfileCatalogue, journal: EngineActivationService
) -> None:
    """ "Inactive engine" is a journal fact, and this path honours it."""

    _admit(journal, K3)
    assert (
        catalogue.resolve_engine_id(PIROUZ, admitted_engine_ids=journal.routable_engine_ids()) == K3
    )

    journal.revoke(
        engine_id=K3,
        state=GovernanceState.ENABLED,
        actor=OWNER_IDENTITY,
        reason="pulled from production",
    )
    assert (
        catalogue.resolve_engine_id(PIROUZ, admitted_engine_ids=journal.routable_engine_ids())
        is None
    )


def test_resolution_falls_through_to_an_admitted_alternate(
    catalogue: LogicalProfileCatalogue, journal: EngineActivationService
) -> None:
    """Primary down, alternate admitted: the identity still resolves.

    Not a routing decision — the alternates and their order are stated by the
    binding. This picks the first one the governed journal admits.
    """

    # ECO, not PIROUZ: Pirouz lost its only alternate in the Z.AI decommission,
    # and a fall-through test needs an identity that genuinely declares one.
    alternate = "ollama.qwen2.5-32b"
    _admit(journal, alternate)
    resolution = catalogue.resolve(ECO, admitted_engine_ids=journal.routable_engine_ids())
    assert resolution is not None
    assert resolution.engine_id == alternate
    assert resolution.considered_engine_ids[0] == "ollama.qwen3_5_9b"
    assert alternate in resolution.considered_engine_ids
    assert resolution.public_label == "Eco v.01"
    assert resolution.binding_version == 1


def test_an_inactive_profile_resolves_to_nothing_even_when_admitted(
    catalogue: LogicalProfileCatalogue, journal: EngineActivationService
) -> None:
    _admit(journal, K3)
    admitted = journal.routable_engine_ids()
    deactivated = catalogue.apply_mutation(
        _mutation(
            catalogue,
            ProfileMutationAction.SET_PROFILE_STATE,
            profile_id=PIROUZ,
            state=ProfileState.INACTIVE,
        ),
        clock=lambda: LATER,
    )
    assert deactivated.resolve_engine_id(PIROUZ, admitted_engine_ids=admitted) is None
    assert deactivated.eligible_engine_ids(PIROUZ) == ()


def test_an_unreadable_journal_denies_rather_than_permits(
    catalogue: LogicalProfileCatalogue, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ENGINE_ACTIVATION_JOURNAL", str(tmp_path / "missing.jsonl"))
    assert catalogue.resolve_engine_id(PIROUZ) is None


def test_the_default_admitted_set_comes_from_the_governed_journal(
    catalogue: LogicalProfileCatalogue, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "journal.jsonl"
    monkeypatch.setenv("ENGINE_ACTIVATION_JOURNAL", str(path))
    _admit(EngineActivationService(journal_path=path), K3)
    assert catalogue.resolve_engine_id(PIROUZ) == K3


# ---------------------------------------------------------------------------
# Sovereignty.
# ---------------------------------------------------------------------------


def test_a_local_only_identity_cannot_be_bound_to_a_cloud_engine(
    catalogue: LogicalProfileCatalogue,
) -> None:
    with pytest.raises(BindingContractError, match="sovereignty"):
        catalogue.apply_mutation(
            _mutation(
                catalogue,
                ProfileMutationAction.REBIND_PROFILE,
                profile_id=ECO,
                primary_engine_id=K3,
            )
        )


def test_a_local_only_scope_may_not_permit_egress() -> None:
    with pytest.raises((ValidationError, BindingContractError)):
        SovereigntyConstraint(
            deployment_scope=DeploymentScope.LOCAL_ONLY,
            data_egress_permitted=True,
        )


def test_a_region_constraint_is_enforced_against_the_registry() -> None:
    constrained = _profile(
        profile_id="fixture.region",
        public_label="Fixture v0.1",
        sovereignty=SovereigntyConstraint(
            deployment_scope=DeploymentScope.CLOUD_PERMITTED,
            data_egress_permitted=True,
            permitted_regions=("eu-west",),
        ),
    )
    snapshot = LogicalProfileCatalogueSnapshot(
        schema_version="1.0.0",
        catalogue_version="9.0.0",
        revision=1,
        generated_at=FIXED_TIME,
        one_brain=True,
        selection_authority="one_brain",
        binding_authority="versioned_engine_bindings",
        physical_inventory_authority="versioned_engine_registry",
        profiles=(constrained,),
    )
    with pytest.raises(BindingContractError, match="sovereignty"):
        LogicalProfileCatalogue(snapshot)


# ---------------------------------------------------------------------------
# Fail-closed contract behaviour.
# ---------------------------------------------------------------------------


def test_an_invalid_engine_reference_fails_closed_at_load_and_at_mutation(
    catalogue: LogicalProfileCatalogue,
) -> None:
    ghost = _profile(
        bindings=(
            EngineBinding(
                binding_version=1,
                primary_engine_id="does.not.exist",
                effective_at=FIXED_TIME,
                audit_ref=AUDIT,
            ),
        )
    )
    snapshot = LogicalProfileCatalogueSnapshot(
        schema_version="1.0.0",
        catalogue_version="9.0.0",
        revision=1,
        generated_at=FIXED_TIME,
        one_brain=True,
        selection_authority="one_brain",
        binding_authority="versioned_engine_bindings",
        physical_inventory_authority="versioned_engine_registry",
        profiles=(ghost,),
    )
    with pytest.raises(BindingContractError, match="unknown engine"):
        LogicalProfileCatalogue(snapshot)

    with pytest.raises(BindingContractError, match="unknown engine"):
        catalogue.apply_mutation(
            _mutation(
                catalogue,
                ProfileMutationAction.REBIND_PROFILE,
                profile_id=PIROUZ,
                primary_engine_id="deepseek.v4-flash",
            )
        )


def test_binding_an_engine_already_published_under_another_name_is_refused(
    catalogue: LogicalProfileCatalogue,
) -> None:
    with pytest.raises(BindingContractError, match="already publishes"):
        catalogue.apply_mutation(
            _mutation(
                catalogue,
                ProfileMutationAction.REBIND_PROFILE,
                profile_id="alpha.v06",
                primary_engine_id=K3,
            )
        )


def test_duplicate_profile_ids_and_public_labels_are_rejected() -> None:
    first = _profile()
    twin = _profile()
    with pytest.raises((ValidationError, BindingContractError)):
        LogicalProfileCatalogueSnapshot(
            schema_version="1.0.0",
            catalogue_version="9.0.0",
            revision=1,
            generated_at=FIXED_TIME,
            one_brain=True,
            selection_authority="one_brain",
            binding_authority="versioned_engine_bindings",
            physical_inventory_authority="versioned_engine_registry",
            profiles=(first, twin),
        )

    same_label = _profile(profile_id="fixture.other")
    with pytest.raises((ValidationError, BindingContractError)):
        LogicalProfileCatalogueSnapshot(
            schema_version="1.0.0",
            catalogue_version="9.0.0",
            revision=1,
            generated_at=FIXED_TIME,
            one_brain=True,
            selection_authority="one_brain",
            binding_authority="versioned_engine_bindings",
            physical_inventory_authority="versioned_engine_registry",
            profiles=(first, same_label),
        )


def test_duplicate_binding_versions_are_rejected() -> None:
    duplicate = EngineBinding(
        binding_version=1,
        primary_engine_id=SECOND_UNALIASED_CLOUD,
        effective_at=FIXED_TIME,
        audit_ref=AUDIT,
    )
    with pytest.raises((ValidationError, BindingContractError)):
        _profile(
            bindings=(
                EngineBinding(
                    binding_version=1,
                    primary_engine_id=K3,
                    effective_at=FIXED_TIME,
                    audit_ref=AUDIT,
                ),
                duplicate,
            )
        )


def test_a_binding_must_name_the_version_it_replaces() -> None:
    with pytest.raises((ValidationError, BindingContractError)):
        EngineBinding(
            binding_version=2,
            primary_engine_id=K3,
            effective_at=FIXED_TIME,
            rollback_to_binding_version=None,
            audit_ref=AUDIT,
        )
    with pytest.raises((ValidationError, BindingContractError)):
        EngineBinding(
            binding_version=2,
            primary_engine_id=K3,
            effective_at=FIXED_TIME,
            rollback_to_binding_version=2,
            audit_ref=AUDIT,
        )


def test_an_engine_may_not_appear_twice_in_one_binding() -> None:
    with pytest.raises((ValidationError, BindingContractError)):
        EngineBinding(
            binding_version=1,
            primary_engine_id=K3,
            alternate_engine_ids=(K3,),
            effective_at=FIXED_TIME,
            audit_ref=AUDIT,
        )


def test_an_enabled_profile_must_have_a_current_binding() -> None:
    with pytest.raises((ValidationError, BindingContractError)):
        _profile(state=ProfileState.ENABLED, bindings=(), current_binding_version=None)
    with pytest.raises((ValidationError, BindingContractError)):
        _profile(current_binding_version=7)


def test_policy_references_must_address_their_own_domain() -> None:
    with pytest.raises((ValidationError, BindingContractError)):
        PolicyReferences(cost_policy_ref="quality:tier/x", quality_policy_ref="quality:tier/y")
    with pytest.raises((ValidationError, BindingContractError)):
        PolicyReferences(cost_policy_ref="cost:cloud/x", quality_policy_ref="cost:cloud/y")
    # A raw provider or endpoint cannot masquerade as a policy pointer.
    with pytest.raises((ValidationError, BindingContractError)):
        PolicyReferences(
            cost_policy_ref="https://api.deepseek.com",
            quality_policy_ref="quality:tier/y",
        )


def test_unknown_fields_are_forbidden_everywhere() -> None:
    with pytest.raises(ValidationError):
        _profile(provider_id="deepseek")
    with pytest.raises(ValidationError):
        EngineBinding(
            binding_version=1,
            primary_engine_id=K3,
            effective_at=FIXED_TIME,
            audit_ref=AUDIT,
            base_url="https://api.example.com",
        )


def test_a_mutation_payload_must_match_its_action(
    catalogue: LogicalProfileCatalogue,
) -> None:
    with pytest.raises((ValidationError, BindingContractError)):
        _mutation(
            catalogue,
            ProfileMutationAction.REBIND_PROFILE,
            profile_id=PIROUZ,
        )
    with pytest.raises((ValidationError, BindingContractError)):
        _mutation(
            catalogue,
            ProfileMutationAction.ROLLBACK_PROFILE,
            profile_id=PIROUZ,
            primary_engine_id=K3,
        )
    with pytest.raises((ValidationError, BindingContractError)):
        _mutation(
            catalogue,
            ProfileMutationAction.SET_PROFILE_STATE,
            profile_id=PIROUZ,
            primary_engine_id=K3,
            state=ProfileState.ENABLED,
        )


def test_a_stale_or_non_increasing_mutation_is_refused(
    catalogue: LogicalProfileCatalogue,
) -> None:
    stale = ProfileMutation(
        base_revision=catalogue.snapshot.revision + 5,
        next_catalogue_version="9.0.0",
        action=ProfileMutationAction.SET_PROFILE_STATE,
        actor_identity=OWNER_IDENTITY,
        authenticated=True,
        authorized=True,
        authorization_transition="GovernanceMutation",
        audit_ref=AUDIT,
        profile_id=PIROUZ,
        state=ProfileState.INACTIVE,
    )
    with pytest.raises(BindingContractError, match="stale"):
        catalogue.apply_mutation(stale)

    with pytest.raises(BindingContractError, match="must increase"):
        catalogue.apply_mutation(
            _mutation(
                catalogue,
                ProfileMutationAction.SET_PROFILE_STATE,
                profile_id=PIROUZ,
                next_version=catalogue.snapshot.catalogue_version,
                state=ProfileState.INACTIVE,
            )
        )


# ---------------------------------------------------------------------------
# Determinism.
# ---------------------------------------------------------------------------


def test_the_committed_catalogue_is_canonical(
    catalogue: LogicalProfileCatalogue,
) -> None:
    assert PROFILES_PATH.read_bytes() == canonical_profiles_bytes(catalogue.snapshot)


def test_serialisation_is_stable_across_repeated_dumps(
    catalogue: LogicalProfileCatalogue,
) -> None:
    once = canonical_profiles_bytes(catalogue.snapshot)
    twice = canonical_profiles_bytes(catalogue.snapshot)
    assert once == twice
    reloaded = LogicalProfileCatalogueSnapshot.model_validate(json.loads(once.decode("utf-8")))
    assert canonical_profiles_bytes(reloaded) == once
    assert LogicalProfileCatalogue(reloaded).digest() == catalogue.digest()


def test_a_mutation_chains_the_previous_digest_and_stays_ordered(
    catalogue: LogicalProfileCatalogue,
) -> None:
    before = catalogue.digest()
    after = catalogue.apply_mutation(
        _mutation(
            catalogue,
            ProfileMutationAction.SET_PROFILE_STATE,
            profile_id=PIROUZ,
            state=ProfileState.INACTIVE,
        ),
        clock=lambda: LATER,
    )
    assert after.snapshot.previous_digest == before
    assert after.snapshot.revision == catalogue.snapshot.revision + 1
    ids = [p.profile_id for p in after.snapshot.profiles]
    assert ids == sorted(ids)


def test_a_non_canonical_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "profiles.json"
    value = json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
    path.write_text(json.dumps(value), encoding="utf-8")  # compact, not canonical
    with pytest.raises(BindingContractError, match="not canonical"):
        LogicalProfileCatalogue.load(path=path)
    # Same bytes, canonical form: accepted.
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    expected = LogicalProfileCatalogue.load().snapshot.revision
    assert LogicalProfileCatalogue.load(path=path).snapshot.revision == expected


def test_the_process_wide_catalogue_is_loaded_once(
    catalogue: LogicalProfileCatalogue,
) -> None:
    assert get_profile_catalogue() is get_profile_catalogue()
    assert get_profile_catalogue().digest() == catalogue.digest()


# ---------------------------------------------------------------------------
# Backward compatibility.
# ---------------------------------------------------------------------------


def test_the_legacy_product_alias_projection_still_resolves(
    catalogue: LogicalProfileCatalogue,
) -> None:
    """``product_alias`` remains the compatibility surface, untouched."""

    from app.youtab_chat.model_registry import to_branded_name

    assert to_branded_name("moonshot", "kimi-k3") == "Pirouz v2.0"
    # Homa outlived the vendor that first carried it — see the Z.AI
    # decommission. The name is the Owner's; the engine behind it is a binding.
    assert to_branded_name("openai", "gpt-4o") == "Homa"
    assert to_branded_name("ollama", "qwen3.5:9b") == "Eco v.01"

    # And the catalogue reaches the same identities by the same public strings.
    for label in ("Pirouz v2.0", "Homa", "Eco v.01"):
        assert catalogue.profile_for_label(label).public_label == label


def test_every_bound_engine_agrees_with_its_legacy_alias(
    catalogue: LogicalProfileCatalogue,
) -> None:
    """The CURRENT binding of every identity, checked against the projection.

    Scoped to current bindings for the same reason the catalogue's own
    load-time validator is: a superseded binding names the engine that used to
    serve, and after a decommission that engine is legitimately no longer in
    the registry. Asking the registry about it would fail this test for a
    removal that is exactly what the Owner asked for.
    """
    registry = get_engine_registry()
    for profile in catalogue.snapshot.profiles:
        binding = profile.current_binding()
        if binding is None:
            continue
        for engine_id in binding.engine_ids():
            projection = registry.engine(engine_id).legacy_projection
            alias = projection.product_alias if projection else None
            if alias is not None:
                assert alias == profile.public_label


def test_the_engine_registry_is_still_the_only_inventory_authority(
    catalogue: LogicalProfileCatalogue,
) -> None:
    """Every engine the catalogue names is defined entirely by the Registry."""

    registry = get_engine_registry()
    for profile in catalogue.snapshot.profiles:
        # Current bindings only — a superseded one names the engine that used
        # to serve, and after a decommission that engine is legitimately gone.
        binding = profile.current_binding()
        if binding is None:
            continue
        for engine_id in binding.engine_ids():
            engine = registry.engine(engine_id)
            # The catalogue holds an id; the Registry holds the physics.
            assert engine.engine_id == engine_id
            assert engine.provider_id
            assert engine.capabilities.modalities
    # The catalogue itself stores none of it.
    blob = json.loads(canonical_profiles_bytes(catalogue.snapshot).decode("utf-8"))
    for profile in blob["profiles"]:
        assert set(profile) == {
            "profile_id",
            "display_name",
            "display_version",
            "public_label",
            "role",
            "state",
            "sovereignty",
            "policies",
            "bindings",
            "current_binding_version",
            "provenance",
        }
