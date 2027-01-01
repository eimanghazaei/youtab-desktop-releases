"""Contract tests — removing an Engine or a Provider, as distinct from retiring one.

Why a second verb exists
------------------------
``retire_engine`` sets ``enabled=False`` and clears the approved routes. The row
survives, which is right for an engine that is out of service but still part of
the fleet's history. It is **not** a deletion, and reading it as one is how a
vendor that never issued a working credential stays in the inventory forever —
listed in every console, indistinguishable from one that is merely switched off.

That is not hypothetical. Z.AI was carried for weeks with all five of its
engines ``enabled=False`` and none of them routable, and "delete Z.AI" had no
implementation to call: every path the Registry offered left the records in
place. These tests pin the path that answers it, and the three refusals that
keep it from being a foot-gun.

Nothing is lost by removing. Each revision chains ``previous_digest`` to the one
before it, so a removal is exactly as reconstructible as any other change — it
is recorded in the chain rather than in a surviving row.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from app.engine_registry.contracts import MutationAction, RegistryContractError
from app.engine_registry.mutate import MutationCommandError, run_mutation
from app.engine_registry.registry import REGISTRY_PATH, VersionedEngineRegistry

#: A provider with several engines, used wherever the test needs a removal that
#: must be refused for referential reasons rather than for being unknown.
POPULATED_PROVIDER = "moonshot"
DOOMED_ENGINE = "moonshot.kimi_k2_7_code_highspeed"

#: Currently bound by ``pirouz.v20``. Removing it must be refused.
BOUND_ENGINE = "moonshot.kimi_k3"


@pytest.fixture
def registry_copy(tmp_path: Path) -> Path:
    """A throwaway Registry. No test here may touch the real one."""
    target = tmp_path / "registry.v1.json"
    shutil.copy(REGISTRY_PATH, target)
    return target


def _next(path: Path) -> str:
    major, minor, patch = (
        int(part)
        for part in VersionedEngineRegistry.load(path=path).snapshot.registry_version.split(".")
    )
    return f"{major}.{minor}.{patch + 1}"


def _run(path: Path, action: MutationAction, *, apply: bool = True, **kwargs):
    payload: dict = {
        "path": path,
        "action": action,
        "next_version": _next(path),
        "audit_ref": "owner/test-removal",
        "record": None,
        "retire_engine_id": None,
        "apply": apply,
    }
    payload.update(kwargs)
    return run_mutation(**payload)


def _engine_ids(path: Path) -> set[str]:
    return {e.engine_id for e in VersionedEngineRegistry.load(path=path).snapshot.engines}


def _provider_ids(path: Path) -> set[str]:
    return {p.provider_id for p in VersionedEngineRegistry.load(path=path).snapshot.providers}


# ---------------------------------------------------------------------------
# The distinction the second verb exists to make.
# ---------------------------------------------------------------------------


def test_ct_retire_keeps_the_record_and_remove_does_not(registry_copy) -> None:
    """The whole reason both verbs exist, asserted side by side.

    Written as one test rather than two because the property is the CONTRAST.
    Each half in isolation reads as "the action did something"; together they
    say which action does which thing, which is the question an operator is
    actually asking when they reach for one of them.
    """
    _run(registry_copy, MutationAction.RETIRE_ENGINE, retire_engine_id=DOOMED_ENGINE)
    after_retire = VersionedEngineRegistry.load(path=registry_copy)
    survivor = next(e for e in after_retire.snapshot.engines if e.engine_id == DOOMED_ENGINE)
    assert survivor.enabled is False
    assert survivor.approved_routes == ()

    _run(registry_copy, MutationAction.REMOVE_ENGINE, remove_engine_id=DOOMED_ENGINE)
    assert DOOMED_ENGINE not in _engine_ids(registry_copy)


def test_ct_a_removal_is_reported_as_a_removal_not_as_additive(registry_copy) -> None:
    """The semantic diff must never let a deletion read as an addition.

    ``purely_additive`` is the single field a reviewer checks before approving
    a registry change, so a removal that reported ``True`` there would be worse
    than no diff at all.
    """
    diff = _run(
        registry_copy, MutationAction.REMOVE_ENGINE, remove_engine_id=DOOMED_ENGINE, apply=False
    )
    assert diff["engines"]["removed"] == [DOOMED_ENGINE]
    assert diff["engines"]["added"] == []
    assert diff["purely_additive"] is False
    assert diff["unrelated_records_preserved"] is False


def test_ct_a_removal_preview_writes_nothing(registry_copy) -> None:
    before = registry_copy.read_bytes()
    _run(registry_copy, MutationAction.REMOVE_ENGINE, remove_engine_id=DOOMED_ENGINE, apply=False)
    assert registry_copy.read_bytes() == before


def test_ct_a_removal_chains_the_digest_like_any_other_revision(registry_copy) -> None:
    """What makes a removal recoverable rather than a hole in the record."""
    before = VersionedEngineRegistry.load(path=registry_copy)
    before_digest = before.digest() if hasattr(before, "digest") else None
    _run(registry_copy, MutationAction.REMOVE_ENGINE, remove_engine_id=DOOMED_ENGINE)
    after = VersionedEngineRegistry.load(path=registry_copy)

    assert after.snapshot.revision == before.snapshot.revision + 1
    assert after.snapshot.previous_digest
    if before_digest is not None:
        assert after.snapshot.previous_digest == before_digest


# ---------------------------------------------------------------------------
# Refusals. Each one is a way a removal could quietly break something else.
# ---------------------------------------------------------------------------


def test_ct_removing_an_unknown_engine_is_refused(registry_copy) -> None:
    """A typo must fail loudly, not succeed by removing nothing."""
    with pytest.raises((MutationCommandError, RegistryContractError), match="unknown Engine"):
        _run(registry_copy, MutationAction.REMOVE_ENGINE, remove_engine_id="acme.not-real")


def test_ct_removing_an_engine_a_tier_still_points_at_is_refused(registry_copy) -> None:
    """The refusal that prevents an outage on the NEXT restart.

    The profile catalogue validates its current bindings against the Registry
    when it loads. Removing a bound engine therefore does not fail at the write
    — it fails at the next process start, as a catalogue that will not parse,
    and a running process holds the catalogue in an ``lru_cache``, so the deploy
    that broke it looks healthy for hours. Refusing here turns that into a
    message naming the tier to rebind first.
    """
    with pytest.raises(MutationCommandError) as excinfo:
        _run(registry_copy, MutationAction.REMOVE_ENGINE, remove_engine_id=BOUND_ENGINE)
    assert "pirouz.v20" in str(excinfo.value)
    assert BOUND_ENGINE in _engine_ids(registry_copy), "a refusal must not write"


def test_ct_a_superseded_binding_does_not_block_a_removal() -> None:
    """History must not make an engine immortal.

    Bindings are append-only, so if a SUPERSEDED binding counted, an engine
    would become un-removable the moment any tier pointed at it once — and the
    engines anyone actually wants to remove are precisely the ones that used to
    serve. The shipped catalogue is the proof: Homa was bound to a GLM engine
    before 2026-08-08 and that binding is still in its history, while the engine
    itself is gone and the catalogue loads.
    """
    from app.engine_registry.profiles import LogicalProfileCatalogue

    catalogue = LogicalProfileCatalogue.load()
    registry = VersionedEngineRegistry.load()
    live = {e.engine_id for e in registry.snapshot.engines}

    superseded: set[str] = set()
    for profile in catalogue.snapshot.profiles:
        current = profile.current_binding()
        for binding in profile.bindings:
            if current is not None and binding.binding_version == current.binding_version:
                continue
            superseded.update(binding.engine_ids())

    assert superseded - live, (
        "expected at least one superseded binding naming a removed engine — "
        "without one this test proves nothing"
    )
    # And every CURRENT binding still resolves, which is the half that must hold.
    for profile in catalogue.snapshot.profiles:
        current = profile.current_binding()
        if current is not None:
            assert set(current.engine_ids()) <= live


def test_ct_removing_a_provider_with_engines_is_refused(registry_copy) -> None:
    """Cascading would delete engines the operator never named.

    The entire reason removal is a distinct verb is that what disappears should
    be exactly what was asked for. The refusal lists the engines, so the next
    step is obvious rather than a guess.
    """
    with pytest.raises((MutationCommandError, RegistryContractError)) as excinfo:
        _run(registry_copy, MutationAction.REMOVE_PROVIDER, remove_provider_id=POPULATED_PROVIDER)
    message = str(excinfo.value)
    assert "Engines reference it" in message
    assert BOUND_ENGINE in message
    assert POPULATED_PROVIDER in _provider_ids(registry_copy)


def test_ct_removing_an_unknown_provider_is_refused(registry_copy) -> None:
    with pytest.raises((MutationCommandError, RegistryContractError), match="unknown Provider"):
        _run(registry_copy, MutationAction.REMOVE_PROVIDER, remove_provider_id="acme")


def test_ct_a_provider_can_be_removed_once_nothing_points_at_it(registry_copy) -> None:
    """The order a real decommission runs in: engines first, then the vendor."""
    doomed = [
        e.engine_id
        for e in VersionedEngineRegistry.load(path=registry_copy).snapshot.engines
        if e.provider_id == "anthropic"
    ]
    assert doomed, "fixture assumption: anthropic has engines to clear"
    for engine_id in doomed:
        _run(registry_copy, MutationAction.REMOVE_ENGINE, remove_engine_id=engine_id)
    _run(registry_copy, MutationAction.REMOVE_PROVIDER, remove_provider_id="anthropic")

    assert "anthropic" not in _provider_ids(registry_copy)
    assert not any(engine_id in _engine_ids(registry_copy) for engine_id in doomed)


def test_ct_a_removal_payload_cannot_be_passed_to_a_different_action(registry_copy) -> None:
    """Retire and remove must not be reachable from each other's payload.

    They are one stray keyword apart at the call site and permanently different
    in effect, so the envelope refuses a mutation whose payload does not match
    its verb rather than defaulting to whichever field happens to be set.
    """
    with pytest.raises(MutationCommandError, match="does not match action"):
        _run(
            registry_copy,
            MutationAction.REMOVE_ENGINE,
            retire_engine_id=DOOMED_ENGINE,
            apply=False,
        )
    with pytest.raises(MutationCommandError, match="does not match action"):
        _run(
            registry_copy,
            MutationAction.RETIRE_ENGINE,
            remove_engine_id=DOOMED_ENGINE,
            apply=False,
        )


# ---------------------------------------------------------------------------
# The Owner's actual instruction, pinned against the shipped artifact.
# ---------------------------------------------------------------------------


def test_ct_the_decommissioned_vendor_is_gone_from_the_shipped_registry() -> None:
    """ "Delete Z AI" — asserted where it can be checked rather than described.

    Not a style point. The engines were already ``enabled=False`` and already
    un-routable before the removal, so every observable signal an operator had
    looked the same before and after. The only difference a test can see is
    whether the records exist, which is exactly the difference that was asked
    for.
    """
    registry = VersionedEngineRegistry.load()
    assert not [e for e in registry.snapshot.engines if e.provider_id == "zai"]
    assert "zai" not in {p.provider_id for p in registry.snapshot.providers}
    assert not [e for e in registry.snapshot.engines if e.engine_id.startswith("zai.")]


def test_ct_the_vision_tier_still_has_an_engine_that_can_see() -> None:
    """A name may outlive its vendor; a tier may not outlive its capability.

    Homa was a GLM engine. Removing the vendor without moving the name would
    have left an image-capable tier bound to nothing, which reads as "images
    are supported" right up until somebody attaches one.
    """
    registry = VersionedEngineRegistry.load()
    homa = [
        e
        for e in registry.snapshot.engines
        if e.legacy_projection and e.legacy_projection.product_alias == "Homa"
    ]
    assert len(homa) == 1, "exactly one engine may publish a given public name"
    modalities = [str(m) for m in homa[0].capabilities.modalities]
    assert any(m.endswith("image") for m in modalities)
    # And it is dispatchable: a tier bound to an engine with no adapter raises
    # ExecutorNotRegistered instead of answering.
    assert homa[0].legacy_projection.executor_adapter == "openai_compat"
