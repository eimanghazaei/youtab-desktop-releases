"""Contract tests — the Owner can add, name and remove an engine from the console.

The three things the Owner asked for by number, and what each one had to do to
be real rather than decorative:

1. **Add an engine with its API.** The pre-existing "add engine" routes write a
   separate runtime store that routing never reads, so an engine added there
   could be listed, toggled and described, and would never take a request. These
   pin that the new path writes the governed Registry record AND the provider
   connection, which are the two things routing actually consults.

2. **Name the model.** Routing resolves tiers by
   ``legacy_projection.product_alias``. Setting the profile catalogue's label,
   or the introduction prose, moves nothing. These pin the field that moves
   traffic, and the two refusals that keep a name honest.

3. **Remove.** Delegated to the governed mutation, so the refusals are the same
   ones the command line gives.

Every test redirects the Registry and the connections file to a temp copy. None
of them can touch a real deployment.
"""

from __future__ import annotations

import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from app.admin import registry_service as svc
from app.engine_registry import connections as connections_mod
from app.engine_registry import registry as registry_mod
from app.engine_registry.registry import REGISTRY_PATH, VersionedEngineRegistry

NEW_PROVIDER = "acme"
NEW_ENGINE = "acme.thinker_1"
EXISTING_ENGINE = "moonshot.kimi_k2_7_code_highspeed"
#: Currently bound by ``pirouz.v20`` and published as "Pirouz v2.0".
BOUND_ENGINE = "moonshot.kimi_k3"


@pytest.fixture(autouse=True)
def sandbox(tmp_path: Path, monkeypatch):
    """Redirect every file this module writes. The real ones are never touched."""
    registry = tmp_path / "registry.v1.json"
    shutil.copy(REGISTRY_PATH, registry)
    monkeypatch.setattr(registry_mod, "REGISTRY_PATH", registry)
    monkeypatch.setattr(svc, "REGISTRY_PATH", registry)

    connections = tmp_path / "connections.v1.json"
    monkeypatch.setattr(connections_mod, "CONNECTIONS_PATH", connections)

    # The service re-reads through the module-level loader, which caches.
    registry_mod.get_engine_registry.cache_clear()

    def _load(path=None, **kwargs):
        return VersionedEngineRegistry.load(path=path or registry, **kwargs)

    monkeypatch.setattr(svc, "_fresh_registry", lambda: _load())
    yield registry
    registry_mod.get_engine_registry.cache_clear()


def _add(**overrides):
    payload = {
        "engine_id": NEW_ENGINE,
        "provider_id": NEW_PROVIDER,
        "model_id": "thinker-1",
        "base_url": "https://api.acme.example/v1",
        "auth_env_var": "ACME_API_KEY",
        "actor": "owner@youtab.io",
        "apply": True,
    }
    payload.update(overrides)
    return svc.add_engine(**payload)


# ---------------------------------------------------------------------------
# Capability 1 — add an engine WITH its API.
# ---------------------------------------------------------------------------


def test_ct_adding_an_engine_writes_both_the_record_and_the_connection(sandbox) -> None:
    """The two halves of "add an engine with its API", checked separately.

    Registering the inventory row without the connection is the state the old
    console could reach: an engine that exists, can be named, activated and
    bound, and has nowhere to send a request. Both must land or the capability
    is not the one that was asked for.
    """
    result = _add()
    assert result["applied"] is True
    assert result["provider_created"] is True

    registry = VersionedEngineRegistry.load(path=sandbox)
    engine = next(e for e in registry.snapshot.engines if e.engine_id == NEW_ENGINE)
    assert engine.provider_id == NEW_PROVIDER
    # The provider's OWN model name goes on the wire verbatim.
    assert engine.variant == "thinker-1"

    connection = connections_mod.load_connections()[NEW_PROVIDER]
    assert connection.base_url == "https://api.acme.example/v1"
    assert connection.auth_env_var == "ACME_API_KEY"


def test_ct_a_new_engine_cannot_serve_anybody_yet(sandbox) -> None:
    """Adding is not admitting, and the console must not blur them.

    An engine arrives disabled, unevaluated, with no approved routes and no
    attested credential. Collapsing "register" into "serve" is how a
    half-configured engine reaches production on one click.
    """
    _add()
    registry = VersionedEngineRegistry.load(path=sandbox)
    engine = next(e for e in registry.snapshot.engines if e.engine_id == NEW_ENGINE)
    assert engine.enabled is False
    assert engine.approved_routes == ()
    assert str(getattr(engine.evaluation_status.status, "value", "")) == "unverified"
    assert engine.capabilities.tool_calling is False


def test_ct_tool_calling_requires_evidence_and_does_not_admit_engine(sandbox) -> None:
    before = sandbox.read_bytes()
    with pytest.raises(svc.RegistryAdminError, match="requires a physical-model evidence"):
        _add(tool_calling=True)
    assert sandbox.read_bytes() == before

    evidence = "pilot/qwen-tool-calls-20261016"
    result = _add(tool_calling=True, tool_calling_evidence_ref=evidence)
    assert result["applied"] is True
    engine = VersionedEngineRegistry.load(path=sandbox).engine(NEW_ENGINE)
    assert engine.capabilities.tool_calling is True
    assert engine.provenance.source_ref == evidence
    assert datetime.now(UTC) - timedelta(minutes=1) < engine.provenance.recorded_at <= datetime.now(UTC)
    assert engine.enabled is False
    assert engine.approved_routes == ()
    assert engine.evaluation_status.status.value == "unverified"


def test_ct_tool_evidence_never_accepts_secret_or_unpaired_reference(sandbox) -> None:
    before = sandbox.read_bytes()
    for value in ("sk-" + "x" * 30, "Bearer " + "x" * 30, "invalid reference"):
        with pytest.raises(svc.RegistryAdminError) as error:
            _add(tool_calling=True, tool_calling_evidence_ref=value)
        assert value not in str(error.value)
    with pytest.raises(svc.RegistryAdminError, match="requires tool_calling=true"):
        _add(tool_calling_evidence_ref="pilot/qwen-tool-calls-20261016")
    assert sandbox.read_bytes() == before


def test_ct_the_preview_writes_neither_file(sandbox) -> None:
    before = sandbox.read_bytes()
    result = _add(apply=False)
    assert result["applied"] is False
    assert sandbox.read_bytes() == before
    assert NEW_PROVIDER not in connections_mod.load_connections()


def test_ct_a_pasted_credential_is_refused_before_anything_is_written(sandbox) -> None:
    """A05/A09. The connections file is committed, so a key that reaches it has
    already leaked by the time anyone notices."""
    before = sandbox.read_bytes()
    for leaky in ("sk-not-a-real-key", "Bearer abc123", "api_key=hunter2"):
        with pytest.raises(svc.RegistryAdminError, match="NAME"):
            _add(auth_env_var=leaky)
    assert sandbox.read_bytes() == before, "a refused add must not write the Registry"


def test_ct_a_plaintext_endpoint_is_refused(sandbox) -> None:
    """A provider endpoint carries a bearer token on every request."""
    with pytest.raises(svc.RegistryAdminError, match="https"):
        _add(base_url="http://api.acme.example/v1")


def test_ct_an_engine_id_that_lies_about_its_provider_is_refused(sandbox) -> None:
    """Not cosmetic: ids sort into the canonical file and are read as
    provider-qualified, so one naming the wrong vendor is a row that looks like
    it belongs to somebody else."""
    with pytest.raises(svc.RegistryAdminError, match="must begin with"):
        _add(engine_id="notacme.thinker_1")


def test_ct_a_modality_no_adapter_implements_is_refused(sandbox) -> None:
    """Declaring a capability the runtime cannot honour is the blind-engine bug
    arriving through the front door."""
    with pytest.raises(svc.RegistryAdminError, match="unsupported modality"):
        _add(modalities=["text", "audio"])


def test_ct_adding_the_same_engine_twice_is_refused(sandbox) -> None:
    _add()
    with pytest.raises(svc.RegistryAdminError, match="already exists"):
        _add()


def test_ct_a_second_engine_reuses_the_existing_provider(sandbox) -> None:
    """The provider record is created once, not per engine."""
    _add()
    result = _add(engine_id="acme.thinker_2", model_id="thinker-2")
    assert result["provider_created"] is False
    registry = VersionedEngineRegistry.load(path=sandbox)
    assert sum(1 for p in registry.snapshot.providers if p.provider_id == NEW_PROVIDER) == 1


def test_ct_the_console_reports_whether_the_key_is_installed_never_the_key(
    sandbox, monkeypatch
) -> None:
    """The distinction an operator actually needs, without the value.

    "Not activated" and "no key installed" send you to completely different
    places, and only one of them is fixed by attesting governance states. A
    boolean answers it; the key itself must never reach a response body, a log
    line, or a screenshot of this panel.
    """
    _add()
    monkeypatch.delenv("ACME_API_KEY", raising=False)
    providers = {p["provider_id"]: p for p in svc.inventory()["providers"]}
    assert providers[NEW_PROVIDER]["credential_present"] is False
    assert providers[NEW_PROVIDER]["auth_env_var"] == "ACME_API_KEY"

    monkeypatch.setenv("ACME_API_KEY", "a-value-that-must-not-be-reported")
    providers = {p["provider_id"]: p for p in svc.inventory()["providers"]}
    assert providers[NEW_PROVIDER]["credential_present"] is True
    blob = repr(svc.inventory())
    assert "a-value-that-must-not-be-reported" not in blob


# ---------------------------------------------------------------------------
# Capability 2 — name the model.
# ---------------------------------------------------------------------------


def test_ct_naming_an_engine_sets_the_field_routing_actually_reads(sandbox) -> None:
    """``product_alias``, not the catalogue label and not the introduction.

    The distinction is easy to lose and silent when lost: you can rebind a tier
    all day and chat will not move, because ``capability_routing`` resolves by
    this field.
    """
    _add()
    svc.set_product_name(
        engine_id=NEW_ENGINE, product_name="Simorgh v1", actor="owner@youtab.io", apply=True
    )
    registry = VersionedEngineRegistry.load(path=sandbox)
    engine = next(e for e in registry.snapshot.engines if e.engine_id == NEW_ENGINE)
    assert engine.legacy_projection is not None
    assert engine.legacy_projection.product_alias == "Simorgh v1"


def test_ct_a_substrate_name_cannot_become_a_tier_name(sandbox) -> None:
    """ADR-0020 Layer 1, enforced where the name is SET.

    This string is shown to users as the tier they are talking to, so a vendor
    name typed into the console would leak the underlying model to everybody on
    that tier. Server-side, because a client-side check is a suggestion.
    """
    _add()
    for leaky in ("kimi-k3", "GPT-4o", "deepseek chat", "Qwen Turbo"):
        with pytest.raises(svc.RegistryAdminError, match="provider or model name"):
            svc.set_product_name(
                engine_id=NEW_ENGINE, product_name=leaky, actor="owner@youtab.io", apply=True
            )


def test_ct_two_engines_cannot_share_one_public_name(sandbox) -> None:
    """One engine, one name. Two tiers backed by one name is a fiction, and a
    user picking between two labels for the same thing is choosing nothing."""
    _add()
    with pytest.raises(svc.RegistryAdminError, match="already the public name"):
        svc.set_product_name(
            engine_id=NEW_ENGINE, product_name="Pirouz v2.0", actor="owner@youtab.io", apply=True
        )


def test_ct_renaming_an_engine_a_tier_is_bound_to_is_refused(sandbox) -> None:
    """Otherwise the catalogue stops loading on the next restart.

    It refuses a binding whose engine publishes a different alias than the
    profile's public label — so this rename would not fail here, it would fail
    at the next process start, as an outage.
    """
    with pytest.raises(svc.RegistryAdminError, match="Rebind those tiers"):
        svc.set_product_name(
            engine_id=BOUND_ENGINE,
            product_name="Something Else",
            actor="owner@youtab.io",
            apply=True,
        )


def test_ct_a_name_can_be_withdrawn(sandbox) -> None:
    """Clearing the name returns the engine to inventory the router cannot
    reach — a legitimate state to sit in while evaluating it."""
    _add(product_name="Simorgh v1")
    svc.set_product_name(
        engine_id=NEW_ENGINE, product_name=None, actor="owner@youtab.io", apply=True
    )
    registry = VersionedEngineRegistry.load(path=sandbox)
    engine = next(e for e in registry.snapshot.engines if e.engine_id == NEW_ENGINE)
    assert engine.legacy_projection.product_alias is None


def test_ct_naming_an_unknown_engine_is_refused(sandbox) -> None:
    with pytest.raises(svc.RegistryAdminError, match="unknown engine"):
        svc.set_product_name(
            engine_id="acme.ghost", product_name="Simorgh v1", actor="owner@youtab.io", apply=True
        )


def test_ct_a_blank_name_is_refused_and_is_not_the_same_as_clearing_it(sandbox) -> None:
    _add(product_name="Simorgh v1")
    with pytest.raises(svc.RegistryAdminError, match="blank"):
        svc.set_product_name(
            engine_id=NEW_ENGINE, product_name="   ", actor="owner@youtab.io", apply=True
        )
    registry = VersionedEngineRegistry.load(path=sandbox)
    engine = next(e for e in registry.snapshot.engines if e.engine_id == NEW_ENGINE)
    assert engine.legacy_projection.product_alias == "Simorgh v1"


# ---------------------------------------------------------------------------
# Capability 3 — remove.
# ---------------------------------------------------------------------------


def test_ct_the_console_can_remove_an_engine_it_added(sandbox) -> None:
    _add()
    svc.remove_engine(engine_id=NEW_ENGINE, actor="owner@youtab.io", apply=True)
    registry = VersionedEngineRegistry.load(path=sandbox)
    assert NEW_ENGINE not in {e.engine_id for e in registry.snapshot.engines}


def test_ct_removing_a_bound_engine_is_refused_through_the_console(sandbox) -> None:
    """The console inherits the governed refusal rather than reimplementing it."""
    with pytest.raises(svc.RegistryAdminError, match="pirouz.v20"):
        svc.remove_engine(engine_id=BOUND_ENGINE, actor="owner@youtab.io", apply=True)


def test_ct_removing_a_provider_with_engines_is_refused_through_the_console(sandbox) -> None:
    _add()
    with pytest.raises(svc.RegistryAdminError, match="Engines reference it"):
        svc.remove_provider(provider_id=NEW_PROVIDER, actor="owner@youtab.io", apply=True)


def test_ct_removing_a_provider_forgets_how_to_reach_it(sandbox) -> None:
    """Both halves of the addition are undone, in the reverse order.

    The connection is dropped only after the Registry accepted the removal.
    Dropping it first would leave a vendor that still exists and can no longer
    be reached — the one state neither file can describe.
    """
    _add()
    svc.remove_engine(engine_id=NEW_ENGINE, actor="owner@youtab.io", apply=True)
    svc.remove_provider(provider_id=NEW_PROVIDER, actor="owner@youtab.io", apply=True)

    registry = VersionedEngineRegistry.load(path=sandbox)
    assert NEW_PROVIDER not in {p.provider_id for p in registry.snapshot.providers}
    assert NEW_PROVIDER not in connections_mod.load_connections()


def test_ct_a_refused_provider_removal_leaves_the_connection_intact(sandbox) -> None:
    """A refusal must undo nothing. The connection surviving is what makes the
    refusal safe to retry after clearing the engines."""
    _add()
    with pytest.raises(svc.RegistryAdminError):
        svc.remove_provider(provider_id=NEW_PROVIDER, actor="owner@youtab.io", apply=True)
    assert NEW_PROVIDER in connections_mod.load_connections()
