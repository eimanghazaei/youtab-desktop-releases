"""Deterministic WP-06 Registry, compatibility, admission, and security tests."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
from app.engine_registry import (
    REGISTRY_PATH,
    AuthorizationStatus,
    CapabilityManifest,
    CredentialInstallationState,
    DeploymentMode,
    DisclosureRecord,
    EngineDescriptor,
    EvaluationRecord,
    EvaluationStatus,
    LegacyEngineProjection,
    MutationAction,
    NativeExtension,
    NativeField,
    NativeRequestEnvelope,
    NativeResponseEnvelope,
    ProductionAdmissionState,
    ProvenanceRecord,
    ProviderAuthorization,
    ProviderDescriptor,
    RegistryContractError,
    RegistryMutation,
    RollbackTarget,
    RouteEligibility,
    RouteKind,
    RuntimeActivationState,
    VersionedEngineRegistry,
    get_engine_registry,
)
from pydantic import ValidationError

FIXED_TIME = datetime(2026, 7, 24, tzinfo=UTC)


def _authorization() -> ProviderAuthorization:
    return ProviderAuthorization(
        status=AuthorizationStatus.AUTHORIZED,
        owner_identity="Eiman Ghazaei",
        authorization_ref="owner/wp06/fixture-authorization",
        authorized_at=FIXED_TIME,
    )


def _provider(
    *,
    provider_id: str = "fixture-cloud",
    disclosure_complete: bool = True,
    data_egress: bool = True,
) -> ProviderDescriptor:
    return ProviderDescriptor(
        provider_id=provider_id,
        display_name="Fixture Cloud",
        provider_type="external",
        authorization=_authorization(),
        disclosure=DisclosureRecord(
            complete=disclosure_complete,
            provider_processing="fixture processing disclosure",
            data_egress=data_egress,
            endpoint_and_subprocessor="fixture documented endpoint class",
            residency="fixture region",
            retention="fixture policy",
            training_on_inputs="disabled by fixture policy",
            evidence_refs=(("policy/wp06/fixture-disclosure",) if disclosure_complete else ()),
        ),
        provenance=ProvenanceRecord(
            source="owner_control_plane",
            source_ref="audit/wp06/provider-fixture",
            recorded_at=FIXED_TIME,
        ),
    )


def _engine(
    *,
    engine_id: str = "fixture-cloud.engine-v1",
    provider_id: str = "fixture-cloud",
    deployment_mode: DeploymentMode = DeploymentMode.CLOUD,
    evaluation_status: EvaluationStatus = EvaluationStatus.PASSED,
    policy_evidence: bool = True,
    routes: tuple[RouteEligibility, ...] | None = None,
    credential_state: CredentialInstallationState = (CredentialInstallationState.ABSENT),
    runtime_state: RuntimeActivationState = RuntimeActivationState.INACTIVE,
    production_state: ProductionAdmissionState = (ProductionAdmissionState.NOT_ADMITTED),
) -> EngineDescriptor:
    if routes is None:
        routes = (
            RouteEligibility(
                route=RouteKind.DIRECT_ENGINE,
                eligible=True,
                evidence_refs=("eval/wp06/direct-route",),
            ),
        )
    evaluation = (
        EvaluationRecord(
            status=EvaluationStatus.PASSED,
            suite_id="wp06-fixture-suite",
            evidence_ref="eval/wp06/fixture-result",
            evaluated_at=FIXED_TIME,
            valid_until=datetime(2027, 7, 24, tzinfo=UTC),
        )
        if evaluation_status is EvaluationStatus.PASSED
        else EvaluationRecord(status=evaluation_status)
    )
    return EngineDescriptor(
        engine_id=engine_id,
        provider_id=provider_id,
        model_id="fixture-model-v1",
        variant="fixture-model-v1",
        family="qwen",
        adapter_version="fixture-adapter-v1",
        owner_authorization=AuthorizationStatus.AUTHORIZED,
        enabled=True,
        deployment_mode=deployment_mode,
        regions=("fixture-region",),
        data_egress=deployment_mode is not DeploymentMode.LOCAL,
        capabilities=CapabilityManifest(
            context_window=131_072,
            modalities=("text",),
            structured_output=True,
            tool_calling=True,
            function_calling=True,
            native_state=True,
            prompt_cache=True,
            semantic_streaming=True,
            cancellation=True,
            retry=True,
            usage_accounting=True,
            cost_profile="fixture_metered",
            extensions=(
                NativeExtension(
                    extension_id="fixture-native-tools",
                    version="1",
                    request_fields=("tool_choice",),
                    response_fields=("tool_calls",),
                ),
            ),
        ),
        evaluation_status=evaluation,
        approved_routes=routes,
        policy_evidence_refs=(("policy/wp06/fixture-route",) if policy_evidence else ()),
        credential_installation=credential_state,
        credential_evidence_ref=(
            "credentials/wp06/installed"
            if credential_state is CredentialInstallationState.INSTALLED
            else None
        ),
        runtime_activation=runtime_state,
        runtime_evidence_ref=(
            "runtime/wp06/active" if runtime_state is RuntimeActivationState.ACTIVE else None
        ),
        production_admission=production_state,
        production_evidence_ref=(
            "production/wp06/admitted"
            if production_state is ProductionAdmissionState.ADMITTED
            else None
        ),
        rollback_target=RollbackTarget(
            registry_version="1.1.0",
            engine_id=engine_id,
            adapter_version="fixture-adapter-v1",
            evidence_ref="rollback/wp06/fixture",
        ),
        provenance=ProvenanceRecord(
            source="owner_control_plane",
            source_ref="audit/wp06/engine-fixture",
            recorded_at=FIXED_TIME,
        ),
        legacy_projection=LegacyEngineProjection(),
    )


def _bump(version: str) -> str:
    """A version strictly greater than `version`.

    Derived from the registry under test rather than hardcoded. Every governed
    mutation raises the Registry version, so a literal fails the next time
    inventory legitimately changes -- which is a test asserting the calendar,
    not the behaviour. Registering DeepSeek moved the artifact from 1.1.0 to
    1.2.2 and is how these literals were found.
    """
    major, minor, patch = (int(part) for part in version.split("."))
    return f"{major}.{minor}.{patch + 1}"


def _mutation(
    registry: VersionedEngineRegistry,
    *,
    action: MutationAction,
    provider: ProviderDescriptor | None = None,
    engine: EngineDescriptor | None = None,
    retire_engine_id: str | None = None,
    version: str | None = None,
) -> RegistryMutation:
    return RegistryMutation(
        base_revision=registry.snapshot.revision,
        next_registry_version=version or _bump(registry.snapshot.registry_version),
        action=action,
        actor_identity="Eiman Ghazaei",
        authenticated=True,
        authorized=True,
        authorization_transition="GovernanceMutation",
        audit_ref="audit/wp06/mutation-fixture",
        provider=provider,
        engine=engine,
        retire_engine_id=retire_engine_id,
    )


def _registry_with_candidate(
    *,
    provider: ProviderDescriptor | None = None,
    engine: EngineDescriptor | None = None,
) -> VersionedEngineRegistry:
    registry = VersionedEngineRegistry.load()
    provider = provider or _provider()
    registry = registry.apply_mutation(
        _mutation(
            registry,
            action=MutationAction.UPSERT_PROVIDER,
            provider=provider,
        ),
        clock=lambda: FIXED_TIME,
    )
    engine = engine or _engine(
        provider_id=provider.provider_id,
        deployment_mode=(
            DeploymentMode.CLOUD if provider.disclosure.data_egress else DeploymentMode.LOCAL
        ),
    )
    return registry.apply_mutation(
        _mutation(
            registry,
            action=MutationAction.UPSERT_ENGINE,
            engine=engine,
        ),
        clock=lambda: FIXED_TIME,
    )


def test_registry_is_canonical_bounded_and_cached() -> None:
    registry = VersionedEngineRegistry.load()
    assert registry.snapshot.inventory_authority == "versioned_engine_registry"
    assert registry.snapshot.one_brain is True
    assert get_engine_registry() is get_engine_registry()
    assert REGISTRY_PATH.stat().st_size < 2 * 1024 * 1024


def test_existing_provider_projection_is_byte_compatible_in_order() -> None:
    assert get_engine_registry().legacy_provider_records() == [
        {
            "id": "self_hosted",
            "name": "self_hosted",
            "provider_type": "local_gpu",
            "priority": 10,
            "cost_score": 10,
        },
        {
            "id": "ollama",
            "name": "ollama",
            "provider_type": "local_cpu",
            "priority": 20,
            "cost_score": 20,
        },
        {
            "id": "openai",
            "name": "openai",
            "provider_type": "external",
            "priority": 50,
            "cost_score": 70,
        },
        {
            "id": "youtab",
            "name": "youtab",
            "provider_type": "core",
            "priority": 5,
            "cost_score": 5,
        },
    ]
    assert get_engine_registry().legacy_public_providers() == [
        "youtab",
        "openai",
        "ollama",
    ]


def test_existing_capability_projection_preserves_all_legacy_rows() -> None:
    keys = [
        (row["provider"], row["variant"]) for row in get_engine_registry().legacy_capability_rows()
    ]
    assert keys == [
        ("ollama", "qwen3.5:9b"),
        ("ollama", "llama3_70b"),
        ("ollama", "qwen_coder_7b"),
        ("ollama", "mistral_7b"),
        ("vllm", "llama3_70b"),
        ("vllm", "qwen_coder_7b"),
        # ``gpt-4o``, hyphenated, since 2026-08-08. The executor puts the
        # variant on the wire verbatim, and the underscored legacy-migration
        # spelling is not a model this provider answers to — harmless while the
        # engine was inert, a 404 the moment Homa bound to it.
        ("openai", "gpt-4o"),
        ("openai", "gpt_4o_mini"),
        ("anthropic", "claude_opus_4_6"),
        ("anthropic", "claude_sonnet_4_6"),
        ("anthropic", "claude_haiku_4_5_20251001"),
        ("youtab", "youtab_1_v0"),
    ]


def test_existing_brand_and_executor_compatibility_is_preserved() -> None:
    """Every pre-existing alias and binding survives, unchanged and unrebound.

    This used to assert an exact fleet size (`len(mappings) == 21`). That froze
    the inventory: adding a legitimate engine failed a *compatibility* test for
    no compatibility reason, which pushed the work toward hand-editing the
    registry — the opposite of what the mutation API exists for.

    Compatibility is the property that matters, and it is expressible directly:
    what existed still exists, still means the same thing, and nothing was
    silently rebound. New engines are additive by definition and cannot violate
    that, so they do not need permission from this test.
    """
    registry = get_engine_registry()
    mappings = registry.legacy_brand_mappings()

    # Each pre-existing (provider, model) still resolves to the SAME alias. A
    # rebind is the real regression — a user keeping "Coder v.01" while the
    # engine underneath silently changes.
    frozen = {
        ("ollama", "qwen2.5-coder:14b"): "Coder v.01",
        ("ollama", "qwen2.5-coder:32b"): "Coder v.01",
        ("ollama", "qwen3-coder:14b"): "Coder v.01",
        ("ollama", "qwen3-coder:30b"): "Coder v.01",
        ("ollama", "qwen2.5:32b"): "Eco v.01",
        ("ollama", "qwen3:30b-a3b"): "Eco v.01",
        ("ollama", "qwen3.5:9b"): "Eco v.01",
        ("vllm", "qwen3:30b-a3b"): "Eco v.01",
        ("vllm", "qwen3-coder:30b"): "Coder v.01",
        ("ollama", "gemma3:12b"): "Fast v.01",
        ("ollama", "gemma3:4b"): "Fast v.01",
        ("ollama", "deepseek-r1:32b"): "youtab-reasoning",
        ("ollama", "deepseek-r1:8b"): "youtab-reasoning",
    }
    for key, alias in frozen.items():
        assert mappings.get(key) == alias, f"{key} was removed or rebound"

    # Every alias the product currently exposes is still reachable. Losing one
    # breaks a user's saved selection.
    #
    # "Dena v1.0", "Samand v1.2" and "Shahin" are absent, and their absence is
    # the point of the Z.AI decommission on 2026-08-08: they were names for GLM
    # engines and nothing else ever carried them, so retiring the vendor retired
    # the names with it. They are not lost — the Owner console can attach any of
    # them to a new engine, and the moment it does they reappear here. What must
    # not happen is a name silently pointing at a DIFFERENT engine, which is
    # what the frozen mapping above checks.
    #
    # "Homa" survived the vendor deliberately. It is the vision tier, and it now
    # resolves to the one remaining image-capable engine.
    assert {
        "Fast v.01",
        "Eco v.01",
        "Coder v.01",
        "youtab-reasoning",
        "Pirouz v2.0",
        "Homa",
    } <= set(mappings.values())
    assert mappings[("openai", "gpt-4o")] == "Homa"
    assert not any(alias in {"Dena v1.0", "Samand v1.2", "Shahin"} for alias in mappings.values())

    # Internal names that must never surface as public aliases.
    assert {"youtab-core-fast", "youtab-pro", "youtab-coder"}.isdisjoint(mappings.values())

    # Executor bindings: same containment property, same reasoning.
    bindings = set(registry.legacy_executor_bindings())
    assert {
        ("ollama", "qwen2.5-coder:14b", "qwen", "ollama"),
        ("ollama", "qwen3.5:9b", "qwen", "ollama"),
        # The vision engine. It carries an adapter binding because Homa binds to
        # it, and a tier whose engine has no adapter cannot answer.
        ("openai", "gpt-4o", "openai", "openai_compat"),
        ("moonshot", "kimi-k3", "glm", "openai_compat"),
        ("moonshot", "kimi-k2.7-code", "glm", "openai_compat"),
        ("moonshot", "kimi-k2.7-code-highspeed", "glm", "openai_compat"),
    } <= bindings


def test_the_inventory_stays_internally_consistent_as_it_grows() -> None:
    """Invariants that must hold at ANY fleet size.

    These are what the exact-count assertion was really reaching for: not that
    the fleet never changes, but that it never becomes incoherent.
    """
    registry = get_engine_registry()
    snapshot = registry.snapshot

    engine_ids = [e.engine_id for e in snapshot.engines]
    assert len(engine_ids) == len(set(engine_ids)), "duplicate engine_id"

    provider_ids = {p.provider_id for p in snapshot.providers}
    assert len(provider_ids) == len(snapshot.providers), "duplicate provider_id"

    orphans = [e.engine_id for e in snapshot.engines if e.provider_id not in provider_ids]
    assert not orphans, f"engines reference a provider that does not exist: {orphans}"

    # One alias may span several engines (a tier backed by two model sizes),
    # but one engine must not claim two identities.
    for engine in snapshot.engines:
        projection = engine.legacy_projection
        if projection is not None and projection.product_alias is not None:
            assert isinstance(projection.product_alias, str)
            assert projection.product_alias.strip(), f"{engine.engine_id} has a blank alias"


def test_owner_authorized_provider_enters_candidate_without_provider_adr() -> None:
    provider = _provider()
    assert "adr" not in provider.model_fields
    registry = _registry_with_candidate(provider=provider)
    assert (
        registry.assess_route(
            engine_id="fixture-cloud.engine-v1",
            route=RouteKind.DIRECT_ENGINE,
        )
        == "evaluation_candidate_route_eligible"
    )


def test_registry_presence_alone_cannot_activate_or_admit_engine() -> None:
    migrated = get_engine_registry().engine("ollama.qwen2.5-coder-14b")
    assert migrated.runtime_activation is RuntimeActivationState.UNKNOWN
    assert migrated.production_admission is ProductionAdmissionState.UNKNOWN
    with pytest.raises(RegistryContractError, match="Owner authorization"):
        get_engine_registry().assess_route(
            engine_id=migrated.engine_id,
            route=RouteKind.DIRECT_ENGINE,
            for_production=True,
        )


@pytest.mark.parametrize(
    ("provider", "engine", "error"),
    [
        (_provider(disclosure_complete=False), None, "disclosure"),
        (None, _engine(evaluation_status=EvaluationStatus.PENDING), "evaluation"),
        (None, _engine(policy_evidence=False), "policy"),
    ],
)
def test_missing_evaluation_disclosure_or_policy_blocks_affected_admission(
    provider: ProviderDescriptor | None,
    engine: EngineDescriptor | None,
    error: str,
) -> None:
    provider = provider or _provider()
    if engine is None:
        engine = _engine(provider_id=provider.provider_id)
    registry = _registry_with_candidate(provider=provider, engine=engine)
    with pytest.raises(RegistryContractError, match=error):
        registry.assess_route(
            engine_id=engine.engine_id,
            route=RouteKind.DIRECT_ENGINE,
        )


def test_missing_capability_fact_is_rejected_by_typed_manifest() -> None:
    value = _engine().model_dump(mode="json")
    del value["capabilities"]["semantic_streaming"]
    with pytest.raises(ValidationError):
        EngineDescriptor.model_validate(value)


@pytest.mark.parametrize(
    ("provider_id", "mode"),
    [
        ("fixture-local", DeploymentMode.LOCAL),
        ("fixture-cloud", DeploymentMode.CLOUD),
    ],
)
def test_local_and_cloud_direct_engines_are_not_forced_to_agent(
    provider_id: str,
    mode: DeploymentMode,
) -> None:
    provider = _provider(
        provider_id=provider_id,
        data_egress=mode is DeploymentMode.CLOUD,
    )
    engine = _engine(
        engine_id=f"{provider_id}.engine-v1",
        provider_id=provider_id,
        deployment_mode=mode,
    )
    registry = _registry_with_candidate(provider=provider, engine=engine)
    assert (
        registry.assess_route(
            engine_id=engine.engine_id,
            route=RouteKind.DIRECT_ENGINE,
        )
        == "evaluation_candidate_route_eligible"
    )


def test_agent_route_requires_delegation_evidence_only_for_agent_route() -> None:
    with pytest.raises(ValidationError, match="delegation evidence"):
        RouteEligibility(
            route=RouteKind.AGENT_DELEGATED,
            eligible=True,
            evidence_refs=("eval/wp06/agent",),
        )
    direct = RouteEligibility(
        route=RouteKind.DIRECT_ENGINE,
        eligible=True,
        evidence_refs=("eval/wp06/direct",),
    )
    assert direct.delegation_evidence_ref is None


def test_scoped_local_only_policy_affects_only_applicable_assessment() -> None:
    registry = _registry_with_candidate()
    with pytest.raises(RegistryContractError, match="local-only"):
        registry.assess_route(
            engine_id="fixture-cloud.engine-v1",
            route=RouteKind.DIRECT_ENGINE,
            local_only_policy_applies=True,
        )
    assert (
        registry.assess_route(
            engine_id="fixture-cloud.engine-v1",
            route=RouteKind.DIRECT_ENGINE,
            local_only_policy_applies=False,
        )
        == "evaluation_candidate_route_eligible"
    )


def test_credential_runtime_and_production_states_are_independent() -> None:
    registry = _registry_with_candidate()
    with pytest.raises(RegistryContractError, match="credential"):
        registry.assess_route(
            engine_id="fixture-cloud.engine-v1",
            route=RouteKind.DIRECT_ENGINE,
            for_production=True,
        )
    admitted = _engine(
        credential_state=CredentialInstallationState.INSTALLED,
        runtime_state=RuntimeActivationState.ACTIVE,
        production_state=ProductionAdmissionState.ADMITTED,
    )
    registry = _registry_with_candidate(engine=admitted)
    assert (
        registry.assess_route(
            engine_id=admitted.engine_id,
            route=RouteKind.DIRECT_ENGINE,
            for_production=True,
        )
        == "production_route_eligible"
    )


def test_raw_secrets_and_unknown_secret_fields_are_rejected() -> None:
    provider = _provider().model_dump(mode="json")
    provider["provenance"]["source_ref"] = "sk-" + ("A" * 40)
    with pytest.raises(ValidationError, match="secret"):
        ProviderDescriptor.model_validate(provider)
    provider = _provider().model_dump(mode="json")
    provider["api_key"] = "redacted"
    with pytest.raises(ValidationError):
        ProviderDescriptor.model_validate(provider)


def test_stale_unauthenticated_and_contradictory_mutations_fail_closed() -> None:
    registry = VersionedEngineRegistry.load()
    stale = _mutation(
        registry,
        action=MutationAction.UPSERT_PROVIDER,
        provider=_provider(),
        version="1.1.0",
    ).model_copy(update={"base_revision": 999})
    with pytest.raises(RegistryContractError, match="stale"):
        registry.apply_mutation(stale)
    with pytest.raises(ValidationError):
        RegistryMutation.model_validate(
            {
                **_mutation(
                    registry,
                    action=MutationAction.UPSERT_PROVIDER,
                    provider=_provider(),
                    version="1.1.0",
                ).model_dump(mode="json"),
                "authenticated": False,
            }
        )
    engine = _engine().model_copy(update={"owner_authorization": AuthorizationStatus.UNAUTHORIZED})
    with pytest.raises(RegistryContractError, match="contradiction"):
        _registry_with_candidate(engine=engine)


def test_native_envelopes_preserve_typed_extensions_without_rewrite() -> None:
    request = NativeRequestEnvelope(
        engine_id="fixture-cloud.engine-v1",
        request_id="request-wp06-001",
        fields=(NativeField(name="input_text", value="hello"),),
        extensions=(NativeField(name="provider_native_mode", value="fast"),),
    )
    response = NativeResponseEnvelope(
        engine_id=request.engine_id,
        request_id=request.request_id,
        fields=(NativeField(name="output_text", value="world"),),
        extensions=(NativeField(name="provider_native_trace", value="trace-1"),),
    )
    assert request.extensions[0].value == "fast"
    assert response.extensions[0].value == "trace-1"


def test_pure_mutation_changes_no_registry_file_or_runtime_state() -> None:
    before = REGISTRY_PATH.read_bytes()
    committed = get_engine_registry().snapshot.revision
    registry = _registry_with_candidate()
    assert REGISTRY_PATH.read_bytes() == before
    # The point is that a pure mutation moves NOTHING on disk or in the cached
    # snapshot — stated as a relationship rather than as two literals, which
    # would have to be edited on every legitimate registry change and would
    # therefore stop meaning "unchanged" and start meaning "still 2".
    assert get_engine_registry().snapshot.revision == committed
    assert registry.snapshot.revision == committed + 2


def test_registry_cache_and_projection_are_lightweight() -> None:
    registry = get_engine_registry()
    started = time.perf_counter()
    for _ in range(5_000):
        assert registry.engine_for("ollama", "qwen2.5-coder:14b").enabled
    elapsed = time.perf_counter() - started
    assert elapsed < 1.0


def test_duplicate_and_oversized_registry_inputs_are_rejected(
    tmp_path: Path,
) -> None:
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"schema_version":"1","schema_version":"2"}\n')
    with pytest.raises(RegistryContractError, match="duplicate"):
        VersionedEngineRegistry.load(duplicate, require_canonical=False)
    oversized = tmp_path / "oversized.json"
    oversized.write_bytes(b" " * (2 * 1024 * 1024 + 1))
    with pytest.raises(RegistryContractError, match="maximum size"):
        VersionedEngineRegistry.load(oversized, require_canonical=False)


def test_frontend_or_static_payload_cannot_override_registry_truth() -> None:
    registry = get_engine_registry()
    fake_frontend = json.loads('{"available":["invented-provider"],"engine":"invented-engine"}')
    assert fake_frontend["available"][0] not in registry.legacy_public_providers()
    with pytest.raises(RegistryContractError):
        registry.engine(fake_frontend["engine"])
