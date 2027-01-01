"""Bounded loader, projections, admission checks, and pure Registry mutations."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from .contracts import (
    AuthorizationStatus,
    CredentialInstallationState,
    DeploymentMode,
    EngineDescriptor,
    EngineRegistrySnapshot,
    EvaluationStatus,
    MutationAction,
    ProductionAdmissionState,
    RegistryContractError,
    RegistryMutation,
    RouteKind,
    RuntimeActivationState,
    utc_now,
)

#: The reviewed artifact, shipped in the image. This is the default and stays
#: the default: a deployment that sets nothing keeps the WP-06 posture exactly —
#: inventory is code, reviewed under CODEOWNERS, pinned by a CI gate.
PACKAGED_REGISTRY_PATH = Path(__file__).with_name("registry.v1.json")

#: Optional override, for deployments that let the Owner add engines from the
#: console and expect those engines to survive a rebuild.
#:
#: The trade is real and should be made knowingly. Everything under the
#: application package lives in the image layer, so a console write to the
#: packaged path is discarded by the next ``up -d --build`` — the same failure
#: the activation journal already hit, which is why that has a named volume.
#: Pointing this at ``/app/var/governance`` fixes durability, and the cost is
#: that the deployed inventory can then differ from the reviewed artifact in
#: the repository. Neither answer is free; the default is the conservative one.
_REGISTRY_PATH_ENV = "ENGINE_REGISTRY_PATH"


def _resolve_registry_path() -> Path:
    """The registry file in use, seeding the override from the packaged copy.

    Seeding matters: without it, the first read after enabling the override
    finds no file and the process has no inventory at all. Copying the reviewed
    artifact across on first use means enabling durability starts from exactly
    what was shipped, rather than from nothing.
    """
    override = os.environ.get(_REGISTRY_PATH_ENV, "").strip()
    if not override:
        return PACKAGED_REGISTRY_PATH
    target = Path(override)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(PACKAGED_REGISTRY_PATH.read_bytes())
    return target


REGISTRY_PATH = _resolve_registry_path()
MAX_REGISTRY_BYTES = 2 * 1024 * 1024


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise RegistryContractError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _read_registry_object(path: Path) -> dict[str, Any]:
    """Read bounded regular UTF-8 JSON without following a symlink."""

    if path.is_symlink():
        raise RegistryContractError("Registry path must not be a symlink")
    try:
        stat = path.stat()
    except OSError as error:
        raise RegistryContractError(f"cannot stat Registry: {error}") from error
    if not path.is_file():
        raise RegistryContractError("Registry path must be a regular file")
    if stat.st_size > MAX_REGISTRY_BYTES:
        raise RegistryContractError("Registry exceeds maximum size")
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise RegistryContractError(f"cannot read Registry: {error}") from error
    if b"\x00" in raw:
        raise RegistryContractError("Registry contains NUL bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise RegistryContractError("Registry is not valid UTF-8") from error
    try:
        value = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, RegistryContractError) as error:
        raise RegistryContractError(f"invalid Registry JSON: {error}") from error
    if not isinstance(value, dict):
        raise RegistryContractError("Registry root must be an object")
    return value


def canonical_registry_bytes(snapshot: EngineRegistrySnapshot) -> bytes:
    """Return the deterministic, reviewable Registry representation."""

    text = json.dumps(
        snapshot.model_dump(mode="json"),
        ensure_ascii=False,
        indent=2,
    )
    return (text + "\n").encode("utf-8")


class VersionedEngineRegistry:
    """Immutable Registry view with compatibility-only projections.

    Projection methods replace legacy hardcoded inventory. They do not grant
    authorization, evaluation, route eligibility, credential installation,
    runtime activation, or Production admission.
    """

    def __init__(self, snapshot: EngineRegistrySnapshot) -> None:
        self.snapshot = snapshot
        self._providers = {
            item.provider_id: item for item in snapshot.providers
        }
        self._engines = {item.engine_id: item for item in snapshot.engines}
        self._engine_keys = {
            (item.provider_id, item.variant): item for item in snapshot.engines
        }

    @classmethod
    def load(
        cls,
        path: Path = REGISTRY_PATH,
        *,
        require_canonical: bool = True,
    ) -> VersionedEngineRegistry:
        value = _read_registry_object(path)
        try:
            snapshot = EngineRegistrySnapshot.model_validate(value)
        except Exception as error:
            raise RegistryContractError(f"Registry contract validation failed: {error}") from error
        if require_canonical and path.read_bytes() != canonical_registry_bytes(snapshot):
            raise RegistryContractError("Registry JSON is not canonical")
        return cls(snapshot)

    def provider(self, provider_id: str):
        try:
            return self._providers[provider_id]
        except KeyError as error:
            raise RegistryContractError(f"unknown Provider: {provider_id}") from error

    def engine(self, engine_id: str) -> EngineDescriptor:
        try:
            return self._engines[engine_id]
        except KeyError as error:
            raise RegistryContractError(f"unknown Engine: {engine_id}") from error

    def engine_for(self, provider_id: str, variant: str) -> EngineDescriptor:
        try:
            return self._engine_keys[(provider_id, variant)]
        except KeyError as error:
            raise RegistryContractError(
                f"unknown Engine pair: {provider_id}:{variant}"
            ) from error

    def has_provider(self, provider_id: str) -> bool:
        return provider_id in self._providers

    def legacy_provider_records(self) -> list[dict[str, object]]:
        """Exact pre-WP-06 Provider seed projection in stable order."""

        rows: list[tuple[int, dict[str, object]]] = []
        for provider in self.snapshot.providers:
            projection = provider.legacy_projection
            if projection is None or projection.orchestrator_order is None:
                continue
            rows.append(
                (
                    projection.orchestrator_order,
                    {
                        "id": provider.provider_id,
                        "name": provider.provider_id,
                        "provider_type": projection.provider_type,
                        "priority": projection.priority,
                        "cost_score": projection.cost_score,
                    },
                )
            )
        return [value for _, value in sorted(rows, key=lambda item: item[0])]

    def legacy_public_providers(self) -> list[str]:
        """Exact pre-WP-06 public Provider order, now Registry-derived."""

        rows = [
            (provider.legacy_projection.public_order, provider.provider_id)
            for provider in self.snapshot.providers
            if provider.legacy_projection is not None
            and provider.legacy_projection.public_order is not None
        ]
        return [provider_id for _, provider_id in sorted(rows)]

    def legacy_capability_rows(self) -> list[dict[str, object]]:
        """Old cognitive capability matrix as a Registry projection."""

        rows: list[tuple[int, dict[str, object]]] = []
        for engine in self.snapshot.engines:
            projection = engine.legacy_projection
            if projection is None or projection.capability_matrix_order is None:
                continue
            capabilities = engine.capabilities
            rows.append(
                (
                    projection.capability_matrix_order,
                    {
                        "provider": engine.provider_id,
                        "variant": engine.variant,
                        "family": engine.family,
                        "local_runtime": (
                            engine.provider_id
                            if engine.deployment_mode is DeploymentMode.LOCAL
                            and engine.provider_id in {"ollama", "vllm"}
                            else None
                        ),
                        "context_length": capabilities.context_window,
                        "supports_tool_calling": capabilities.tool_calling,
                        "supports_vision": "image" in capabilities.modalities,
                        "supports_function_calling": capabilities.function_calling,
                        "supports_streaming": capabilities.semantic_streaming,
                        "supports_local_serving": (
                            engine.deployment_mode is DeploymentMode.LOCAL
                        ),
                        "sovereignty_class": engine.deployment_mode.value,
                    },
                )
            )
        return [value for _, value in sorted(rows, key=lambda item: item[0])]

    def legacy_brand_mappings(self) -> dict[tuple[str, str], str]:
        """Raw-to-product aliases; branding is not fleet membership."""

        return {
            (engine.provider_id, engine.variant): projection.product_alias
            for engine in self.snapshot.engines
            if (projection := engine.legacy_projection) is not None
            and projection.product_alias is not None
        }

    def legacy_executor_bindings(self) -> list[tuple[str, str, str, str]]:
        """Executor implementation bindings, separate from inventory truth."""

        return [
            (
                engine.provider_id,
                engine.variant,
                engine.family,
                projection.executor_adapter,
            )
            for engine in self.snapshot.engines
            if (projection := engine.legacy_projection) is not None
            and projection.executor_adapter is not None
        ]

    def assess_route(
        self,
        *,
        engine_id: str,
        route: RouteKind,
        local_only_policy_applies: bool = False,
        for_production: bool = False,
    ) -> str:
        """Fail-closed evidence assessment; never selects or activates a route."""

        engine = self.engine(engine_id)
        provider = self.provider(engine.provider_id)
        if engine.owner_authorization is not AuthorizationStatus.AUTHORIZED:
            raise RegistryContractError("Owner authorization is missing")
        if provider.authorization.status is not AuthorizationStatus.AUTHORIZED:
            raise RegistryContractError("Provider authorization is missing")
        if not engine.enabled:
            raise RegistryContractError("Engine is disabled")
        if engine.evaluation_status.status is not EvaluationStatus.PASSED:
            raise RegistryContractError("current evaluation evidence is missing")
        if not provider.disclosure.complete:
            raise RegistryContractError("material Provider disclosure is incomplete")
        if not engine.policy_evidence_refs:
            raise RegistryContractError("policy evidence is missing")
        if (
            local_only_policy_applies
            and engine.deployment_mode is not DeploymentMode.LOCAL
        ):
            raise RegistryContractError(
                "Engine conflicts with the applicable local-only scope"
            )
        eligibility = next(
            (item for item in engine.approved_routes if item.route is route),
            None,
        )
        if eligibility is None or not eligibility.eligible:
            raise RegistryContractError("requested route lacks eligibility evidence")
        if for_production:
            if (
                engine.credential_installation
                is not CredentialInstallationState.INSTALLED
            ):
                raise RegistryContractError("credential installation is missing")
            if engine.runtime_activation is not RuntimeActivationState.ACTIVE:
                raise RegistryContractError("runtime activation is missing")
            if (
                engine.production_admission
                is not ProductionAdmissionState.ADMITTED
            ):
                raise RegistryContractError("Production admission is missing")
            return "production_route_eligible"
        return "evaluation_candidate_route_eligible"

    def apply_mutation(
        self,
        mutation: RegistryMutation,
        *,
        clock: Callable[[], datetime] = utc_now,
    ) -> VersionedEngineRegistry:
        """Return a new snapshot; perform no write, activation, or deployment."""

        if mutation.base_revision != self.snapshot.revision:
            raise RegistryContractError("stale Registry mutation")
        current_version = tuple(
            int(part) for part in self.snapshot.registry_version.split(".")
        )
        next_version = tuple(
            int(part) for part in mutation.next_registry_version.split(".")
        )
        if next_version <= current_version:
            raise RegistryContractError("Registry version must increase")
        providers = list(self.snapshot.providers)
        engines = list(self.snapshot.engines)

        if mutation.action is MutationAction.UPSERT_PROVIDER:
            assert mutation.provider is not None
            providers = [
                item
                for item in providers
                if item.provider_id != mutation.provider.provider_id
            ]
            providers.append(mutation.provider)
        elif mutation.action is MutationAction.UPSERT_ENGINE:
            assert mutation.engine is not None
            engines = [
                item for item in engines if item.engine_id != mutation.engine.engine_id
            ]
            engines.append(mutation.engine)
        elif mutation.action is MutationAction.RETIRE_ENGINE:
            assert mutation.retire_engine_id is not None
            found = False
            updated: list[EngineDescriptor] = []
            for engine in engines:
                if engine.engine_id != mutation.retire_engine_id:
                    updated.append(engine)
                    continue
                found = True
                updated.append(
                    engine.model_copy(
                        update={
                            "enabled": False,
                            "approved_routes": (),
                        }
                    )
                )
            if not found:
                raise RegistryContractError("cannot retire unknown Engine")
            engines = updated
        elif mutation.action is MutationAction.REMOVE_ENGINE:
            assert mutation.remove_engine_id is not None
            remaining = [
                item for item in engines if item.engine_id != mutation.remove_engine_id
            ]
            if len(remaining) == len(engines):
                raise RegistryContractError("cannot remove unknown Engine")
            engines = remaining
        else:
            assert mutation.remove_provider_id is not None
            remaining_providers = [
                item
                for item in providers
                if item.provider_id != mutation.remove_provider_id
            ]
            if len(remaining_providers) == len(providers):
                raise RegistryContractError("cannot remove unknown Provider")
            # A Provider is removable only once nothing points at it. The
            # alternative — cascading — would delete engines the operator never
            # named, and the whole reason a removal is a distinct verb is that
            # what disappears should be exactly what was asked for.
            still_referenced = sorted(
                item.engine_id
                for item in engines
                if item.provider_id == mutation.remove_provider_id
            )
            if still_referenced:
                raise RegistryContractError(
                    "cannot remove a Provider while Engines reference it: "
                    + ", ".join(still_referenced)
                )
            providers = remaining_providers

        current_digest = hashlib.sha256(
            canonical_registry_bytes(self.snapshot)
        ).hexdigest()
        try:
            next_snapshot = EngineRegistrySnapshot(
                schema_version=self.snapshot.schema_version,
                registry_version=mutation.next_registry_version,
                revision=self.snapshot.revision + 1,
                generated_at=clock(),
                previous_digest=current_digest,
                inventory_authority=self.snapshot.inventory_authority,
                one_brain=True,
                providers=tuple(sorted(providers, key=lambda item: item.provider_id)),
                engines=tuple(sorted(engines, key=lambda item: item.engine_id)),
            )
        except Exception as error:
            raise RegistryContractError(f"mutation result is invalid: {error}") from error
        return VersionedEngineRegistry(next_snapshot)


@lru_cache(maxsize=1)
def get_engine_registry() -> VersionedEngineRegistry:
    """Load and validate the committed Registry once per process."""

    return VersionedEngineRegistry.load()


__all__ = [
    "MAX_REGISTRY_BYTES",
    "REGISTRY_PATH",
    "VersionedEngineRegistry",
    "canonical_registry_bytes",
    "get_engine_registry",
]
