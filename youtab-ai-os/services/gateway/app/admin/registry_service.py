"""Owner console operations on the Engine Registry: add, name, remove.

Three capabilities the Owner asked for by number, and what each one actually
required:

1. **Add an engine with its API.** The Registry deliberately holds no endpoint
   and no credential, so registering an engine was never the whole job — an
   engine could be registered, named, activated and bound and still have
   nowhere to send a request, because the endpoint lived in a dict literal in
   the executor registry. This writes both: the governed inventory record AND
   the provider connection (endpoint + credential env var NAME) that makes it
   reachable.

2. **Name the model.** The name that decides routing is
   ``legacy_projection.product_alias`` on the registry record — not the profile
   catalogue's ``public_label``, which is what the binding console edits, and
   not the ``introduction`` text, which is prose. Getting this wrong is easy and
   silent: you can rebind a tier all day and chat will not move, because
   ``capability_routing`` reads the alias.

3. **Remove.** Delegated to the governed ``remove_engine`` / ``remove_provider``
   mutations, whose refusals this layer does not reimplement.

Nothing here decides anything. Every write goes through
:func:`app.engine_registry.mutate.run_mutation`, the same call the command line
makes, so anything the CLI refuses is refused here with the same message for the
same reason. What changes is only that the Owner can reach it from the console
instead of from a shell on the host.

A05/A09: no credential VALUE enters this module. The console sends the NAME of
an environment variable; :class:`ProviderConnection` refuses anything shaped
like a secret; and the only thing reported back about a key is whether the
variable is non-empty.
"""

from __future__ import annotations

import logging
import re
from contextlib import suppress
from typing import Any

from app.core.brand_lint import find_brand_leaks
from app.engine_registry import registry as registry_mod
from app.engine_registry.connections import (
    ProviderConnection,
    ProviderConnectionError,
    load_connections,
    remove_connection,
    upsert_connection,
)
from app.engine_registry.contracts import (
    EvidenceReference,
    MutationAction,
    RegistryContractError,
    _reject_secret_values,
    utc_now,
)
from app.engine_registry.mutate import (
    MutationCommandError,
    build_mutation,
    run_mutation,
    write_atomically,
)
from app.engine_registry.registry import (
    REGISTRY_PATH,
    VersionedEngineRegistry,
    canonical_registry_bytes,
)
from pydantic import TypeAdapter, ValidationError

log = logging.getLogger(__name__)

_IDENTIFIER = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

#: Only what an OpenAI-compatible engine can actually be asked to do today. A
#: console offering a modality no adapter implements would let the Owner declare
#: a capability the runtime cannot honour — which is the exact failure the
#: capability-routing module exists to prevent, arriving through the front door.
_SUPPORTED_MODALITIES: frozenset[str] = frozenset({"text", "image"})


class RegistryAdminError(RuntimeError):
    """A console operation was refused. Never carries a credential."""


def _refuse(message: str) -> None:
    raise RegistryAdminError(message)


def _fresh_registry() -> VersionedEngineRegistry:
    """Re-read the Registry, defeating the process-wide cache.

    Every mutation is a compare-and-swap against ``base_revision``, so a stale
    snapshot does not corrupt anything — it produces a refusal. But a console
    that reliably refuses the first click and succeeds on the second is a
    console people stop trusting, so the read is fresh.
    """
    registry_mod.get_engine_registry.cache_clear()
    return VersionedEngineRegistry.load()


def _next_version(current: str) -> str:
    major, minor, patch = (int(part) for part in current.split("."))
    return f"{major}.{minor}.{patch + 1}"


def _apply_in_memory(
    registry: VersionedEngineRegistry,
    *,
    action: MutationAction,
    audit_ref: str,
    provider: dict[str, Any] | None = None,
    engine: dict[str, Any] | None = None,
) -> VersionedEngineRegistry:
    """One governed mutation, validated in full, producing no write.

    ``apply_mutation`` already performs no I/O — it returns a new snapshot — so
    this is the same validation the CLI runs, just held in memory long enough
    for the next mutation to build on it.
    """
    mutation = _guard(
        build_mutation,
        registry=registry,
        action=action,
        next_version=_next_version(registry.snapshot.registry_version),
        audit_ref=audit_ref,
        provider=provider,
        engine=engine,
    )
    try:
        return registry.apply_mutation(mutation)
    except Exception as error:
        raise RegistryAdminError(str(error)) from None


def _guard(fn, *args, **kwargs):
    """Run a governed operation, mapping its refusal to this layer's error.

    Pydantic wraps a validator's ``ValueError`` in a ``ValidationError`` whose
    ``str()`` is a multi-line blob with a docs URL. That reaches the panel as
    the refusal text, so the message the validator actually wrote — the one
    naming what to fix — is extracted rather than buried.
    """
    try:
        return fn(*args, **kwargs)
    except (MutationCommandError, ProviderConnectionError) as error:
        raise RegistryAdminError(str(error)) from None
    except ValidationError as error:
        reasons = [
            str(item.get("msg", "")).removeprefix("Value error, ") for item in error.errors()
        ]
        raise RegistryAdminError("; ".join(r for r in reasons if r) or str(error)) from None


# ---------------------------------------------------------------------------
# Read.
# ---------------------------------------------------------------------------


def inventory() -> dict[str, Any]:
    """Everything the console needs to render the engine table.

    Reports capability, public name, reachability and credential PRESENCE side
    by side, because those are four independent reasons an engine will not
    answer and they are constantly mistaken for one another. An engine can pass
    all seven governance states, carry the right name, and still refuse every
    turn because nobody set its API key — and "not routable" on its own sends
    the operator to attest states that were never the problem.
    """
    registry = _fresh_registry()
    connections = load_connections()

    engines: list[dict[str, Any]] = []
    for engine in registry.snapshot.engines:
        projection = engine.legacy_projection
        connection = connections.get(engine.provider_id)
        engines.append(
            {
                "engine_id": engine.engine_id,
                "provider_id": engine.provider_id,
                "model_id": engine.model_id,
                "variant": engine.variant,
                "product_name": getattr(projection, "product_alias", None) if projection else None,
                "adapter": getattr(projection, "executor_adapter", None) if projection else None,
                "modalities": [str(m) for m in (engine.capabilities.modalities or [])],
                "deployment_mode": str(
                    getattr(engine.deployment_mode, "value", engine.deployment_mode)
                ),
                # Whether this engine can be dispatched at all: it needs both an
                # adapter binding and a declared connection for its provider.
                "reachable": bool(
                    projection
                    and getattr(projection, "executor_adapter", None)
                    and (connection is not None or engine.provider_id == "ollama")
                ),
            }
        )

    providers = []
    for provider in registry.snapshot.providers:
        connection = connections.get(provider.provider_id)
        providers.append(
            {
                "provider_id": provider.provider_id,
                "display_name": provider.display_name,
                "base_url": connection.base_url if connection else None,
                # The NAME only. The value never leaves the process.
                "auth_env_var": connection.auth_env_var if connection else None,
                "credential_mode": connection.effective_credential_mode if connection else None,
                # A boolean, and only ever a boolean: it distinguishes "you have
                # not installed the key" from "the key is wrong" without the key
                # itself passing through a response body or a screenshot.
                "credential_present": connection.credential_present() if connection else False,
                "engine_count": sum(
                    1 for e in registry.snapshot.engines if e.provider_id == provider.provider_id
                ),
            }
        )

    return {
        "registry_version": registry.snapshot.registry_version,
        "revision": registry.snapshot.revision,
        "providers": sorted(providers, key=lambda item: item["provider_id"]),
        "engines": sorted(engines, key=lambda item: item["engine_id"]),
    }


# ---------------------------------------------------------------------------
# Capability 1 — add an engine, with the API it speaks to.
# ---------------------------------------------------------------------------


def _engine_record(
    *,
    engine_id: str,
    provider_id: str,
    model_id: str,
    family: str,
    modalities: list[str],
    context_window: int,
    tool_calling: bool,
    evidence_ref: str,
    product_name: str | None,
) -> dict[str, Any]:
    """A complete WP-06 engine descriptor for a newly added cloud engine.

    Every governance field starts at its deny-by-default value. An engine
    arrives ``enabled=false``, unevaluated, with no approved routes and no
    installed credential attested — so adding one from the console cannot put it
    in front of a user. Admission is the activation journal's decision and stays
    a separate, audited set of clicks.
    """
    return {
        "engine_id": engine_id,
        "provider_id": provider_id,
        "model_id": model_id,
        # The string that goes on the wire. Same as model_id: the console asks
        # for the provider's own model name once, and it is used verbatim.
        "variant": model_id,
        "family": family,
        "adapter_version": "openai_compat_v1",
        "owner_authorization": "legacy_unverified",
        "enabled": False,
        "deployment_mode": "cloud",
        "regions": ["global"],
        "data_egress": True,
        "capabilities": {
            "context_window": context_window,
            "modalities": modalities,
            "structured_output": False,
            "tool_calling": tool_calling,
            "function_calling": False,
            "native_state": False,
            "prompt_cache": False,
            "semantic_streaming": True,
            "cancellation": False,
            "retry": False,
            "usage_accounting": True,
            "cost_profile": "metered_external",
            "extensions": [],
        },
        "evaluation_status": {
            "status": "unverified",
            "suite_id": None,
            "evidence_ref": None,
            "evaluated_at": None,
            "valid_until": None,
        },
        "approved_routes": [],
        "policy_evidence_refs": [],
        "credential_installation": "unknown",
        "credential_evidence_ref": None,
        "runtime_activation": "unknown",
        "runtime_evidence_ref": None,
        "production_admission": "unknown",
        "production_evidence_ref": None,
        "rollback_target": {
            "registry_version": "1.0.0",
            "engine_id": engine_id,
            "adapter_version": "openai_compat_v1",
            "evidence_ref": "owner/console-engine-addition",
        },
        "provenance": {
            "source": "owner_control_plane",
            "source_ref": evidence_ref,
            "recorded_at": utc_now().isoformat(),
        },
        "legacy_projection": {
            "capability_matrix_order": None,
            "executor_adapter": "openai_compat",
            "product_alias": product_name,
        },
    }


def _provider_record(provider_id: str, *, audit_ref: str) -> dict[str, Any]:
    """A WP-06 provider descriptor for a vendor the Owner is introducing.

    ``authorization.status`` is ``legacy_unverified`` and the disclosure is
    marked incomplete, both deliberately. Authorising a provider is an Owner
    attestation about data processing, residency and training-on-inputs; a
    console form that set it to AUTHORIZED would let a dropdown stand in for
    that judgement.
    """
    return {
        "provider_id": provider_id,
        "display_name": provider_id,
        "provider_type": "external",
        "authorization": {
            "status": "legacy_unverified",
            "owner_identity": None,
            "authorization_ref": None,
            "authorized_at": None,
        },
        "disclosure": {
            "complete": False,
            "provider_processing": "external processing; owner-registered, attestation pending",
            "data_egress": True,
            "endpoint_and_subprocessor": "not recorded",
            "residency": "not recorded",
            "retention": "not recorded",
            "training_on_inputs": "not recorded",
            "evidence_refs": [],
        },
        "provenance": {
            "source": "owner_control_plane",
            "source_ref": audit_ref,
            "recorded_at": utc_now().isoformat(),
        },
        "legacy_projection": None,
    }


def add_engine(
    *,
    engine_id: str,
    provider_id: str,
    model_id: str,
    base_url: str,
    auth_env_var: str | None,
    credential_mode: str | None = None,
    family: str = "openai",
    modalities: list[str] | None = None,
    context_window: int = 0,
    tool_calling: bool = False,
    tool_calling_evidence_ref: str | None = None,
    product_name: str | None = None,
    actor: str,
    apply: bool = False,
) -> dict[str, Any]:
    """Register a new engine and how to reach it.

    Up to three governed writes, in an order chosen so a partial failure never
    leaves a reachable engine nobody declared:

    1. the provider record, if the vendor is new;
    2. the engine record — created disabled, unevaluated, un-admitted;
    3. the connection, LAST, because it is the only one that makes a request
       physically possible.

    ``apply=False`` runs every validation and writes nothing, which is the
    default posture for the same reason the CLI's is: a governed write should be
    the verb you have to type.
    """
    modalities = modalities or ["text"]

    if not _IDENTIFIER.match(engine_id):
        _refuse("engine id must be letters, digits, dot, dash or underscore")
    if not engine_id.startswith(f"{provider_id}."):
        # Not cosmetic. Engine ids sort into the canonical file and an operator
        # reads them as provider-qualified; one that lies about its provider is
        # a row that looks like it belongs to a vendor it does not.
        _refuse(f"engine id must begin with '{provider_id}.' so it names its own provider")
    unsupported = sorted(set(modalities) - _SUPPORTED_MODALITIES)
    if unsupported:
        _refuse(
            f"unsupported modality: {', '.join(unsupported)}. "
            f"This adapter can carry {', '.join(sorted(_SUPPORTED_MODALITIES))}."
        )
    if product_name is not None:
        _assert_name_is_a_product_name(product_name)
    if tool_calling and not tool_calling_evidence_ref:
        _refuse("tool calling requires a physical-model evidence reference")
    if tool_calling_evidence_ref and not tool_calling:
        _refuse("tool calling evidence requires tool_calling=true")
    if tool_calling_evidence_ref:
        try:
            TypeAdapter(EvidenceReference).validate_python(tool_calling_evidence_ref)
            _reject_secret_values(tool_calling_evidence_ref)
        except (RegistryContractError, ValidationError):
            _refuse("invalid or secret-shaped tool calling evidence reference")

    registry = _fresh_registry()
    if any(e.engine_id == engine_id for e in registry.snapshot.engines):
        _refuse(f"{engine_id} already exists — rename or remove it first")

    # Built before any write, so a malformed connection is refused while the
    # Registry is still untouched.
    connection = _guard(
        ProviderConnection,
        provider_id=provider_id,
        base_url=base_url,
        auth_env_var=auth_env_var,
        credential_mode=credential_mode,
    )

    audit_ref = tool_calling_evidence_ref or f"owner/console-engine-addition/{engine_id}"
    provider_is_new = not any(p.provider_id == provider_id for p in registry.snapshot.providers)

    # Chained in memory, then written once.
    #
    # Two separate `run_mutation` calls would each read the file back, which
    # breaks the PREVIEW outright: with `apply=False` the provider is never
    # written, so previewing the engine fails with "Engine references missing
    # Provider" — the operator is told their new vendor does not exist while
    # they are in the middle of creating it. Chaining in memory makes the
    # preview validate the same two-step result the write produces.
    #
    # It is also the stronger guarantee for the write. One `os.replace` cannot
    # be interrupted between the provider and the engine, so the Registry never
    # holds a vendor with no engines that nobody asked for.
    steps: list[dict[str, Any]] = []
    working = registry
    if provider_is_new:
        working = _apply_in_memory(
            working,
            action=MutationAction.UPSERT_PROVIDER,
            audit_ref=audit_ref,
            provider=_provider_record(provider_id, audit_ref=audit_ref),
        )
        steps.append({"action": "upsert_provider", "provider_id": provider_id})

    working = _apply_in_memory(
        working,
        action=MutationAction.UPSERT_ENGINE,
        audit_ref=audit_ref,
        engine=_engine_record(
            engine_id=engine_id,
            provider_id=provider_id,
            model_id=model_id,
            family=family,
            modalities=modalities,
            context_window=context_window,
            tool_calling=tool_calling,
            evidence_ref=audit_ref,
            product_name=product_name,
        ),
    )
    steps.append({"action": "upsert_engine", "engine_id": engine_id})

    if apply:
        write_atomically(REGISTRY_PATH, canonical_registry_bytes(working.snapshot))
        registry_mod.get_engine_registry.cache_clear()
        # Written after the Registry accepted the record: a connection to an
        # engine that does not exist is reachable configuration for nothing.
        upsert_connection(connection)
        _rebind_executors()
        log.warning(
            "registry_admin outcome=engine_added engine_id=%s provider=%s actor=%s "
            "credential_present=%s",
            engine_id,
            provider_id,
            actor,
            connection.credential_present(),
        )

    return {
        "applied": bool(apply),
        "engine_id": engine_id,
        "provider_id": provider_id,
        "provider_created": provider_is_new,
        "product_name": product_name,
        # Reported so the console can say "registered, but the key is missing"
        # rather than letting the Owner discover it on the first real turn.
        "credential_present": connection.credential_present(),
        "auth_env_var": connection.auth_env_var,
        "steps": steps,
        "next_step": (
            "This engine is registered and disabled. Activate it in the governance "
            "journal before it can serve, and bind a tier to it before automatic "
            "routing will choose it."
        ),
    }


def _rebind_executors() -> None:
    """Make a newly added engine dispatchable without a redeploy."""
    try:
        from app.youtab_chat.executors.registry import refresh_from_registry

        refresh_from_registry()
    except Exception as error:  # pragma: no cover - never break the write
        # The write already succeeded and is durable. A failure here means the
        # engine needs a restart to dispatch, which is a smaller problem than an
        # inventory the console believes it did not create.
        log.error(
            "registry_admin outcome=executor_rebind_failed error=%s restart_required=true",
            type(error).__name__,
        )


# ---------------------------------------------------------------------------
# Capability 2 — name the model.
# ---------------------------------------------------------------------------


def _assert_name_is_a_product_name(name: str) -> None:
    """ADR-0020 Layer 1, enforced where the name is set rather than where it
    is displayed.

    This string becomes a routing tier and appears on a user surface, so a
    substrate name typed into the console would leak the underlying model to
    every user of that tier. Checked server-side because a client-side check is
    a suggestion.
    """
    candidate = name.strip()
    if not candidate:
        _refuse("a product name may not be blank")
    if len(candidate) > 64:
        _refuse("a product name may not exceed 64 characters")
    leaks = find_brand_leaks(candidate)
    if leaks:
        _refuse(
            f"{candidate!r} contains a provider or model name ({', '.join(leaks)}). "
            "A tier name is shown to users and must be yours, not the vendor's."
        )


def set_product_name(
    *, engine_id: str, product_name: str | None, actor: str, apply: bool = False
) -> dict[str, Any]:
    """Set (or clear) the public name this engine answers under.

    This is the name that MOVES TRAFFIC. Routing resolves tiers by
    ``legacy_projection.product_alias``, so this — not the profile catalogue's
    label, and not the introduction text — is what decides which turns an engine
    takes.

    One engine, one public name, and one engine per name: two engines sharing a
    name would make the tier a fiction, and a user choosing between two labels
    for the same thing is choosing nothing.
    """
    registry = _fresh_registry()
    engine = next((e for e in registry.snapshot.engines if e.engine_id == engine_id), None)
    if engine is None:
        _refuse(f"unknown engine: {engine_id}")
    assert engine is not None  # for type checkers; _refuse always raises

    if product_name is not None:
        _assert_name_is_a_product_name(product_name)
        product_name = product_name.strip()
        clash = next(
            (
                e.engine_id
                for e in registry.snapshot.engines
                if e.engine_id != engine_id
                and e.legacy_projection
                and e.legacy_projection.product_alias == product_name
            ),
            None,
        )
        if clash:
            _refuse(f"{product_name!r} is already the public name of {clash}")

    previous = engine.legacy_projection.product_alias if engine.legacy_projection else None
    if previous is not None and product_name != previous:
        # Renaming an engine a tier is currently bound to would break the
        # catalogue at load: it refuses a binding whose engine publishes a
        # different alias than the profile's public label. Refused here with the
        # tier named, rather than discovered on the next restart.
        bound_by = _profiles_binding(engine_id, expecting_label=previous)
        if bound_by:
            _refuse(
                f"{engine_id} currently answers as {previous!r} for "
                f"{', '.join(bound_by)}. Rebind those tiers before renaming it."
            )

    record = engine.model_dump(mode="json")
    projection = record.get("legacy_projection") or {
        "capability_matrix_order": None,
        "executor_adapter": None,
        "product_alias": None,
    }
    projection["product_alias"] = product_name
    record["legacy_projection"] = projection

    diff = _guard(
        run_mutation,
        path=REGISTRY_PATH,
        action=MutationAction.UPSERT_ENGINE,
        next_version=_next_version(registry.snapshot.registry_version),
        audit_ref=f"owner/console-engine-naming/{engine_id}",
        record=record,
        retire_engine_id=None,
        apply=apply,
    )
    if apply:
        log.warning(
            "registry_admin outcome=engine_renamed engine_id=%s from=%s to=%s actor=%s",
            engine_id,
            previous,
            product_name,
            actor,
        )
    return {
        "applied": bool(apply),
        "engine_id": engine_id,
        "previous_product_name": previous,
        "product_name": product_name,
        "diff": diff,
    }


def _profiles_binding(engine_id: str, *, expecting_label: str) -> list[str]:
    """Tiers whose CURRENT binding names this engine under ``expecting_label``."""
    try:
        from app.engine_registry.profiles import LogicalProfileCatalogue

        catalogue = LogicalProfileCatalogue.load()
    except Exception:  # pragma: no cover - an unloadable catalogue is its own error
        return []
    found = []
    for profile in catalogue.snapshot.profiles:
        current = profile.current_binding()
        if current is not None and engine_id in current.engine_ids():
            found.append(f"{profile.profile_id} ({profile.public_label})")
    return found


# ---------------------------------------------------------------------------
# Capability 3 — remove.
# ---------------------------------------------------------------------------


def remove_engine(*, engine_id: str, actor: str, apply: bool = False) -> dict[str, Any]:
    """Delete an engine record outright. Refusals come from the governed path."""
    registry = _fresh_registry()
    diff = _guard(
        run_mutation,
        path=REGISTRY_PATH,
        action=MutationAction.REMOVE_ENGINE,
        next_version=_next_version(registry.snapshot.registry_version),
        audit_ref=f"owner/console-engine-removal/{engine_id}",
        record=None,
        retire_engine_id=None,
        remove_engine_id=engine_id,
        apply=apply,
    )
    if apply:
        log.warning("registry_admin outcome=engine_removed engine_id=%s actor=%s", engine_id, actor)
    return {"applied": bool(apply), "engine_id": engine_id, "diff": diff}


def remove_provider(*, provider_id: str, actor: str, apply: bool = False) -> dict[str, Any]:
    """Delete a provider once nothing points at it, and forget how to reach it."""
    connection = load_connections().get(provider_id)
    if apply and connection and connection.effective_credential_mode == "backend" and connection.credential_present():
        _refuse("delete the backend provider credential before removing its provider")
    registry = _fresh_registry()
    diff = _guard(
        run_mutation,
        path=REGISTRY_PATH,
        action=MutationAction.REMOVE_PROVIDER,
        next_version=_next_version(registry.snapshot.registry_version),
        audit_ref=f"owner/console-provider-removal/{provider_id}",
        record=None,
        retire_engine_id=None,
        remove_provider_id=provider_id,
        apply=apply,
    )
    if apply:
        # Only after the Registry accepted it. Dropping the connection first
        # would leave a vendor that still exists and can no longer be reached,
        # which is the one state neither file can describe.
        #
        # A provider with no declared connection is legitimate — one whose
        # engines were all local, or one registered before connections became
        # data — so its absence is not an error to report.
        with suppress(ProviderConnectionError):
            remove_connection(provider_id)
        log.warning(
            "registry_admin outcome=provider_removed provider_id=%s actor=%s",
            provider_id,
            actor,
        )
    return {"applied": bool(apply), "provider_id": provider_id, "diff": diff}


__all__ = [
    "RegistryAdminError",
    "add_engine",
    "inventory",
    "remove_engine",
    "remove_provider",
    "set_product_name",
]
