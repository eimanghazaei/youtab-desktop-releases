"""``EXECUTORS`` registry keyed by ``(provider, variant)``.

Cap 2 ships exactly one default registration: the local Ollama
executor against ``qwen2.5-coder:14b`` (the model named in ROADMAP §13
as the day-one local model). All other ``model_identity`` lookups
raise :class:`ExecutorNotRegistered` so the caller fails closed
rather than silently fall back.

Future executor slots — DOCUMENTATION ONLY:

* **Gemma 4** registration: future
  ``register(ModelIdentity(provider="ollama", family=ModelFamily.GEMMA,
  variant="gemma4:7b"), ollama_executor_singleton)``. Re-uses the
  EXISTING :class:`~.ollama.OllamaExecutor` — no new executor class.
* **DeepSeek V4 Flash**: future
  ``register(ModelIdentity(provider="deepseek", ..., variant="v4-flash"),
  DeepSeekExecutor())``. Needs a NEW executor class.
* **OpenAI gpt-4o / gpt-5**: future
  ``register(ModelIdentity(provider="openai", ..., variant="gpt-4o"),
  OpenAIExecutor())``. Needs a NEW executor class.

The (provider, variant) tuple is the minimal stable key; family is
descriptive metadata and fine_tune_id/adapter_id are routing-decoration
fields that do not affect which executor implementation handles the
call.
"""

from __future__ import annotations

from app.cognitive.model_router.models import ModelIdentity
from app.engine_registry import get_engine_registry

from .ollama import OllamaExecutor
from .openai_compat import OpenAICompatExecutor
from .protocol import ExecutorProtocol


class ExecutorNotRegistered(LookupError):  # noqa: N818 - public exception name is stable
    """No executor is registered for the requested ``model_identity``.

    Carries the (provider, variant) tuple in the message so the caller
    knows what to add. Does NOT carry the full ``ModelIdentity`` object
    to keep the error surface narrow.
    """

    def __init__(self, *, provider: str, variant: str) -> None:
        self.provider = provider
        self.variant = variant
        super().__init__(f"no executor registered for provider={provider!r} variant={variant!r}")


# Module-level registry. Keyed by (provider, variant). Cap 2 design lock:
# family / fine_tune_id / adapter_id are NOT part of the key — they are
# routing-decoration fields. Different fine-tunes of the same base model
# share an executor implementation; only the prompt routing varies.
EXECUTORS: dict[tuple[str, str], ExecutorProtocol] = {}


def register(
    *,
    model_identity: ModelIdentity,
    executor: ExecutorProtocol,
) -> None:
    """Register ``executor`` under ``(model_identity.provider, .variant)``.

    Re-registration with the **same** executor instance is idempotent —
    convenient for re-import safety in test envs that reload the module.
    Re-registration with a **different** executor object raises
    :class:`ValueError` — silent overwrite of a routing target is the
    kind of mistake that ships to production undetected.
    """
    key = (model_identity.provider, model_identity.variant)
    existing = EXECUTORS.get(key)
    if existing is None:
        EXECUTORS[key] = executor
        return
    if existing is executor:
        return
    raise ValueError(
        f"executor already registered for provider={model_identity.provider!r} "
        f"variant={model_identity.variant!r}; refusing silent overwrite"
    )


def lookup(model_identity: ModelIdentity) -> ExecutorProtocol:
    """Return the executor for ``model_identity`` or raise.

    Cap 2 design: this function does NOT consult the router. The caller
    is responsible for producing ``model_identity`` (from a JWT-config
    default in Layer-1 tests, or from ``DefaultModelSelector.select()``
    in 7.U.3 once the endpoint lands). Layer 1 does not perform
    policy-driven routing here.
    """
    key = (model_identity.provider, model_identity.variant)
    executor = EXECUTORS.get(key)
    if executor is None:
        raise ExecutorNotRegistered(
            provider=model_identity.provider,
            variant=model_identity.variant,
        )
    return executor


# ---------------------------------------------------------------------------
# Default implementations are bound from Registry compatibility facts.
# ``EXECUTORS`` remains an implementation dispatch map, never fleet truth.
# ---------------------------------------------------------------------------


_DEFAULT_OLLAMA: OllamaExecutor = OllamaExecutor()

# Which endpoint and credential a given provider's engines dispatch with.
#
# Several providers speak the same OpenAI-compatible wire shape, so they reuse
# the SAME executor implementation with a different endpoint + bearer token.
# One adapter INSTANCE per provider, never one shared instance: a single
# "openai_compat" executor was once hardcoded to one vendor's endpoint and
# credential, so engines from a second vendor — which legitimately bind to the
# same adapter *implementation* — were dispatched to the first vendor with the
# first vendor's key. The wire shape is shared; the endpoint and secret are not.
#
# The three rows this table used to hold as literals now come from
# ``app.engine_registry.connections``, a file the Owner writes through the
# console. That is the difference between a console that can describe a
# provider and one that can reach it: before, an engine added from the panel
# could be registered, named, activated and bound, and still had nowhere to
# send a request, because adding an endpoint meant editing this module and
# redeploying.
#
# Only the env var NAME crosses this boundary. The value is read per request
# from the process environment and is never stored, logged or echoed (A05/A09).
_OPENAI_COMPAT_BY_PROVIDER: dict[str, OpenAICompatExecutor] = {}


def _build_openai_compat_executors() -> dict[str, OpenAICompatExecutor]:
    """One configured adapter instance per declared provider connection."""
    from app.engine_registry.connections import load_connections
    from app.engine_registry.provider_credentials import load as load_provider_credential

    built: dict[str, OpenAICompatExecutor] = {}
    for provider_id, connection in load_connections().items():
        if connection.adapter != "openai_compat":
            continue
        built[provider_id] = OpenAICompatExecutor(
            # A deployment may still override the endpoint by environment, which
            # is how a staging host points at a sandbox without editing data.
            base_url_env=f"{provider_id.upper()}_BASE_URL",
            default_base_url=connection.base_url,
            auth_token_env=connection.auth_env_var,
            auth_token_provider=(
                (lambda provider_id=provider_id: load_provider_credential(provider_id))
                if connection.effective_credential_mode == "backend" else None
            ),
        )
    return built


def _register_defaults() -> None:
    """Register executor bindings from the Registry. Idempotent on re-import."""
    from app.cognitive.model_router.models import ModelFamily

    adapters: dict[str, ExecutorProtocol] = {
        "ollama": _DEFAULT_OLLAMA,
    }
    for provider, variant, family, adapter_name in get_engine_registry().legacy_executor_bindings():
        if adapter_name == "openai_compat":
            # Chosen by the engine's provider_id, so a new OpenAI-compatible
            # provider gets its OWN credential rather than borrowing another's.
            # Deny by default: a provider with no declared connection fails
            # loudly here instead of dispatching somewhere with the wrong key.
            #
            # Annotated as the protocol rather than the concrete class: both
            # branches assign into this name, and letting the first assignment
            # fix the type would make the second one an error.
            executor: ExecutorProtocol | None = _OPENAI_COMPAT_BY_PROVIDER.get(provider)
            if executor is None:
                raise ValueError(
                    f"OpenAI-compatible provider {provider!r} has no connection — "
                    "declare its endpoint and credential env var name first"
                )
        else:
            executor = adapters.get(adapter_name)
        if executor is None:
            raise ValueError(f"Registry executor adapter {adapter_name!r} has no implementation")
        register(
            model_identity=ModelIdentity(
                provider=provider,
                family=ModelFamily(family),
                variant=variant,
            ),
            executor=executor,
        )


def refresh_from_registry() -> None:
    """Re-read connections and Registry, and bind anything newly registered.

    Called after the Owner console writes, so an engine added from the panel
    takes its first request without a redeploy. That is the whole point of the
    panel — a console whose changes need a deploy is a form that files a ticket.

    Existing bindings are left alone. ``register`` refuses to replace a live
    routing target with a different executor object, and that refusal is worth
    more than the convenience of hot-swapping an endpoint: a request in flight
    must not have its destination change underneath it. A changed endpoint for
    an ALREADY-registered provider therefore still needs a restart, and the
    console says so rather than pretending otherwise.
    """
    for provider_id, executor in _build_openai_compat_executors().items():
        _OPENAI_COMPAT_BY_PROVIDER.setdefault(provider_id, executor)
    _register_defaults()


_OPENAI_COMPAT_BY_PROVIDER.update(_build_openai_compat_executors())
_register_defaults()


__all__ = [
    "EXECUTORS",
    "ExecutorNotRegistered",
    "lookup",
    "register",
]
