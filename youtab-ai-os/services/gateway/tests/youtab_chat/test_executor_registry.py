"""Capability 2 — registry register/lookup tests."""

from __future__ import annotations

import pytest

from app.cognitive.model_router.models import ModelFamily, ModelIdentity
from app.engine_registry import get_engine_registry
from app.youtab_chat.executors import OllamaExecutor
from app.youtab_chat.executors.protocol import (
    ExecutionRequest,
    ExecutionResult,
    ExecutorProtocol,
    TokenFrame,
)
from app.youtab_chat.executors.registry import (
    EXECUTORS,
    ExecutorNotRegistered,
    lookup,
    register,
)


# ---------------------------------------------------------------------------
# ct_* fixtures.
# ---------------------------------------------------------------------------


class _CTNullExecutor:
    """Synthetic ct_* executor used only to exercise the registry."""

    async def execute(self, request: ExecutionRequest) -> ExecutionResult:
        return ExecutionResult(
            content="ct_null",
            model_identity=request.model_identity,
            finish_reason="stop",
        )

    async def stream(self, request: ExecutionRequest):
        if False:
            yield TokenFrame()


def _ct_identity(provider: str = "ollama", variant: str = "qwen2.5-coder:14b") -> ModelIdentity:
    return ModelIdentity(provider=provider, family=ModelFamily.QWEN, variant=variant)


# ---------------------------------------------------------------------------
# Default registration at import time.
# ---------------------------------------------------------------------------


def test_ct_default_ollama_executor_registered_at_import() -> None:
    """The day-one Ollama qwen2.5-coder:14b registration is present without
    any explicit caller action — simply importing the package suffices."""
    assert ("ollama", "qwen2.5-coder:14b") in EXECUTORS
    assert isinstance(EXECUTORS[("ollama", "qwen2.5-coder:14b")], OllamaExecutor)


def test_ct_default_binding_is_projected_from_engine_registry() -> None:
    """WP-06: EXECUTORS is dispatch implementation, never fleet truth."""
    # Canonical engine_id order — what apply_mutation guarantees. The list was
    # previously in registration order because the Kimi rows were hand-appended
    # before the governed mutation command existed; the first governed write
    # sorted the file. Membership is what this test is about, and the order can
    # no longer drift because every write goes through the same sort.
    assert get_engine_registry().legacy_executor_bindings() == [
        # DeepSeek tiers (2026-08-01) — same shared OpenAI-compatible executor
        # implementation, its own endpoint and its own credential.
        ("deepseek", "deepseek-v4-flash", "deepseek", "openai_compat"),
        ("deepseek", "deepseek-v4-pro", "deepseek", "openai_compat"),
        # Kimi/Moonshot tiers (2026-07-26) — same shared executor, additive.
        ("moonshot", "kimi-k2.7-code", "glm", "openai_compat"),
        ("moonshot", "kimi-k2.7-code-highspeed", "glm", "openai_compat"),
        ("moonshot", "kimi-k3", "glm", "openai_compat"),
        ("ollama", "qwen2.5-coder:14b", "qwen", "ollama"),
        ("ollama", "qwen3.5:9b", "qwen", "ollama"),
        # The vision engine (2026-08-08). The five GLM tiers that used to sit
        # here went with the Z.AI decommission, and Homa moved to this engine —
        # the only registered one that declares the image modality. It gained an
        # adapter binding in the same change, because a tier bound to an engine
        # with no adapter raises ExecutorNotRegistered rather than answering.
        ("openai", "gpt-4o", "openai", "openai_compat"),
    ]


def test_ct_default_ollama_lookup_returns_ollama_executor() -> None:
    executor = lookup(_ct_identity())
    assert isinstance(executor, OllamaExecutor)


# ---------------------------------------------------------------------------
# register() — idempotent for identical; raise on conflict.
# ---------------------------------------------------------------------------


def test_ct_register_new_provider_succeeds() -> None:
    """Registering a previously-unknown (provider, variant) tuple succeeds."""
    nullx = _CTNullExecutor()
    ident = _ct_identity(provider="ct_provider", variant="ct_variant_a")
    try:
        register(model_identity=ident, executor=nullx)
        assert lookup(ident) is nullx
    finally:
        EXECUTORS.pop(("ct_provider", "ct_variant_a"), None)


def test_ct_register_same_executor_twice_is_idempotent() -> None:
    """Re-registering the SAME executor instance is allowed (re-import safe)."""
    nullx = _CTNullExecutor()
    ident = _ct_identity(provider="ct_provider", variant="ct_variant_b")
    try:
        register(model_identity=ident, executor=nullx)
        register(model_identity=ident, executor=nullx)  # MUST NOT raise
        assert lookup(ident) is nullx
    finally:
        EXECUTORS.pop(("ct_provider", "ct_variant_b"), None)


def test_ct_register_different_executor_raises() -> None:
    """Re-registering a DIFFERENT executor on the same key MUST raise.
    Silent overwrite of a routing target is a class of mistake we refuse."""
    ident = _ct_identity(provider="ct_provider", variant="ct_variant_c")
    a = _CTNullExecutor()
    b = _CTNullExecutor()
    try:
        register(model_identity=ident, executor=a)
        with pytest.raises(ValueError) as exc:
            register(model_identity=ident, executor=b)
        assert "refusing silent overwrite" in str(exc.value)
    finally:
        EXECUTORS.pop(("ct_provider", "ct_variant_c"), None)


# ---------------------------------------------------------------------------
# lookup() — failure surface.
# ---------------------------------------------------------------------------


def test_ct_lookup_unknown_variant_raises_executor_not_registered() -> None:
    ident = _ct_identity(provider="ollama", variant="ct_variant_never_registered")
    with pytest.raises(ExecutorNotRegistered) as exc:
        lookup(ident)
    assert exc.value.provider == "ollama"
    assert exc.value.variant == "ct_variant_never_registered"


def test_ct_lookup_unknown_provider_raises_executor_not_registered() -> None:
    ident = _ct_identity(provider="ct_provider_unknown", variant="any")
    with pytest.raises(ExecutorNotRegistered):
        lookup(ident)


# ---------------------------------------------------------------------------
# Key shape: (provider, variant) only — family / fine_tune / adapter ignored.
# ---------------------------------------------------------------------------


def test_ct_registry_key_ignores_fine_tune_and_adapter() -> None:
    """A different fine_tune_id on the same (provider, variant) tuple
    resolves to the same executor instance. Routing decoration does not
    select implementations."""
    base = _ct_identity()
    decorated = ModelIdentity(
        provider=base.provider,
        family=base.family,
        variant=base.variant,
        fine_tune_id="ct_finetune_a",
        adapter_id="ct_adapter_b",
    )
    assert lookup(base) is lookup(decorated)


def test_ct_executor_protocol_runtime_check_against_ollama() -> None:
    """OllamaExecutor is a structural ExecutorProtocol implementation."""
    assert isinstance(OllamaExecutor(), ExecutorProtocol)
