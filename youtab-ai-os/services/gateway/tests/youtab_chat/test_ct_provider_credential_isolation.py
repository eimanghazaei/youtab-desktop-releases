"""Contract tests — each provider gets its own endpoint and credential.

The production failure: Moonshot engines bind to the ``openai_compat`` adapter
because they speak the same wire shape as Z.AI. A single shared executor
instance was configured with Z.AI's base URL and ZAI_API_KEY, so a correctly
routed kimi-k3 request was dispatched to **Z.AI with Z.AI's (dead) key** and
rejected after routing. The wire shape is shared; the endpoint and secret are
emphatically not.

Z.AI itself was decommissioned on 2026-08-08 — it never issued a working key —
and the tests that pinned its isolation went with it. The property they were
guarding did not: every remaining OpenAI-compatible provider is still checked
here for its own endpoint, its own credential, and its own executor instance,
because the crossing those tests caught is a property of the SHAPE of this
registry, not of the two vendors that happened to expose it first.
"""

from __future__ import annotations

from app.youtab_chat.executors.openai_compat import OpenAICompatExecutor
from app.youtab_chat.executors.registry import EXECUTORS


def _for(provider: str, variant: str):
    return EXECUTORS[(provider, variant)]


def test_ct_moonshot_engines_do_not_use_another_vendors_endpoint():
    """The exact bug: K3 must not be sent anywhere but Moonshot."""
    ex = _for("moonshot", "kimi-k3")
    assert "moonshot.ai" in ex.base_url
    assert "openai.com" not in ex.base_url
    assert "deepseek" not in ex.base_url


def test_ct_the_vision_engine_keeps_its_own_endpoint():
    """Homa's engine is OpenAI's, and must be dispatched to OpenAI.

    This is the same shape as the original defect, on the pairing that replaced
    it: gpt-4o became the only image-capable engine when the GLM tiers were
    decommissioned, and it binds to the same ``openai_compat`` adapter class as
    Moonshot and DeepSeek.
    """
    ex = _for("openai", "gpt-4o")
    assert "openai.com" in ex.base_url
    assert "moonshot" not in ex.base_url


def test_ct_each_provider_has_a_distinct_executor_instance():
    """Shared implementation, separate configuration."""
    assert _for("moonshot", "kimi-k3") is not _for("openai", "gpt-4o")
    assert _for("deepseek", "deepseek-v4-flash") is not _for("moonshot", "kimi-k3")


def test_ct_every_moonshot_engine_uses_the_moonshot_credential():
    for variant in ("kimi-k3", "kimi-k2.7-code", "kimi-k2.7-code-highspeed"):
        ex = _for("moonshot", variant)
        # Only the env var NAME is held; the value is read per request.
        assert ex._auth_token_env == "MOONSHOT_API_KEY"  # noqa: S105 - name, not value


def test_ct_the_vision_engine_uses_the_openai_credential():
    assert _for("openai", "gpt-4o")._auth_token_env == "OPENAI_API_KEY"  # noqa: S105


def test_ct_no_two_providers_share_a_credential():
    """The property the deleted per-vendor tests were instances of.

    Stated once over whatever the registry actually holds, so a provider added
    from the Owner console is covered the moment it is registered rather than
    when somebody remembers to write it a test.
    """
    from app.youtab_chat.executors.registry import _OPENAI_COMPAT_BY_PROVIDER

    envs = [ex._auth_token_env for ex in _OPENAI_COMPAT_BY_PROVIDER.values()]
    assert len(envs) == len(set(envs)), f"two providers share a credential: {envs}"


def test_ct_local_ollama_still_needs_no_credential():
    """Regression guard: the local daemon is unauthenticated on-host."""
    assert _for("ollama", "qwen3.5:9b")._auth_token_env is None


# ---------------------------------------------------------------------------
# Path construction — the second, latent bug.
# ---------------------------------------------------------------------------


def test_ct_base_url_already_ending_v1_is_not_doubled():
    """Moonshot publishes .../v1; appending /v1/chat/completions gave a 404."""
    ex = OpenAICompatExecutor(base_url="https://api.moonshot.ai/v1")
    assert ex._chat_path() == "/chat/completions"


def test_ct_base_url_without_version_still_gets_the_full_path():
    for base in ("http://localhost:11434", "https://api.example.test/api/paas/v4"):
        assert OpenAICompatExecutor(base_url=base)._chat_path() == "/v1/chat/completions"


def test_ct_trailing_slash_does_not_defeat_the_check():
    ex = OpenAICompatExecutor(base_url="https://api.moonshot.ai/v1/")
    assert ex._chat_path() == "/chat/completions"


def test_ct_the_live_moonshot_engine_resolves_to_a_single_v1():
    """End-to-end URL shape for the engine that failed in production."""
    ex = _for("moonshot", "kimi-k3")
    full = ex.base_url.rstrip("/") + ex._chat_path()
    assert full == "https://api.moonshot.ai/v1/chat/completions"
    assert "/v1/v1/" not in full
