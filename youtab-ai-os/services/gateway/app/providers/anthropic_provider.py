"""Anthropic engine adapter for the Youtab brain (additive; proves the A5 cache lever).

Contract: implements BaseProvider.chat, matching the sibling provider stubs.

Branding (ADR-0020): cloud-provider identity is disclosed only at the agent
layer, never inside the rebranded core. This adapter therefore emits NO
user-facing name; the display name ("Youtab Fast 0.1") and the model id are
REGISTRY DATA applied above this layer, so swapping the engine behind a name is
a data change invisible to every user.

Credential: the API key is read from the environment by the anthropic SDK's own
default variable, ANTHROPIC_API_KEY. No key value — and no key-name literal
beyond that SDK default — appears in this file, in config.yaml, or in any ADR.

Cost lever (ADR-0066 A5): the brain prepends a stable system + persona + memory
prefix on every call. Marking that prefix with cache_control lets every repeat
read it at ~0.1x instead of paying full price. This adapter puts the breakpoint
on the stable prefix and returns the raw usage so the caching is PROVEN with
numbers, not asserted.
"""
import os

from .base import BaseProvider

# Default engine bound to this adapter today (owner mapping -> "Youtab Fast 0.1").
# Overridable via env so the engine behind the adapter is a data choice, not a
# code edit — the precondition for registry-driven engine swaps.
DEFAULT_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5")

# --- Stable brain prefix ------------------------------------------------------
# Models the system + persona + memory the brain prepends on every call. It must
# be byte-identical between calls to be a valid cache prefix, and large enough to
# clear the model's minimum cacheable prefix (>=4096 tokens covers Opus 4.8 too,
# so the same proof holds after the planned engine swap).
_BRAIN_CHARTER = (
    "You are the Youtab engineering brain speaking through a replaceable engine. "
    "Preserve the full permitted capability of the engine behind you; never reduce "
    "its quality, speed, or cost-efficiency below what a competent direct caller "
    "would obtain. Every limit you apply must derive from an engine-declared value, "
    "not a hand-written constant. Record tokens in, out, and cached for every call. "
    "Answer factory-engineering questions precisely and only from provided context; "
    "when a deterministic tool would be cheaper and more correct than generating "
    "tokens, prefer the tool. This charter is fixed and identical on every request "
    "so that it can be cached at the provider and read cheaply on repeat."
)
# Deterministic padding — fixed content, no timestamps or randomness — so the
# prefix is stable across calls (a single varying byte would break the cache).
_POLICY_LINES = "\n".join(
    "Policy {:04d}: no layer may throttle, cap, or inflate the model; limits are "
    "engine-derived; caching is mandatory where supported; cost is measured per "
    "successful task, never asserted.".format(i)
    for i in range(1, 251)
)
DEFAULT_SYSTEM_PREFIX = _BRAIN_CHARTER + "\n\n" + _POLICY_LINES


class AnthropicProvider(BaseProvider):
    """Async adapter around the official anthropic SDK.

    Args:
        model: engine id (registry data; defaults to the owner-mapped engine).
        system_prefix: the stable brain prefix to cache; defaults to the built-in.
        use_cache: when True, marks the stable prefix with cache_control so the
            adapter exercises the A5 lever; False is the un-cached control path
            used by the proof harness to show the delta is real.
    """

    def __init__(self, model=DEFAULT_MODEL, system_prefix=None, use_cache=True):
        self.model = model
        self.system_prefix = (
            system_prefix if system_prefix is not None else DEFAULT_SYSTEM_PREFIX
        )
        self.use_cache = use_cache

    async def chat(self, message: str):
        # Imported lazily so merely importing this module never requires the SDK —
        # the gateway env may not carry `anthropic` until this provider is wired
        # into the live request path (a separate, later decision).
        import anthropic

        # The SDK reads ANTHROPIC_API_KEY from the environment by default; we pass
        # no key here, so no secret is ever named or held in this process's code.
        client = anthropic.AsyncAnthropic()

        # One stable system block. cache_control on it (when enabled) is the whole
        # lever: identical bytes on the next call are served from cache at ~0.1x.
        system_block = {"type": "text", "text": self.system_prefix}
        if self.use_cache:
            system_block["cache_control"] = {"type": "ephemeral"}

        try:
            resp = await client.messages.create(
                model=self.model,
                max_tokens=64,
                # Thinking disabled so output tokens stay tiny and near-constant,
                # isolating the measured cost delta to the cached INPUT under test.
                thinking={"type": "disabled"},
                system=[system_block],
                messages=[{"role": "user", "content": message}],
            )
        except Exception as exc:  # surface, don't swallow — matches sibling stubs
            return {
                "provider": "anthropic",
                "model": self.model,
                "error": type(exc).__name__,
                "message": str(exc),
            }

        text = "".join(
            b.text for b in resp.content if getattr(b, "type", None) == "text"
        )
        u = resp.usage
        return {
            "provider": "anthropic",  # internal telemetry only — never a user surface
            "model": self.model,      # registry data; not surfaced either
            "message": text,
            "usage": {
                "input_tokens": u.input_tokens,
                "output_tokens": u.output_tokens,
                # These two fields are the proof: a nonzero cache_read on the
                # repeat is the lever working.
                "cache_creation_input_tokens": getattr(
                    u, "cache_creation_input_tokens", 0
                )
                or 0,
                "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0)
                or 0,
            },
        }
