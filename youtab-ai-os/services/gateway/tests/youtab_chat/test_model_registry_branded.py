"""Unit tests for the branded model identity choke point - PR-1.

Scope (operator-locked 2026-06-10, PR-1 ONLY):

* Registry primitives - branded constants, frozenset shape,
  translation helpers, forward-looking entries, unmapped fallback.
* Sole-path sentinel guard - direct construction outside the factory
  raises (forged key, missing key, ``None`` key). Blocking
  condition (1).
* Defence-in-depth value-space validators - even with the real
  sentinel, raw provider or raw name is rejected.
* Factory translation - known pair, forward-looking entry, unmapped
  fallback.
* Frozen invariant - mutation rejected.
* Flat-wire serialiser - tuple shape, ``None`` case, sibling-not-
  nested JSON pin. Blocking condition (2).

Excluded from PR-1 (per operator scope):

* ``SAFE_USER_ERROR_DETAIL`` tests - PR-3.
* Static-grep / AST tripwire test - PR-4.
* End-to-end acceptance brand-no-leak - PR-3.

Naming convention: ``test_ct_*`` per the standing fixture/test
discipline rule (ct_ = "contract").
"""

from __future__ import annotations

import json

import pytest

from app.engine_registry import get_engine_registry

# The module-private sentinel is intentionally NOT exported. Tests
# that need the real key import it via the dunder path. Tests that
# verify forged keys do NOT import it (they forge their own).
from app.youtab_chat.model_registry import (
    _FACTORY_KEY,
    BRANDED_NAMES,
    BRANDED_PROVIDER,
    DEFAULT_BRANDED_NAME,
    YOUTAB_CODER,
    YOUTAB_CORE_FAST,
    YOUTAB_PRO,
    YOUTAB_REASONING,
    BrandedModelRef,
    branded_ref_to_wire_fields,
    is_known_raw_pair,
    to_branded_name,
    to_branded_provider,
)
from pydantic import ValidationError

# ---------------------------------------------------------------------------
# Section 1: registry primitives.
# ---------------------------------------------------------------------------


def test_ct_four_adr_0020_layer1_branded_identifiers_are_distinct() -> None:
    """The 4 Layer-1 branded names are all distinct strings."""
    names = {YOUTAB_CORE_FAST, YOUTAB_PRO, YOUTAB_CODER, YOUTAB_REASONING}
    assert len(names) == 4


def test_ct_branded_names_frozenset_contains_exactly_four_entries() -> None:
    """BRANDED_NAMES has exactly the 4 ADR 0020 Layer-1 names."""
    assert (
        frozenset({YOUTAB_CORE_FAST, YOUTAB_PRO, YOUTAB_CODER, YOUTAB_REASONING}) == BRANDED_NAMES
    )
    assert isinstance(BRANDED_NAMES, frozenset)


def test_ct_branded_provider_is_always_youtab_q1_lock() -> None:
    """Q1(a) lock: BRANDED_PROVIDER is the literal ``"youtab"``."""
    assert BRANDED_PROVIDER == "youtab"
    assert to_branded_provider() == "youtab"


def test_ct_default_branded_name_is_inside_branded_names() -> None:
    """The fallback target itself must be a valid branded name."""
    assert DEFAULT_BRANDED_NAME in BRANDED_NAMES


def test_ct_to_branded_name_known_pair_returns_branded() -> None:
    """A seeded raw pair maps to the expected branded name."""
    assert to_branded_name("ollama", "qwen2.5-coder:14b") == YOUTAB_CODER
    assert to_branded_name("ollama", "gemma3:4b") == YOUTAB_CORE_FAST
    assert to_branded_name("ollama", "qwen3:30b-a3b") == YOUTAB_PRO
    assert to_branded_name("ollama", "deepseek-r1:32b") == YOUTAB_REASONING


def test_ct_to_branded_name_unmapped_pair_returns_default_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Unmapped pair falls back to DEFAULT_BRANDED_NAME with INTERNAL log."""
    caplog.set_level("WARNING", logger="app.youtab_chat.model_registry")
    result = to_branded_name("future-provider", "future-model:99b")
    assert result == DEFAULT_BRANDED_NAME
    # The internal log carries the real names for ops triage - NEVER
    # surfaced to user.
    assert any(
        "future-provider" in rec.getMessage() and "future-model:99b" in rec.getMessage()
        for rec in caplog.records
    )


def test_ct_to_branded_name_result_is_always_in_branded_names() -> None:
    """Property-style guarantee: every translation result is branded."""
    candidates = [
        ("ollama", "qwen2.5-coder:14b"),
        ("ollama", "qwen2.5-coder:32b"),
        ("ollama", "qwen3:30b-a3b"),
        ("ollama", "gemma3:4b"),
        ("ollama", "deepseek-r1:32b"),
        ("ollama", "qwen3-coder:30b"),
        ("vllm", "qwen3:30b-a3b"),
        # Unmapped - exercises the fallback path.
        ("imaginary", "imaginary-model:1b"),
        ("imaginary", ""),
    ]
    for prov, name in candidates:
        assert to_branded_name(prov, name) in BRANDED_NAMES


def test_ct_is_known_raw_pair_true_for_seeded_false_otherwise() -> None:
    """The regression-suite helper (#239) returns True iff seeded."""
    assert is_known_raw_pair("ollama", "qwen2.5-coder:14b") is True
    assert is_known_raw_pair("ollama", "qwen3-coder:30b") is True
    assert is_known_raw_pair("vllm", "qwen3:30b-a3b") is True
    assert is_known_raw_pair("ollama", "nonexistent-model:0b") is False
    assert is_known_raw_pair("unknown-provider", "qwen2.5-coder:14b") is False


def test_ct_raw_mapping_is_exact_engine_registry_projection() -> None:
    """WP-06: branded categories cannot become Engine inventory.

    The count assertion this used to open with was a running tally of every
    engine ever registered — 13, then 18, then 23 — and each legitimate fleet
    change had to come with an edit here that proved nothing. The
    decommissioning of five GLM engines on 2026-08-08 is the case that shows
    why: the tally would have to shrink, and a shrinking literal cannot be told
    apart from an accidental loss.

    What the test is actually for is the PROJECTION property — every pair the
    registry publishes resolves, both directions agree, and no branded name
    exists that no engine backs. That is checked below over whatever the
    registry currently holds, so it stays true at any fleet size.
    """
    mapping = get_engine_registry().legacy_brand_mappings()
    assert mapping, "the registry must publish at least one branded pair"
    # The tiers the ladder depends on resolve to the approved models and
    # nothing else. Named individually because these three are load-bearing:
    # they are the rungs automatic routing actually uses.
    assert mapping[("deepseek", "deepseek-v4-flash")] == "Amour v0.3"
    assert mapping[("deepseek", "deepseek-v4-pro")] == "Alpha v0.6"
    assert mapping[("ollama", "qwen3.5:9b")] == "Eco v.01"
    for pair, branded_name in mapping.items():
        assert is_known_raw_pair(*pair)
        assert to_branded_name(*pair) == branded_name


# ---------------------------------------------------------------------------
# Section 2: sole-path sentinel guard - blocking condition (1).
#
# These tests prove that even though the value object is frozen
# Pydantic, a caller cannot construct one without holding the real
# module-private `_FACTORY_KEY` object. Frozen alone is illusory.
# ---------------------------------------------------------------------------


def test_ct_direct_construction_with_forged_key_raises() -> None:
    """A forged ``object()`` instance fails the ``is`` comparison."""
    forged = object()
    with pytest.raises(ValidationError) as exc_info:
        BrandedModelRef(
            construction_key=forged,
            provider=BRANDED_PROVIDER,
            name=YOUTAB_CODER,
        )
    # The rejection message must clearly point callers at .brand().
    msg = str(exc_info.value)
    assert "brand()" in msg or "factory" in msg


def test_ct_direct_construction_with_no_key_raises() -> None:
    """Missing ``construction_key`` field fails Pydantic validation."""
    with pytest.raises(ValidationError):
        BrandedModelRef(  # type: ignore[call-arg]
            provider=BRANDED_PROVIDER,
            name=YOUTAB_CODER,
        )


def test_ct_direct_construction_with_none_key_raises() -> None:
    """Explicit ``None`` key fails the ``is _FACTORY_KEY`` comparison."""
    with pytest.raises(ValidationError):
        BrandedModelRef(
            construction_key=None,
            provider=BRANDED_PROVIDER,
            name=YOUTAB_CODER,
        )


# ---------------------------------------------------------------------------
# Section 3: defence-in-depth value-space validators.
#
# Even with the real sentinel, the value object rejects raw substrate
# strings. If a future change weakens the sentinel guard, value-space
# pinning still catches the leak.
# ---------------------------------------------------------------------------


def test_ct_construction_with_real_sentinel_and_raw_provider_raises() -> None:
    """Real sentinel + raw provider -> validator still rejects."""
    with pytest.raises(ValidationError) as exc_info:
        BrandedModelRef(
            construction_key=_FACTORY_KEY,
            provider="ollama",  # raw - must be rejected
            name=YOUTAB_CODER,
        )
    msg = str(exc_info.value)
    assert "ollama" in msg
    assert "youtab" in msg.lower()


def test_ct_construction_with_real_sentinel_and_raw_name_raises() -> None:
    """Real sentinel + raw model name -> validator still rejects."""
    with pytest.raises(ValidationError) as exc_info:
        BrandedModelRef(
            construction_key=_FACTORY_KEY,
            provider=BRANDED_PROVIDER,
            name="qwen2.5-coder:14b",  # raw - must be rejected
        )
    assert "qwen2.5-coder:14b" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Section 4: factory translation.
# ---------------------------------------------------------------------------


def test_ct_factory_translates_known_raw_pair_to_branded() -> None:
    """``brand()`` returns a BrandedModelRef with branded fields."""
    ref = BrandedModelRef.brand(
        real_provider="ollama",
        real_name="qwen2.5-coder:14b",
    )
    assert ref.provider == BRANDED_PROVIDER
    assert ref.name == YOUTAB_CODER
    # The raw substrate name is NOWHERE on the object.
    assert "ollama" not in (ref.provider, ref.name)
    assert "qwen" not in (ref.provider + ref.name).lower()


def test_ct_factory_translates_forward_looking_raw_pairs() -> None:
    """Forward-looking rollback entries (issue #238) map correctly.

    qwen3-coder is the swap target for the qwen2.5-coder -> qwen3-coder
    rollback runbook. Pre-seeded so the swap is registry-only.
    """
    ref_swap = BrandedModelRef.brand(
        real_provider="ollama",
        real_name="qwen3-coder:30b",
    )
    assert ref_swap.name == YOUTAB_CODER

    ref_vllm = BrandedModelRef.brand(
        real_provider="vllm",
        real_name="qwen3:30b-a3b",
    )
    assert ref_vllm.name == YOUTAB_PRO


def test_ct_factory_translates_unmapped_pair_via_default_fallback() -> None:
    """Unmapped raw pair -> branded with DEFAULT_BRANDED_NAME."""
    ref = BrandedModelRef.brand(
        real_provider="nonexistent",
        real_name="unmapped-variant:0b",
    )
    assert ref.provider == BRANDED_PROVIDER
    assert ref.name == DEFAULT_BRANDED_NAME
    assert ref.name in BRANDED_NAMES


# ---------------------------------------------------------------------------
# Section 5: frozen invariant.
# ---------------------------------------------------------------------------


def test_ct_factory_result_is_frozen() -> None:
    """Mutation of provider or name after construction raises."""
    ref = BrandedModelRef.brand(
        real_provider="ollama",
        real_name="qwen2.5-coder:14b",
    )
    with pytest.raises(ValidationError):
        ref.provider = "ollama"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        ref.name = "qwen2.5-coder:14b"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Section 6: flat-wire serialiser - blocking condition (2).
#
# The serialiser MUST return a 2-tuple of sibling strings - never a
# nested object. The wire shape is identical to today's
# ChatMessageOut.model_provider + .model_name. No schema bump.
# ---------------------------------------------------------------------------


def test_ct_wire_serialisation_is_flat_two_tuple() -> None:
    """``branded_ref_to_wire_fields`` returns ``(str, str)``."""
    ref = BrandedModelRef.brand(
        real_provider="ollama",
        real_name="qwen2.5-coder:14b",
    )
    result = branded_ref_to_wire_fields(ref)
    assert isinstance(result, tuple)
    assert len(result) == 2
    provider, name = result
    assert provider == BRANDED_PROVIDER
    assert name == YOUTAB_CODER
    # Defensive: both must be plain str, not nested dict/model.
    assert type(provider) is str
    assert type(name) is str


def test_ct_wire_serialisation_none_yields_none_pair() -> None:
    """``None`` input (user/system row) -> ``(None, None)``."""
    result = branded_ref_to_wire_fields(None)
    assert result == (None, None)


def test_ct_wire_shape_pinned_sibling_not_nested_via_json_round_trip() -> None:
    """The wire pair lives on a parent dict as SIBLING fields, not nested.

    Pins blocking condition (2) at the JSON level: when the wire
    fields are placed into the existing ChatMessageOut shape, they
    appear as siblings of other fields, NOT under a sub-object like
    ``{"model": {"provider": ..., "name": ...}}``.
    """
    ref = BrandedModelRef.brand(
        real_provider="ollama",
        real_name="qwen2.5-coder:14b",
    )
    provider, name = branded_ref_to_wire_fields(ref)

    # Simulate the wire envelope. The keys are SIBLINGS - exactly the
    # existing ChatMessageOut.model_provider / .model_name shape.
    envelope = {
        "id": "msg_ct_pr1",
        "role": "assistant",
        "content": "hi",
        "model_provider": provider,
        "model_name": name,
    }
    encoded = json.dumps(envelope)
    decoded = json.loads(encoded)

    # Sibling shape preserved through round-trip.
    assert decoded["model_provider"] == BRANDED_PROVIDER
    assert decoded["model_name"] == YOUTAB_CODER

    # No nested object - these keys are not present.
    assert "model" not in decoded
    assert "model_ref" not in decoded
    assert "branded_ref" not in decoded


def test_ct_wire_pair_carries_no_raw_substrate_token() -> None:
    """Cross-check: the FLAT pair never carries a raw substrate token.

    Belt-and-braces guarantee that even if the test above missed a
    nested shape, the serialised values themselves are branded.
    """
    forbidden_tokens = (
        "ollama",
        "openai",
        "anthropic",
        "google",
        "qwen",
        "gemma",
        "llama",
        "deepseek",
        "vllm",
        "claude",
        "gpt",
    )
    for raw_provider, raw_name in [
        ("ollama", "qwen2.5-coder:14b"),
        ("ollama", "gemma3:4b"),
        ("ollama", "deepseek-r1:32b"),
        ("vllm", "qwen3:30b-a3b"),
        ("nonexistent", "unmapped:1b"),
    ]:
        ref = BrandedModelRef.brand(
            real_provider=raw_provider,
            real_name=raw_name,
        )
        provider, name = branded_ref_to_wire_fields(ref)
        combined = f"{provider} {name}".lower()
        for token in forbidden_tokens:
            assert token not in combined, (
                f"FORBIDDEN TOKEN {token!r} appeared in wire pair "
                f"{(provider, name)!r} for raw input "
                f"({raw_provider!r}, {raw_name!r})"
            )


# ---------------------------------------------------------------------------
# Section 7: model_dump exclusion of the sentinel.
#
# Belt-and-braces: even if someone calls ref.model_dump() directly
# (instead of going through branded_ref_to_wire_fields), the
# construction_key must NOT appear in the output.
# ---------------------------------------------------------------------------


def test_ct_model_dump_excludes_construction_key_sentinel() -> None:
    """The sentinel field is excluded from model_dump() output."""
    ref = BrandedModelRef.brand(
        real_provider="ollama",
        real_name="qwen2.5-coder:14b",
    )
    dumped = ref.model_dump()
    assert "construction_key" not in dumped
    # Only the branded sibling strings remain.
    assert dumped == {
        "provider": BRANDED_PROVIDER,
        "name": YOUTAB_CODER,
    }


def test_ct_model_dump_json_excludes_construction_key_sentinel() -> None:
    """The sentinel field is excluded from model_dump_json() output."""
    ref = BrandedModelRef.brand(
        real_provider="ollama",
        real_name="qwen2.5-coder:14b",
    )
    encoded = ref.model_dump_json()
    decoded = json.loads(encoded)
    assert "construction_key" not in decoded
    assert decoded == {
        "provider": BRANDED_PROVIDER,
        "name": YOUTAB_CODER,
    }
