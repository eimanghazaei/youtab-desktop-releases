"""Tests for the production consent policy resolver (Phase 4.7).

Covers:
  * Jurisdiction lookup correctness for the countries we explicitly
    list, and the safe-default behaviour for unknown ones.
  * E.164 prefix parsing — the longest-prefix-first ordering matters
    (Caribbean NANP must not collide with +1).
  * The three resolver tiers in isolation and in combination.
"""

from __future__ import annotations

import pytest

from app.voice.jurisdictions import (
    country_from_e164,
    regime_for_country,
    requires_two_party_consent,
)
from app.voice.policy_resolver import EffectivePolicy, resolve_effective_policy


# ---- jurisdiction lookup ------------------------------------------------


@pytest.mark.parametrize(
    "country,expected",
    [
        ("NL", "two_party"),  # GDPR
        ("DE", "two_party"),
        ("FR", "two_party"),
        ("IT", "two_party"),
        ("ES", "two_party"),
        ("GB", "one_party"),  # UK
        ("IE", "one_party"),
        ("US", "two_party"),  # safe default until Phase 4.7.1 NPA lookup
        ("CA", "one_party"),  # Canada federal
        ("AU", "one_party"),
        ("IR", "two_party"),  # Iran wiretap law
        ("ZZ", "unknown"),  # not on the list
        ("", "unknown"),
        (None, "unknown"),  # type: ignore[arg-type]
    ],
)
def test_regime_lookup_matches_curated_table(country, expected):
    assert regime_for_country(country) == expected


def test_requires_two_party_treats_unknown_as_two_party():
    """Conservative default: anything not confirmed one-party prompts."""
    assert requires_two_party_consent("ZZ") is True
    assert requires_two_party_consent(None) is True
    assert requires_two_party_consent("GB") is False
    assert requires_two_party_consent("NL") is True


# ---- E.164 prefix parsing -----------------------------------------------


@pytest.mark.parametrize(
    "number,country",
    [
        ("+31617436969", "NL"),  # Dutch mobile — Eiman's test target
        ("+12025551234", "US"),  # US DC area code
        ("+447700900000", "GB"),
        ("+819012345678", "JP"),
        ("+989121234567", "IR"),
        ("+12421234567", "BS"),  # Bahamas — must NOT match +1 first
        ("+19395551234", "PR"),  # Puerto Rico — also NOT plain +1
        ("+5511987654321", "BR"),
        ("invalid", None),  # no leading +
        ("", None),
        (None, None),  # type: ignore[arg-type]
    ],
)
def test_e164_country_parsing(number, country):
    assert country_from_e164(number) == country


# ---- dev path: production_safety_strict=false --------------------------
# When the prod-safety lock is OFF, tenant preference passes through
# untouched. The jurisdiction is still resolved and recorded for audit
# but is not enforced. This is the developer-friendly default.


def test_bypass_to_two_party_jurisdiction_dev_path_passes_through():
    """Dev tenant on bypass calling NL: not coerced. Audit fields still set."""
    pol = resolve_effective_policy(
        tenant_consent_mode="bypass",
        production_safety_strict=False,
        to_number="+31617436969",
    )
    assert pol.effective_consent_mode == "bypass"
    assert pol.override_reason is None
    # Audit fields populated even on pass-through:
    assert pol.destination_country == "NL"
    assert pol.jurisdiction_regime == "two_party"


def test_bypass_to_one_party_jurisdiction_dev_passes_through():
    pol = resolve_effective_policy(
        tenant_consent_mode="bypass",
        production_safety_strict=False,
        to_number="+447700900000",
    )
    assert pol.effective_consent_mode == "bypass"
    assert pol.override_reason is None
    assert pol.destination_country == "GB"


def test_disabled_dev_passes_through():
    pol = resolve_effective_policy(
        tenant_consent_mode="disabled",
        production_safety_strict=False,
        to_number="+31617436969",
    )
    assert pol.effective_consent_mode == "disabled"
    assert pol.override_reason is None


def test_prompt_dev_passes_through():
    pol = resolve_effective_policy(
        tenant_consent_mode="prompt",
        production_safety_strict=False,
        to_number="+447700900000",
    )
    assert pol.effective_consent_mode == "prompt"
    assert pol.override_reason is None


# ---- production path: production_safety_strict=true ---------------------
# When the lock is on, ``bypass`` always becomes ``prompt``. The
# override_reason field captures whether the coercion was legally
# necessary (two_party_jurisdiction) or purely policy-driven
# (production_safety_strict in a one-party country).


def test_prod_lock_with_bypass_to_two_party_records_legal_reason():
    """NL is a two-party jurisdiction; the more specific reason is reported."""
    pol = resolve_effective_policy(
        tenant_consent_mode="bypass",
        production_safety_strict=True,
        to_number="+31617436969",
    )
    assert pol.effective_consent_mode == "prompt"
    assert pol.override_reason == "two_party_jurisdiction"
    assert pol.destination_country == "NL"


def test_prod_lock_with_bypass_to_one_party_records_policy_reason():
    """UK is legally one-party; coercion is policy, not law."""
    pol = resolve_effective_policy(
        tenant_consent_mode="bypass",
        production_safety_strict=True,
        to_number="+447700900000",
    )
    assert pol.effective_consent_mode == "prompt"
    assert pol.override_reason == "production_safety_strict"
    assert pol.destination_country == "GB"


def test_prod_lock_with_bypass_to_unknown_treated_as_two_party():
    pol = resolve_effective_policy(
        tenant_consent_mode="bypass",
        production_safety_strict=True,
        to_number="+999000000000",
    )
    assert pol.effective_consent_mode == "prompt"
    assert pol.override_reason == "two_party_jurisdiction"
    assert pol.destination_country is None


def test_prod_lock_with_prompt_is_a_no_op():
    pol = resolve_effective_policy(
        tenant_consent_mode="prompt",
        production_safety_strict=True,
        to_number="+447700900000",
    )
    assert pol.effective_consent_mode == "prompt"
    assert pol.override_reason is None


def test_prod_lock_with_disabled_is_a_no_op():
    """Disabled explicitly blocks recording — no two-party-consent
    violation possible, so the lock leaves it alone."""
    pol = resolve_effective_policy(
        tenant_consent_mode="disabled",
        production_safety_strict=True,
        to_number="+31617436969",
    )
    assert pol.effective_consent_mode == "disabled"
    assert pol.override_reason is None


def test_jurisdiction_override_wins_over_e164_parsing():
    """A tenant routing through a US VoIP number to a Dutch callee can
    set jurisdiction_override='NL' to ensure the strict regime applies."""
    pol = resolve_effective_policy(
        tenant_consent_mode="bypass",
        production_safety_strict=False,
        to_number="+12025551234",  # parses as US
        jurisdiction_override="NL",
    )
    # Both US and NL would coerce (both two_party in our defaults), but
    # the country field must reflect the override, not the parse.
    assert pol.destination_country == "NL"
    assert pol.jurisdiction_regime == "two_party"
    assert pol.effective_consent_mode == "prompt"


def test_returns_immutable_frozen_dataclass():
    """The audit record must be safe to share between threads / log."""
    pol = resolve_effective_policy(
        tenant_consent_mode="prompt",
        production_safety_strict=False,
        to_number="+447700900000",
    )
    assert isinstance(pol, EffectivePolicy)
    with pytest.raises(Exception):
        pol.effective_consent_mode = "bypass"  # type: ignore[misc]
