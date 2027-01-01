"""Unit tests for the Superadmin "add package" builder + 75% derivation."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from app.commerce.builder import (
    PackageConfig,
    build_commercial_offering,
    build_entitlement_document,
    derive_usage,
)
from app.commerce.contracts import BillingInterval, Channel, SimorghUsageTariff, quote_offer
from app.usage.contracts import CODE_FIRST_ROUTE_ID, Workload


def _pro_config(**overrides) -> PackageConfig:
    defaults = {
        "package_key": "pro",
        "public_name": "Pro",
        "display_name": "Pro",
        "description": "Unlimited-ish chat and agent.",
        "base_price_eur_cents": 2000,  # €20 (current payable)
        "original_price_eur_cents": 2500,  # €25 "was"
        "usage_ceiling_bps": 7500,  # 75%
        "price_per_1m_tokens_eur_cents": 200,  # €2 per 1M
    }
    defaults.update(overrides)
    return PackageConfig(**defaults)


# --- derive_usage (the hidden 75% ceiling) ----------------------------------


def test_derive_usage_ceiling_and_allowance():
    usage = derive_usage(
        base_price_eur_cents=2000,
        usage_ceiling_bps=7500,
        price_per_1m_tokens_eur_cents=200,
    )
    # €20 x 75% = €15 -> 15_000_000 micro-EUR.
    assert usage.cost_ceiling_micro_eur == 15_000_000
    # €15 / €2 per 1M = 7.5M tokens.
    assert usage.token_allowance == 7_500_000


def test_derive_usage_preserves_fractional_cent():
    # 1999 cents x 75% = 14,992,500 micro-units (exact, never truncated to a
    # whole cent first).
    usage = derive_usage(
        base_price_eur_cents=1999,
        usage_ceiling_bps=7500,
        price_per_1m_tokens_eur_cents=200,
    )
    assert usage.cost_ceiling_micro_eur == 14_992_500


def test_derive_usage_rejects_bad_ceiling_ratio():
    with pytest.raises(ValueError):
        derive_usage(
            base_price_eur_cents=2000,
            usage_ceiling_bps=0,  # 0% is not a ceiling
            price_per_1m_tokens_eur_cents=200,
        )
    with pytest.raises(ValueError):
        derive_usage(
            base_price_eur_cents=2000,
            usage_ceiling_bps=10001,  # >100%
            price_per_1m_tokens_eur_cents=200,
        )


def test_derive_usage_rejects_non_positive_per_token():
    with pytest.raises(ValueError):
        derive_usage(
            base_price_eur_cents=2000,
            usage_ceiling_bps=7500,
            price_per_1m_tokens_eur_cents=0,
        )


# --- build_entitlement_document ---------------------------------------------


def test_pro_entitlement_grants_chat_and_agent():
    doc = build_entitlement_document(
        _pro_config(), pricing_policy_version="test.v1", compute_unit_micro_eur=500
    )
    assert doc.schema_version == "1.2"
    assert doc.granted_workloads() == ("agent", "chat")
    assert doc.allows_workload(Workload.CHAT) is True
    assert doc.allows_workload(Workload.AGENT) is True


def test_owner_published_code_first_is_chat_only_and_historical_default_is_unchanged():
    tariff = SimorghUsageTariff(
        currency="EUR", units_per_major=1_000_000,
        verified_code_task_units=60_000, input_per_million_units=3_000_000,
        output_per_million_units=9_000_000,
    )
    default = build_entitlement_document(
        _pro_config(), pricing_policy_version="test.v1", compute_unit_micro_eur=500
    )
    enabled = build_entitlement_document(
        _pro_config(simorgh_usage_tariff=tariff, simorgh_code_first_enabled=True),
        pricing_policy_version="test.v1", compute_unit_micro_eur=500,
    )
    assert not default.allows_profile(CODE_FIRST_ROUTE_ID, Workload.CHAT)
    assert enabled.allows_profile(CODE_FIRST_ROUTE_ID, Workload.CHAT)
    assert not enabled.allows_profile(CODE_FIRST_ROUTE_ID, Workload.AGENT)
    assert enabled.allowed_profile_ids == (*default.allowed_profile_ids, CODE_FIRST_ROUTE_ID)
    with pytest.raises(ValueError, match="requires a published API tariff"):
        build_entitlement_document(
            _pro_config(simorgh_code_first_enabled=True),
            pricing_policy_version="test.v1", compute_unit_micro_eur=500,
        )


def test_pro_entitlement_splits_ceiling_across_workloads():
    # The 75% ceiling is split across chat+agent so the SUM stays at €15, not
    # doubled (deferred combined ceiling: see builder module docstring).
    doc = build_entitlement_document(
        _pro_config(), pricing_policy_version="test.v1", compute_unit_micro_eur=500
    )
    chat = doc.provider_cost_for(Workload.CHAT)
    agent = doc.provider_cost_for(Workload.AGENT)
    assert chat.hard_ceiling_micro_usd == 7_500_000
    assert agent.hard_ceiling_micro_usd == 7_500_000
    assert chat.hard_ceiling_micro_usd + agent.hard_ceiling_micro_usd == 15_000_000


def test_pro_entitlement_without_agent_grants_full_ceiling_to_chat():
    doc = build_entitlement_document(
        _pro_config(grant_agent=False), pricing_policy_version="test.v1", compute_unit_micro_eur=500
    )
    assert doc.granted_workloads() == ("chat",)
    assert doc.allows_workload(Workload.AGENT) is False
    # A single workload gets the whole ceiling.
    assert doc.provider_cost_for(Workload.CHAT).hard_ceiling_micro_usd == 15_000_000


def test_entitlement_serializes_and_digests_round_trip():
    from app.entitlements.contracts import canonical_document_bytes, document_digest

    doc = build_entitlement_document(
        _pro_config(), pricing_policy_version="test.v1", compute_unit_micro_eur=500
    )
    digest = document_digest(doc)
    assert document_digest(doc) == digest
    assert canonical_document_bytes(doc)  # serializes without error


# --- build_commercial_offering ----------------------------------------------


def test_commercial_offering_prices_and_discount():
    offering = build_commercial_offering(
        _pro_config(), entitlement_version_id="pev_x", price_version="pro-2026-08.v1"
    )
    offer = offering.offer_for(billing_interval=BillingInterval.MONTHLY, currency="EUR")
    assert offer is not None
    # base_price_minor is the "was" price; the discount brings it to the
    # current payable price.
    assert offer.base_price_minor == 2500
    quote = quote_offer(offer, package_key="pro", at=datetime.now(UTC), channel=Channel.WEB)
    assert quote.original_price_minor == 2500  # struck-through "was"
    assert quote.final_price_minor == 2000  # current payable
    assert quote.discount_active is True


def test_commercial_offering_no_discount_when_no_original():
    cfg = _pro_config(original_price_eur_cents=None)
    offering = build_commercial_offering(cfg, entitlement_version_id="pev_x", price_version="v1")
    offer = offering.offer_for(billing_interval=BillingInterval.MONTHLY, currency="EUR")
    quote = quote_offer(offer, package_key="pro", at=datetime.now(UTC))
    assert quote.final_price_minor == 2000
    assert quote.discount_active is False


def test_commercial_offering_rejects_was_price_not_above_current():
    # A "was" price at or below the current price is a config error, not a
    # silent no-discount.
    with pytest.raises(ValueError):
        build_commercial_offering(
            _pro_config(original_price_eur_cents=2000),
            entitlement_version_id="pev_x",
            price_version="v1",
        )


def test_commercial_offering_free_is_not_purchasable():
    cfg = _pro_config(package_key="free", base_price_eur_cents=0, original_price_eur_cents=None)
    offering = build_commercial_offering(cfg, entitlement_version_id="pev_x", price_version="v1")
    assert offering.purchasable is False
