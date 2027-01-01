"""Unit tests for the Superadmin package-publish request schema."""

from __future__ import annotations

import pytest
from app.commerce.builder import PackageConfig
from app.commerce.contracts import BillingInterval, Channel
from app.commerce.schemas import PackagePublishRequest
from pydantic import ValidationError


def _valid() -> dict:
    return {
        "package_key": "pro",
        "public_name": "Pro",
        "display_name": "Pro",
        "description": "Chat and agent.",
        "reason": "launch pro",
        "base_price_eur_cents": 2000,
        "original_price_eur_cents": 2500,
        "channels": ["web", "desktop"],
        "usage_ceiling_bps": 7500,
        "price_per_1m_tokens_eur_cents": 200,
    }


def _request(**overrides) -> PackagePublishRequest:
    data = _valid()
    data.update(overrides)
    return PackagePublishRequest(**data)


def test_request_maps_to_config():
    req = _request()
    cfg = req.to_config()
    assert isinstance(cfg, PackageConfig)
    assert cfg.package_key == "pro"
    assert cfg.base_price_eur_cents == 2000
    assert cfg.original_price_eur_cents == 2500
    assert cfg.billing_interval is BillingInterval.MONTHLY
    assert cfg.channels == (Channel.WEB, Channel.DESKTOP)
    assert cfg.usage_ceiling_bps == 7500
    assert cfg.grant_agent is True


def test_code_first_profile_requires_owner_published_retail_tariff():
    tariff = {
        "currency": "EUR", "units_per_major": 1_000_000,
        "verified_code_task_units": 60_000, "input_per_million_units": 3_000_000,
        "output_per_million_units": 9_000_000,
    }
    assert _request(simorgh_code_first_enabled=True, simorgh_usage_tariff=tariff).to_config().simorgh_code_first_enabled
    with pytest.raises(ValidationError):
        _request(simorgh_code_first_enabled=True)
    with pytest.raises(ValidationError):
        _request(simorgh_code_first_enabled="true", simorgh_usage_tariff=tariff)


def test_rejects_negative_base_price():
    with pytest.raises(ValidationError):
        _request(base_price_eur_cents=-1)


def test_rejects_zero_ceiling_ratio():
    with pytest.raises(ValidationError):
        _request(usage_ceiling_bps=0)


def test_rejects_ceiling_ratio_over_100_percent():
    with pytest.raises(ValidationError):
        _request(usage_ceiling_bps=10001)


def test_rejects_bad_package_key():
    with pytest.raises(ValidationError):
        _request(package_key="Pro-Uppercase!")


def test_rejects_unknown_channel():
    with pytest.raises(ValidationError):
        _request(channels=["website"])  # not a Channel value


def test_rejects_was_price_not_above_current():
    with pytest.raises(ValidationError):
        _request(original_price_eur_cents=2000)  # == base


def test_rejects_missing_reason():
    with pytest.raises(ValidationError):
        _request(reason="")
