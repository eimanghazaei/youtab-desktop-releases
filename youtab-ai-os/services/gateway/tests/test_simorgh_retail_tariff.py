"""Customer rates remain versioned commerce data, distinct from supplier cost."""

import hashlib
import json
from fractions import Fraction

import pytest
from app.commerce.admin_service import _price_signature
from app.commerce.builder import PackageConfig, build_commercial_offering
from app.commerce.contracts import (
    CommerceContractError,
    SimorghUsageTariff,
    offering_digest,
    parse_offering,
)
from app.commerce.schemas import PackagePublishRequest
from pydantic import ValidationError


def _rates(**changes):
    data = {
        "currency": "EUR",
        "units_per_major": 1_000_000,
        "verified_code_task_units": 60_000,
        "input_per_million_units": 3_000_000,
        "output_per_million_units": 9_000_000,
    }
    data.update(changes)
    return SimorghUsageTariff(**data)


def test_owner_rates_and_exact_fraction_oracle():
    rates = _rates()
    assert rates.charge_units(code_verified=True, input_tokens=0, output_tokens=0) == 60_000
    assert Fraction(60_000, rates.units_per_major) == Fraction(6, 100)
    for input_tokens, output_tokens in ((1, 1), (333_333, 7), (1_000_000, 1_000_000)):
        exact = (
            Fraction(input_tokens * 3, 1_000_000) + Fraction(output_tokens * 9, 1_000_000)
        ) * rates.units_per_major
        observed = rates.charge_units(
            code_verified=False, input_tokens=input_tokens, output_tokens=output_tokens
        )
        assert observed == -(-exact.numerator // exact.denominator)


@pytest.mark.parametrize(
    "usage",
    [
        {},
        {"input_tokens": 1},
        {"input_tokens": -1, "output_tokens": 0},
        {"input_tokens": True, "output_tokens": 0},
        {"input_tokens": 0, "output_tokens": 0},
    ],
)
def test_unknown_or_invalid_model_usage_refused(usage):
    with pytest.raises(CommerceContractError):
        _rates().charge_units(code_verified=False, **usage)


def test_unmeasured_code_task_and_bad_precision_refused():
    with pytest.raises(CommerceContractError):
        _rates().charge_units(code_verified=True)
    with pytest.raises(CommerceContractError):
        _rates().charge_units(code_verified=True, input_tokens=1, output_tokens=0)
    for changes in (
        {"currency": "XYZ"},
        {"units_per_major": 12345},
        {"verified_code_task_units": 0},
    ):
        with pytest.raises((CommerceContractError, ValidationError)):
            _rates(**changes)


def test_admin_input_builds_digest_bound_rates_without_touching_legacy_offers():
    data = {
        "package_key": "pro",
        "public_name": "Pro",
        "display_name": "Pro",
        "description": "Pro",
        "reason": "customer retail tariff",
        "base_price_eur_cents": 2000,
        "price_per_1m_tokens_eur_cents": 300,
        "simorgh_usage_tariff": _rates().model_dump(),
    }
    request = PackagePublishRequest.model_validate(data)
    offer = build_commercial_offering(
        request.to_config(), entitlement_version_id="ent-1", price_version="pro-v1"
    )
    restored = parse_offering(offer.model_dump(mode="json"))
    assert restored.simorgh_usage_tariff == _rates()
    assert offering_digest(offer) == offering_digest(restored)
    changed = offer.model_copy(
        update={"simorgh_usage_tariff": _rates(output_per_million_units=10_000_000)}
    )
    assert offering_digest(changed) != offering_digest(offer)
    assert _price_signature(changed) != _price_signature(offer)
    old = build_commercial_offering(
        PackageConfig(**{**request.to_config().__dict__, "simorgh_usage_tariff": None}),
        entitlement_version_id="ent-1",
        price_version="pro-v1",
    )
    historical_payload = old.model_dump(mode="json")
    del historical_payload["simorgh_usage_tariff"]
    historical_digest = hashlib.sha256(
        json.dumps(historical_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert offering_digest(old) == historical_digest
    assert offering_digest(parse_offering(historical_payload)) == historical_digest


def test_tariff_currency_must_match_commercial_offer():
    request = PackagePublishRequest.model_validate(
        {
            "package_key": "pro",
            "public_name": "Pro",
            "display_name": "Pro",
            "description": "Pro",
            "reason": "test",
            "base_price_eur_cents": 2000,
            "price_per_1m_tokens_eur_cents": 300,
            "simorgh_usage_tariff": _rates(currency="USD").model_dump(),
        }
    )
    with pytest.raises((CommerceContractError, ValidationError)):
        build_commercial_offering(
            request.to_config(), entitlement_version_id="ent-1", price_version="pro-v1"
        )
