from decimal import Decimal

import pytest
from app.superadmin.pricing_schemas import PatchPricingRequest
from pydantic import ValidationError


def test_plan_prices_preserve_exact_euro_cents() -> None:
    request = PatchPricingRequest(price_monthly="29.99", price_annual="299.95")

    assert request.price_monthly == Decimal("29.99")
    assert request.price_annual == Decimal("299.95")


def test_plan_prices_reject_sub_cent_precision_instead_of_silently_rounding() -> None:
    with pytest.raises(ValidationError):
        PatchPricingRequest(price_monthly="29.999")
