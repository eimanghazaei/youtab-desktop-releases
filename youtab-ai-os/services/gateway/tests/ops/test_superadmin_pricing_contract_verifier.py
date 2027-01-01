from __future__ import annotations

from copy import deepcopy

from app.main import app
from app.superadmin.pricing_contract import (
    AGENT_CALL_FIELDS,
    contract_violations,
)


def test_current_application_exposes_complete_owner_pricing_contract() -> None:
    assert contract_violations(app.openapi()) == []


def test_old_production_shape_is_refused_field_by_field() -> None:
    spec = deepcopy(app.openapi())
    tariff = spec["components"]["schemas"]["TariffRequest"]
    tariff["required"] = ["price_cents_per_minute"]
    for field in AGENT_CALL_FIELDS - {"price_cents_per_minute"}:
        tariff["properties"][field]["default"] = 21

    failures = contract_violations(spec)
    for field in AGENT_CALL_FIELDS - {"price_cents_per_minute"}:
        assert any(field in failure and "optional" in failure for failure in failures)
        assert any(field in failure and "default" in failure for failure in failures)


def test_missing_owner_pricing_route_is_refused() -> None:
    spec = deepcopy(app.openapi())
    del spec["paths"]["/v1/superadmin/usage-pricing/publish"]
    assert contract_violations(spec) == [
        "missing Owner pricing path: /v1/superadmin/usage-pricing/publish"
    ]
