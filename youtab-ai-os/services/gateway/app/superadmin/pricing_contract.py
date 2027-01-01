"""Deployment contract for the complete Owner-controlled pricing surface."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

AGENT_CALL_FIELDS = frozenset(
    {
        "price_cents_per_minute",
        "commission_percent",
        "min_topup_cents",
        "max_topup_cents",
        "min_call_balance_cents",
        "vat_percent",
    }
)

REQUIRED_OPERATIONS = {
    "/v1/superadmin/agent-call/pricing": frozenset({"get", "put"}),
    "/v1/superadmin/commerce/inventory": frozenset({"get"}),
    "/v1/superadmin/commerce/publish": frozenset({"post"}),
    "/v1/superadmin/commerce/tax-policy": frozenset({"get"}),
    "/v1/superadmin/commerce/tax-policy/publish": frozenset({"post"}),
    "/v1/superadmin/pricing/": frozenset({"get"}),
    "/v1/superadmin/pricing/{plan_id}": frozenset({"patch"}),
    "/v1/superadmin/usage-pricing": frozenset({"get"}),
    "/v1/superadmin/usage-pricing/publish": frozenset({"post"}),
}


def contract_violations(spec: Mapping[str, Any]) -> list[str]:
    """Return stable, actionable reasons a release must not be accepted."""
    failures: list[str] = []
    paths = spec.get("paths")
    if not isinstance(paths, Mapping):
        return ["OpenAPI has no paths object"]

    for path, expected in REQUIRED_OPERATIONS.items():
        operations = paths.get(path)
        if not isinstance(operations, Mapping):
            failures.append(f"missing Owner pricing path: {path}")
            continue
        missing = expected - frozenset(str(key).lower() for key in operations)
        if missing:
            failures.append(f"{path} is missing operations: {', '.join(sorted(missing))}")

    schemas = spec.get("components", {}).get("schemas", {})
    tariff = schemas.get("TariffRequest") if isinstance(schemas, Mapping) else None
    if not isinstance(tariff, Mapping):
        failures.append("OpenAPI has no TariffRequest schema")
        return failures

    required = frozenset(tariff.get("required") or ())
    missing_required = AGENT_CALL_FIELDS - required
    if missing_required:
        failures.append(
            "TariffRequest leaves Owner values optional: "
            + ", ".join(sorted(missing_required))
        )

    properties = tariff.get("properties")
    if not isinstance(properties, Mapping):
        failures.append("TariffRequest has no properties object")
        return failures
    for field in sorted(AGENT_CALL_FIELDS):
        value = properties.get(field)
        if not isinstance(value, Mapping):
            failures.append(f"TariffRequest is missing field: {field}")
        elif "default" in value:
            failures.append(f"TariffRequest supplies a source-owned default for {field}")

    package = schemas.get("PackagePublishRequest")
    if not isinstance(package, Mapping):
        failures.append("OpenAPI has no PackagePublishRequest schema")
    else:
        package_required = frozenset(package.get("required") or ())
        for field in ("base_price_eur_cents", "price_per_1m_tokens_eur_cents"):
            if field not in package_required:
                failures.append(f"PackagePublishRequest leaves {field} optional")

    tax = schemas.get("TaxPolicyPublishRequest")
    if not isinstance(tax, Mapping) or "vat_basis_points" not in frozenset(
        tax.get("required") or ()
    ):
        failures.append("TaxPolicyPublishRequest leaves vat_basis_points optional")

    return failures


__all__ = ["AGENT_CALL_FIELDS", "REQUIRED_OPERATIONS", "contract_violations"]
