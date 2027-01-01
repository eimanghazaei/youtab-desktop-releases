"""Tests for the read-side usage aggregation (app/usage/read.py).

Pins the two behaviours that matter for the user-facing endpoint: the summary
FAILS OPEN when governance is unavailable (token totals still come back), and
the monthly % + per-model daily limits are computed from the published
entitlement.
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import patch

from app.entitlements.free_v3 import FREE_V3_DOCUMENT
from app.entitlements.resolver import UsageGovernanceUnavailable
from app.usage import read

_TOKENS = {
    "input_tokens": 100,
    "output_tokens": 40,
    "reasoning_tokens": 5,
    "cached_input_tokens": 30,
    "total_tokens": 145,
    "request_count": 3,
}


def test_account_usage_summary_fails_open_on_governance_unavailable():
    # A missing/corrupt entitlement must never blank the usage page: tokens
    # still come back, governed figures read zero.
    with (
        patch.object(read, "_token_totals", return_value=_TOKENS),
        patch.object(
            read,
            "resolve_effective_package",
            side_effect=UsageGovernanceUnavailable("missing", operational_code="x"),
        ),
    ):
        summary = read.account_usage_summary(None, tenant_id="org_x", now=datetime.now(UTC))

    assert summary["tokens"]["total_tokens"] == 145
    assert summary["monthly"]["usage_percent"] == 0
    assert summary["plan"] == "Free"
    assert summary["daily_limits"] == []


def test_account_usage_summary_computes_percent_and_daily_limits():
    package = SimpleNamespace(entitlements=FREE_V3_DOCUMENT)
    with (
        patch.object(read, "_token_totals", return_value=_TOKENS),
        patch.object(read, "resolve_effective_package", return_value=package),
        patch.object(read, "provider_cost_used", return_value=250_000),
        patch.object(read, "profile_requests_used", return_value=5),
        patch.object(read, "window_reset_at", return_value=None),
    ):
        summary = read.account_usage_summary(None, tenant_id="org_x", now=datetime.now(UTC))

    monthly = summary["monthly"]
    assert monthly["cost_used_micro_usd"] == 250_000
    assert monthly["cost_ceiling_micro_usd"] == 1_000_000  # Free v3: EUR 1.00
    assert monthly["usage_percent"] == 25
    assert summary["plan"] == "Free"
    assert summary["upgrade_available"] is True

    # Amour 12/6h, Alpha 3/6h+12/24h, Pirouz + Homa vision 1/12h+2/24h each.
    # Eco carries no per-tier limit and is deliberately absent.
    ids = [row["profile_id"] for row in summary["daily_limits"]]
    assert "eco.v01" not in ids
    assert ids.count("amour.v03") == 1
    assert ids.count("alpha.v06") == 2
    assert ids.count("homa") == 2
    assert ids.count("pirouz.v20") == 2
    assert all(row["used"] == 5 for row in summary["daily_limits"])
    assert all(row["limit"] > 0 for row in summary["daily_limits"])


def test_account_usage_summary_clamps_percent_at_100():
    package = SimpleNamespace(entitlements=FREE_V3_DOCUMENT)
    with (
        patch.object(read, "_token_totals", return_value=_TOKENS),
        patch.object(read, "resolve_effective_package", return_value=package),
        patch.object(read, "provider_cost_used", return_value=2_000_000),
        patch.object(read, "profile_requests_used", return_value=0),
        patch.object(read, "window_reset_at", return_value=None),
    ):
        summary = read.account_usage_summary(None, tenant_id="org_x", now=datetime.now(UTC))

    assert summary["monthly"]["usage_percent"] == 100  # clamped, not 200
