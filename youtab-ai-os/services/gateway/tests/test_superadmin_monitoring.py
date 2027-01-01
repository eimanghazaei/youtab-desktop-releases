from __future__ import annotations

import pytest
from app.monitoring.metrics import REQUEST_COUNT, REQUEST_LATENCY
from app.superadmin.monitoring_routes import http_monitoring


@pytest.mark.asyncio
async def test_http_monitoring_returns_real_counter_and_latency_snapshot():
    endpoint = "/test/owner-monitoring-evidence"
    REQUEST_COUNT.labels(method="GET", route_template=endpoint, status_class="2xx").inc(2)
    REQUEST_LATENCY.labels(method="GET", route_template=endpoint).observe(0.125)

    result = await http_monitoring(_actor={"user_id": "owner"})
    row = next(item for item in result["endpoints"] if item["endpoint"] == endpoint)
    assert row["requests"] >= 2
    assert row["methods"]["GET"] >= 2
    assert row["average_latency_ms"] == 125.0
    assert result["prometheus_connected"] is True
    assert result["time_series_available"] is False


@pytest.mark.asyncio
async def test_http_monitoring_accumulates_across_status_classes_and_methods():
    # Regression (Greptile P1): with the SCALE-01 label set there are multiple
    # counter series per route+method (one per status_class) and multiple latency
    # series per route (one per method). The snapshot must ACCUMULATE, not
    # overwrite, or it understates counts and reports one method's latency only.
    ep = "/test/owner-monitoring-accumulate"
    REQUEST_COUNT.labels(method="GET", route_template=ep, status_class="2xx").inc(3)
    REQUEST_COUNT.labels(method="GET", route_template=ep, status_class="5xx").inc(1)
    REQUEST_LATENCY.labels(method="GET", route_template=ep).observe(0.100)
    REQUEST_LATENCY.labels(method="POST", route_template=ep).observe(0.300)

    result = await http_monitoring(_actor={"user_id": "owner"})
    row = next(item for item in result["endpoints"] if item["endpoint"] == ep)
    assert row["methods"]["GET"] == 4  # 3 + 1 across status classes, not overwritten to 1
    assert row["requests"] == 4
    # Latency averaged across both method series: (0.100 + 0.300) / 2 = 200 ms.
    assert row["average_latency_ms"] == 200.0
