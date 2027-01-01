"""Sanitized in-process Prometheus snapshot for the Owner panel."""

from __future__ import annotations

from typing import Any

from app.auth.dependencies import require_super_admin
from app.monitoring.metrics import REQUEST_COUNT, REQUEST_LATENCY
from fastapi import APIRouter, Depends

router = APIRouter(prefix="/v1/superadmin/monitoring", tags=["superadmin"])


def _samples(metric, suffix: str) -> dict[tuple[tuple[str, str], ...], float]:
    values: dict[tuple[tuple[str, str], ...], float] = {}
    for family in metric.collect():
        for sample in family.samples:
            if sample.name.endswith(suffix):
                key = tuple(sorted((str(k), str(v)) for k, v in sample.labels.items()))
                values[key] = float(sample.value)
    return values


@router.get("/http")
async def http_monitoring(_actor=Depends(require_super_admin())) -> dict[str, Any]:
    counts = _samples(REQUEST_COUNT, "_total")
    latency_count = _samples(REQUEST_LATENCY, "_count")
    latency_sum = _samples(REQUEST_LATENCY, "_sum")
    endpoints: dict[str, dict[str, Any]] = {}
    # SCALE-01: each route now has several counter series (one per status_class)
    # and several latency series (one per method), so both loops must ACCUMULATE
    # across those dimensions rather than overwrite, or the snapshot understates
    # requests and reports only one method's latency per route.
    latency_totals: dict[str, list[float]] = {}  # endpoint -> [sum_seconds, count]
    for labels, value in counts.items():
        label_map = dict(labels)
        # The metric is keyed by the bounded route_template (raw-path "endpoint"
        # was the BN-08 cardinality defect). Fall back to the old label name so a
        # mixed scrape during rollout still renders.
        endpoint = label_map.get("route_template", label_map.get("endpoint", "unknown"))
        row = endpoints.setdefault(endpoint, {"endpoint": endpoint, "requests": 0, "methods": {}})
        row["requests"] += int(value)
        method = label_map.get("method", "OTHER")
        row["methods"][method] = row["methods"].get(method, 0) + int(value)
    for labels, count in latency_count.items():
        label_map = dict(labels)
        endpoint = label_map.get("route_template", label_map.get("endpoint", "unknown"))
        endpoints.setdefault(endpoint, {"endpoint": endpoint, "requests": 0, "methods": {}})
        agg = latency_totals.setdefault(endpoint, [0.0, 0.0])
        agg[0] += latency_sum.get(labels, 0.0)
        agg[1] += count
    for endpoint, (total_seconds, total_count) in latency_totals.items():
        endpoints[endpoint]["average_latency_ms"] = (
            round(total_seconds * 1000 / total_count, 2) if total_count else None
        )
    rows = sorted(endpoints.values(), key=lambda row: row["requests"], reverse=True)
    return {
        "scope": "current_gateway_process_since_start",
        "total_requests": sum(row["requests"] for row in rows),
        # Keep the response bounded, but do not silently hide ordinary routes
        # in a gateway with more than one hundred distinct route labels.
        "endpoints": rows[:1000],
        "time_series_available": False,
        "prometheus_connected": True,
    }


__all__ = ["router"]
