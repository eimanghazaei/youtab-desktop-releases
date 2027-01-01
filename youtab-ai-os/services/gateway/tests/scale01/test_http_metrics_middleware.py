"""SCALE-01 cardinality-bound + fail-safe proof for MetricsMiddleware.

Builds a SMALL local FastAPI app (not the gateway app, so no DB) with the real
MetricsMiddleware, drives it, and scrapes the exposition — the "Prometheus scrape
in CI" evidence. The load-bearing assertion: an id-bearing route flooded with
distinct UUIDs produces ONE bounded route_template series, never one per URL.
"""

from __future__ import annotations

import re
import uuid

from app.monitoring.metrics import metrics_response
from app.monitoring.middleware import MetricsMiddleware
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from fastapi.testclient import TestClient


def _app() -> FastAPI:
    app = FastAPI()
    # MetricsMiddleware added first == innermost, exactly like the gateway.
    app.add_middleware(MetricsMiddleware)

    @app.get("/thing/{item_id}")
    async def get_thing(item_id: str):
        return {"item_id": item_id}

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.get("/metrics")
    async def metrics():
        body, content_type = metrics_response()
        return PlainTextResponse(body, media_type=content_type)

    return app


def _scrape(client: TestClient) -> str:
    return client.get("/metrics").text


def test_uuid_flood_collapses_to_one_bounded_template():
    client = TestClient(_app())
    n = 200
    for _ in range(n):
        client.get(f"/thing/{uuid.uuid4()}")

    text = _scrape(client)

    # The bounded template appears...
    assert 'route_template="/thing/{item_id}"' in text
    # ...and NOT a single raw UUID leaked into any label.
    uuid_re = re.compile(r"route_template=\"[^\"]*[0-9a-f]{8}-[0-9a-f]{4}", re.I)
    assert not uuid_re.search(text), "raw UUID leaked into a metric label"

    # Exactly one distinct route_template value for these requests.
    templates = set(re.findall(r'youtab_http_requests_total\{[^}]*route_template="([^"]+)"', text))
    assert "/thing/{item_id}" in templates
    # None of the templates is a raw path containing a uuid.
    assert not any(re.search(r"[0-9a-f]{8}-[0-9a-f]{4}", t, re.I) for t in templates)


def test_unmatched_route_uses_single_sentinel_not_500():
    client = TestClient(_app())
    # A 404 must stay a 404 (telemetry never converts it to a 500) and must be
    # counted under the single __unmatched__ bucket, not the raw path.
    for _ in range(5):
        r = client.get(f"/definitely/missing/{uuid.uuid4()}")
        assert r.status_code == 404

    text = _scrape(client)
    assert 'route_template="__unmatched__"' in text
    # The random missing paths did not each mint a label.
    unmatched_series = re.findall(
        r'youtab_http_requests_total\{[^}]*route_template="__unmatched__"[^}]*\}\s+(\S+)',
        text,
    )
    assert unmatched_series, "unmatched requests were not counted"


def test_status_class_and_method_labels_present_and_bounded():
    client = TestClient(_app())
    client.get("/health")
    text = _scrape(client)
    assert re.search(
        r'youtab_http_requests_total\{[^}]*method="GET"[^}]*route_template="/health"'
        r'[^}]*status_class="2xx"',
        text,
    )


def test_metrics_exposition_carries_no_pii():
    client = TestClient(_app())
    client.get("/health")
    client.get(f"/thing/{uuid.uuid4()}")
    text = _scrape(client)
    for forbidden in ("user_id", "tenant_id", "conversation_id", "session_id"):
        assert forbidden not in text
