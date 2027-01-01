"""Unit tests for the Brave web-search client.

Every request is served by an ``httpx.MockTransport`` so the client's parsing,
its defensive result filtering, its bounded query/count, and its fail-closed,
token-safe error handling are proven without a network or the paid service.
"""

from __future__ import annotations

import json

import httpx
import pytest
from app.websearch import brave_client as bc

_JSON = {
    "web": {
        "results": [
            {"title": "A", "url": "https://a.example/x", "description": "desc A"},
            {"title": "B", "url": "http://b.example/y", "description": "desc B"},
            {"title": "evil", "url": "ftp://evil/z", "description": "drop me"},
            {"title": "no url"},
        ]
    }
}


def _install(monkeypatch, *, json_body=None, status=200, capture=None):
    real = httpx.Client

    def factory(*args, **kwargs):
        assert kwargs["trust_env"] is False  # SSRF: no env proxies

        def serve(request):
            if capture is not None:
                capture["url"] = str(request.url)
                capture["token"] = request.headers.get("X-Subscription-Token")
                capture["params"] = dict(request.url.params)
            if status != 200:
                return httpx.Response(status, json={"error": "x"})
            # The client streams the body (bounded iter_raw); a Response built
            # with json= is pre-consumed, so hand back an explicit ByteStream so
            # iter_raw is exercised the same way a real network response is.
            payload = json.dumps(json_body if json_body is not None else _JSON).encode()
            return httpx.Response(200, stream=httpx.ByteStream(payload))

        kwargs["transport"] = httpx.MockTransport(serve)
        return real(*args, **kwargs)

    monkeypatch.setattr(bc.httpx, "Client", factory)


def test_parses_and_filters_results(monkeypatch):
    cap: dict = {}
    _install(monkeypatch, capture=cap)
    out = bc.brave_search(query="latest news", api_key="TOKEN", count=5, timeout_seconds=8)
    assert [r.url for r in out] == ["https://a.example/x", "http://b.example/y"]  # non-http dropped
    assert out[0].title == "A" and out[0].description == "desc A"


def test_target_is_the_fixed_brave_endpoint(monkeypatch):
    cap: dict = {}
    _install(monkeypatch, capture=cap)
    bc.brave_search(query="q", api_key="TOKEN", count=3, timeout_seconds=8)
    assert cap["url"].startswith("https://api.search.brave.com/res/v1/web/search")


def test_token_in_header_never_in_url(monkeypatch):
    cap: dict = {}
    _install(monkeypatch, capture=cap)
    bc.brave_search(query="q", api_key="SECRET-TOKEN", count=3, timeout_seconds=8)
    assert cap["token"] == "SECRET-TOKEN"
    assert "SECRET-TOKEN" not in cap["url"]


def test_safesearch_guardrail_is_applied(monkeypatch):
    cap: dict = {}
    _install(monkeypatch, capture=cap)
    bc.brave_search(query="q", api_key="t", count=3, timeout_seconds=8)
    assert cap["params"].get("safesearch") == "moderate"


def test_count_is_capped(monkeypatch):
    cap: dict = {}
    _install(monkeypatch, capture=cap)
    bc.brave_search(query="q", api_key="t", count=999, timeout_seconds=8)
    assert int(cap["params"]["count"]) <= bc._MAX_COUNT


def test_rate_limited_maps_to_stable_code(monkeypatch):
    _install(monkeypatch, status=429)
    with pytest.raises(bc.WebSearchError) as ei:
        bc.brave_search(query="q", api_key="t", count=3, timeout_seconds=8)
    assert ei.value.code == "web_search_rate_limited"


def test_empty_results_is_an_error(monkeypatch):
    _install(monkeypatch, json_body={"web": {"results": []}})
    with pytest.raises(bc.WebSearchError) as ei:
        bc.brave_search(query="q", api_key="t", count=3, timeout_seconds=8)
    assert ei.value.code == "web_search_no_results"


def test_unconfigured_key_refuses_before_network(monkeypatch):
    def _boom(*_a, **_k):
        raise AssertionError("no HTTP client should be built without a key")

    monkeypatch.setattr(bc.httpx, "Client", _boom)
    with pytest.raises(bc.WebSearchError) as ei:
        bc.brave_search(query="q", api_key="", count=3, timeout_seconds=8)
    assert ei.value.code == "web_search_unconfigured"


def test_empty_query_refuses(monkeypatch):
    with pytest.raises(bc.WebSearchError) as ei:
        bc.brave_search(query="   ", api_key="t", count=3, timeout_seconds=8)
    assert ei.value.code == "web_search_empty_query"


def test_http_error_does_not_leak_detail(monkeypatch, caplog):
    # Capture the genuine class BEFORE patching: taking it inside the factory
    # would grab the already-patched factory and recurse forever.
    real = httpx.Client

    def factory(*args, **kwargs):
        def serve(request):
            raise httpx.ConnectError("connect failed to https://api.search.brave.com secret")

        kwargs["transport"] = httpx.MockTransport(serve)
        return real(*args, **kwargs)

    monkeypatch.setattr(bc.httpx, "Client", factory)
    with caplog.at_level("WARNING"), pytest.raises(bc.WebSearchError) as ei:
        bc.brave_search(query="q", api_key="t", count=3, timeout_seconds=8)
    assert ei.value.code == "web_search_unavailable"
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "brave.com" not in logged  # only the exception TYPE is logged
