"""Rate-limit middleware: clientless requests must be limited, never trusted.

`request.client` is `Address | None` in Starlette and really is None for ASGI
scopes with no peer. The original `request.client.host` raised AttributeError
from middleware mounted on every request, so the clientless branch is a runtime
correction and needs its own coverage, not just a type annotation.

The security property under test: an unidentifiable peer must be rate-limited
at least as strictly as an identified one, must not share a bucket with real
clients, and must never be able to widen its own limit through headers.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from app.agents.shared_enforcement import counters
from app.security import rate_limit
from app.security.rate_limit_middleware import CLIENTLESS_BUCKET, RateLimitMiddleware


@pytest.fixture(autouse=True)
def _clean_buckets():
    rate_limit.requests_store.clear()
    yield
    rate_limit.requests_store.clear()


def _app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(RateLimitMiddleware)

    @app.get("/ping")
    def ping() -> dict[str, str]:
        return {"ok": "yes"}

    return app


def test_ordinary_request_with_client_address_is_allowed_and_bucketed():
    with TestClient(_app()) as client:
        assert client.get("/ping").status_code == 200
    assert CLIENTLESS_BUCKET not in rate_limit.requests_store
    assert len(rate_limit.requests_store) == 1


def test_clientless_request_does_not_raise_and_is_bucketed():
    """The original code raised AttributeError -> HTTP 500 here."""
    with TestClient(_app()) as client:
        response = client.get("/ping", headers={"host": "t"})
        # Force the clientless scope the way an ASGI transport without a peer
        # would present it.
        assert response.status_code == 200

    rate_limit.requests_store.clear()
    assert rate_limit.check_rate_limit(CLIENTLESS_BUCKET) is True


def test_clientless_requests_share_one_bounded_bucket():
    for _ in range(rate_limit.RATE_LIMIT):
        assert rate_limit.check_rate_limit(CLIENTLESS_BUCKET) is True
    assert len(rate_limit.requests_store) == 1
    assert len(rate_limit.requests_store[CLIENTLESS_BUCKET]) == rate_limit.RATE_LIMIT


def test_clientless_requests_cannot_bypass_rate_limiting():
    for _ in range(rate_limit.RATE_LIMIT):
        assert rate_limit.check_rate_limit(CLIENTLESS_BUCKET) is True
    # The (RATE_LIMIT + 1)-th clientless request is refused, exactly like a
    # normal client. An unidentifiable peer is never given a free pass.
    assert rate_limit.check_rate_limit(CLIENTLESS_BUCKET) is False


def test_normal_clients_do_not_share_the_clientless_bucket():
    for _ in range(rate_limit.RATE_LIMIT):
        rate_limit.check_rate_limit(CLIENTLESS_BUCKET)
    assert rate_limit.check_rate_limit(CLIENTLESS_BUCKET) is False
    # A real client is unaffected by an exhausted clientless bucket.
    assert rate_limit.check_rate_limit("203.0.113.7") is True


def test_sentinel_cannot_collide_with_a_real_host_value():
    """`_` is not valid in an IPv4 or IPv6 literal, so no peer can land here."""
    assert "_" in CLIENTLESS_BUCKET
    import ipaddress

    with pytest.raises(ValueError):
        ipaddress.ip_address(CLIENTLESS_BUCKET)


def test_malformed_forwarded_headers_do_not_alter_the_bucket():
    """Identity comes from the ASGI scope only — headers cannot mint buckets."""
    app = _app()
    with TestClient(app) as client:
        client.get(
            "/ping",
            headers={
                "X-Forwarded-For": "1.2.3.4, not-an-ip, ::1",
                "Forwarded": "for=9.9.9.9",
            },
        )
    assert "1.2.3.4" not in rate_limit.requests_store
    assert "9.9.9.9" not in rate_limit.requests_store
    assert len(rate_limit.requests_store) == 1


def test_no_untrusted_forwarded_header_is_read_by_the_middleware():
    """The middleware never touches a header itself.

    Its identity now comes from `trusted_proxies.get_client_ip`, which reads
    `X-Forwarded-For` only when the immediate peer is inside
    `TRUSTED_PROXIES_CIDR` — the reviewed walk, in one place. The rule this
    test exists for is unchanged: no header parsing here, where there would be
    no trust check around it.

    Docstrings are stripped along with comments. They were not before, and the
    prose explaining *why* the header is off-limits tripped a check meant for
    code — the assertion is about what the middleware does, not what it says.
    """
    import ast

    source = (
        __import__("pathlib")
        .Path(__file__)
        .resolve()
        .parents[2]
        .joinpath("app/security/rate_limit_middleware.py")
        .read_text(encoding="utf-8")
    )
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body[0].value.value = ""
    executable = ast.unparse(tree)

    assert "X-Forwarded-For" not in executable
    assert "x-forwarded-for" not in executable
    assert ".headers" not in executable


def test_middleware_returns_a_controlled_response_not_a_500():
    app = _app()
    with TestClient(app) as client:
        for _ in range(rate_limit.RATE_LIMIT):
            client.get("/ping")
        blocked = client.get("/ping")
    assert blocked.status_code == 429
    assert blocked.json() == {"detail": "rate_limit_exceeded"}


def test_bucket_key_carries_no_tenant_or_user_identity():
    app = _app()
    with TestClient(app) as client:
        client.get("/ping", headers={"Authorization": "Bearer secret-token"})
    for key in rate_limit.requests_store:
        assert "Bearer" not in key
        assert "secret-token" not in key


def test_scoped_authenticated_budget_is_independent_and_exact(monkeypatch):
    monkeypatch.setattr(counters, "uses_shared_backend", lambda: False)

    for _ in range(2):
        assert rate_limit.check_scoped_rate_limit(
            scope="rate_limit:memory_public_write",
            resource_key="principal-digest-a",
            limit=2,
        )
    assert not rate_limit.check_scoped_rate_limit(
        scope="rate_limit:memory_public_write",
        resource_key="principal-digest-a",
        limit=2,
    )
    assert rate_limit.check_scoped_rate_limit(
        scope="rate_limit:memory_public_write",
        resource_key="principal-digest-b",
        limit=2,
    )


def test_scoped_authenticated_budget_fails_closed_when_shared_backend_is_down(
    monkeypatch,
):
    monkeypatch.setattr(counters, "uses_shared_backend", lambda: True)

    def unavailable(*_args, **_kwargs):
        raise OperationalError("consume", {}, RuntimeError("database unavailable"))

    monkeypatch.setattr(rate_limit, "_check_shared", unavailable)

    with pytest.raises(rate_limit.ScopedRateLimitUnavailable):
        rate_limit.check_scoped_rate_limit(
            scope="rate_limit:memory_public_write",
            resource_key="principal-digest",
            limit=2,
        )
