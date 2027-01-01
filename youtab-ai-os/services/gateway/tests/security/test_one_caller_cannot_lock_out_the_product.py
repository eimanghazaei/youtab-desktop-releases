"""The rate limiter counts callers, not the proxy in front of them.

Found from the Owner's own pricing panel answering `429`. The limiter keyed
on `request.client.host`, which behind nginx is the proxy's address and is
identical for every request from everyone — so the whole product shared one
60-per-minute bucket, enforced before authentication. One caller could spend
it at about a request a second and lock out every customer and the Owner.

The shape is the wallet bug again: a per-identity control keyed on something
that is not per-identity.
"""

from __future__ import annotations

import pytest
from app.security import rate_limit
from app.security.rate_limit_middleware import CLIENTLESS_BUCKET, RateLimitMiddleware
from fastapi import FastAPI
from fastapi.testclient import TestClient

PROXY = "172.18.0.5"  # a docker bridge address: inside the trusted default
ALICE = "203.0.113.7"
BOB = "198.51.100.9"


@pytest.fixture(autouse=True)
def clean_store():
    rate_limit.requests_store.clear()
    yield
    rate_limit.requests_store.clear()


@pytest.fixture()
def app():
    application = FastAPI()
    application.add_middleware(RateLimitMiddleware)

    @application.get("/probe")
    async def probe():
        return {"ok": True}

    return application


def call(app, *, peer: str | None = PROXY, forwarded: str | None = None):
    """One request, arriving from `peer`, carrying `forwarded` as XFF."""
    headers = {"X-Forwarded-For": forwarded} if forwarded else {}
    client = TestClient(app, client=(peer, 51000)) if peer else TestClient(app)
    return client.get("/probe", headers=headers)


def spend(app, n: int, **kw):
    return [call(app, **kw).status_code for _ in range(n)]


def test_one_caller_cannot_spend_everybody_elses_requests(app):
    """The defect, stated as a test.

    Alice exhausts her allowance through the proxy. Bob, arriving through the
    same proxy a moment later, must still be served.
    """
    spent = spend(app, rate_limit.RATE_LIMIT, forwarded=ALICE)
    assert spent[-1] == 200, "Alice ran out early"

    assert call(app, forwarded=ALICE).status_code == 429, "Alice was not limited at all"
    assert (
        call(app, forwarded=BOB).status_code == 200
    ), "Bob was locked out by Alice — every caller is still sharing one bucket"


def test_a_caller_is_still_limited(app):
    """The other half. Without this, 'never limit anyone' would also pass."""
    spend(app, rate_limit.RATE_LIMIT, forwarded=ALICE)

    assert call(app, forwarded=ALICE).status_code == 429


def test_the_forwarded_header_is_ignored_from_an_untrusted_peer(app):
    """Otherwise the limiter is decorative.

    A caller who is not a trusted proxy could mint a fresh bucket per request
    by varying one header — worse than a shared bucket, because it would look
    like a working control.
    """
    outsider = "203.0.113.200"
    codes = [
        call(app, peer=outsider, forwarded=f"10.0.0.{i}").status_code
        for i in range(rate_limit.RATE_LIMIT + 1)
    ]

    assert codes[-1] == 429, "a spoofed header bought an unlimited allowance"


def peerless_request():
    """A scope with no peer. `TestClient` always supplies one, so this cannot
    be produced through the client — and the branch it exercises is the one
    that used to raise AttributeError inside middleware mounted on every
    request, i.e. a 500 for everybody."""
    from starlette.requests import Request

    return Request(
        {"type": "http", "method": "GET", "path": "/probe", "headers": [], "client": None}
    )


def test_a_request_with_no_peer_is_bucketed_rather_than_crashing():
    request = peerless_request()

    assert request.client is None
    assert RateLimitMiddleware(app=None).client_key(request) == CLIENTLESS_BUCKET


def test_unidentifiable_callers_share_one_bounded_bucket():
    """Conservative direction: unknown is limited more, never less."""
    codes = [check(CLIENTLESS_BUCKET) for _ in range(rate_limit.RATE_LIMIT + 1)]

    assert codes[-1] is False
    assert CLIENTLESS_BUCKET in rate_limit.requests_store


def check(key):
    return rate_limit.check_rate_limit(key)


def test_the_store_does_not_grow_forever(app):
    """A key per caller is a memory leak the single shared key was hiding.

    `requests_store` lives as long as the process. Expired entries used to be
    filtered but the key was left behind, so every address that ever reached
    the gateway would keep one — unbounded, in the middleware that runs on
    every request.
    """
    for i in range(50):
        call(app, forwarded=f"203.0.113.{i}")
    assert len(rate_limit.requests_store) == 50

    # Walk every window past its end, and the sweep clock with it, exactly as
    # a minute of real time would.
    rate_limit.requests_store.update(
        {
            k: [ts - rate_limit.WINDOW_SECONDS - 1 for ts in v]
            for k, v in rate_limit.requests_store.items()
        }
    )
    rate_limit._last_sweep -= rate_limit.WINDOW_SECONDS + 1

    call(app, forwarded="203.0.113.0")

    assert len(rate_limit.requests_store) == 1, "expired callers were kept forever"
