from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from app.security.rate_limit import check_rate_limit
from app.security.trusted_proxies import UNKNOWN_CLIENT_IP, get_client_ip

# Namespaced sentinel for requests whose ASGI scope carries no peer address.
# Chosen so it cannot collide with any real IPv4/IPv6 host string.
CLIENTLESS_BUCKET = "__clientless__"


class RateLimitMiddleware(BaseHTTPMiddleware):
    """One bucket per caller — not one bucket for the whole product.

    This used to key on ``request.client.host``. In production the gateway
    sits behind nginx, so that value is the proxy's address and it is the
    same for every request from everyone: **the entire product shared a
    single 60-per-minute bucket**, enforced before authentication. Any one
    caller could spend it and lock out every customer and the Owner, without
    logging in, at about one request a second. It also silently capped the
    whole service at 60 requests a minute, which surfaces as unrelated things
    failing at random under load — the Owner's pricing panel answering 429
    is how this was found.

    The old code named this defect in a comment and deferred it, on the
    grounds that per-caller buckets change production capacity and that is
    the Owner's call. The capacity change is real and is the point:
    **60/minute for everyone together becomes 60/minute each.**

    Identity comes from ``get_client_ip``, the reviewed resolver that reads
    ``X-Forwarded-For`` *only* when the immediate peer is inside
    ``TRUSTED_PROXIES_CIDR``. Reading that header from an untrusted peer
    would be worse than the shared bucket, not better: anyone could mint a
    fresh bucket per request by varying a header, and the limiter would be
    decorative.

    Note ``TRUSTED_PROXIES_CIDR`` is deliberately NOT added to the compose
    file. Its loader falls back to a default covering loopback and RFC1918
    only when the variable is *absent*; a variable declared in compose with
    nothing behind it arrives as ``""``, which parses to an empty trusted
    set, which means XFF is never read — and that would put every caller
    back in one bucket while looking configured. Absent is the working state.

    How far this goes depends on what nginx puts in the header. Where it
    forwards the real client, buckets are per client. Where the chain ends at
    a CDN edge, they are per edge — still hundreds of buckets instead of one,
    but not per person. Making it exact is a change to the host's nginx
    configuration, which is outside this repository.
    """

    @staticmethod
    def client_key(request: Request) -> str:
        """Who this request is counted against.

        `request.client` really is None for ASGI scopes with no peer (some
        test transports, non-HTTP scopes). The original unguarded
        `request.client.host` raised AttributeError -> HTTP 500 from
        middleware mounted on every request.

        Unidentifiable callers share one bounded bucket. That is the
        conservative direction — an unknown peer is limited MORE than a known
        one, never less — so neither branch can be used as a bypass. The
        sentinel is namespaced so no genuine address lands in it: `_` is not
        valid in an IPv4 or IPv6 literal.
        """
        if request.client is None:
            return CLIENTLESS_BUCKET
        resolved = get_client_ip(request)
        return CLIENTLESS_BUCKET if resolved == UNKNOWN_CLIENT_IP else resolved

    async def dispatch(self, request: Request, call_next):
        if not check_rate_limit(self.client_key(request)):
            return JSONResponse(
                status_code=429,
                content={"detail": "rate_limit_exceeded"},
            )

        return await call_next(request)
