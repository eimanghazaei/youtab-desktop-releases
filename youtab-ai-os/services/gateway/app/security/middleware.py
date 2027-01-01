"""Security headers middleware.

Mapped to OWASP A05 (Security Misconfiguration). The header set is
conservative-by-default; specific values come from
``app.core.settings.Settings`` so operators can tune CSP / HSTS without
code changes.

Headers we always set:

- ``Strict-Transport-Security`` — HSTS (we expect TLS termination upstream).
- ``X-Frame-Options: DENY`` — clickjacking; redundant with CSP frame-ancestors but cheap.
- ``X-Content-Type-Options: nosniff`` — MIME sniffing.
- ``Referrer-Policy: strict-origin-when-cross-origin`` — leaky referer headers.
- ``Permissions-Policy`` — disables every powerful feature by default.
- ``Cross-Origin-Opener-Policy: same-origin``.
- ``Cross-Origin-Resource-Policy: same-origin``.
- ``Content-Security-Policy`` — value from settings; tuned per-deployment.

We **do not** set the legacy ``X-XSS-Protection`` header. Modern browsers
ignore it and OWASP recommends omitting it.
"""
from __future__ import annotations

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from app.core.settings import get_settings


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):  # type: ignore[override]
        settings = get_settings()
        response: Response = await call_next(request)

        response.headers.setdefault(
            "Strict-Transport-Security",
            f"max-age={settings.hsts_max_age}; includeSubDomains; preload",
        )
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault(
            "Referrer-Policy", "strict-origin-when-cross-origin"
        )
        response.headers.setdefault(
            "Permissions-Policy",
            "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
        )
        response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        response.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
        response.headers.setdefault("Content-Security-Policy", settings.csp_policy)
        # Drop the deprecated XSS header if anything upstream set it.
        if "X-XSS-Protection" in response.headers:
            del response.headers["X-XSS-Protection"]
        return response
