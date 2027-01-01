"""RFC 7807 ``application/problem+json`` helpers.

Every error returned from the new agent and memory routes is a problem
document. The ergonomic SDKs Phase 7 generates can map these into typed
exception classes uniformly across languages.

Reference: https://www.rfc-editor.org/rfc/rfc7807
"""
from __future__ import annotations

from typing import Any, NoReturn

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

PROBLEM_BASE_TYPE = "https://docs.youtab.io/errors"


def problem(
    *,
    status: int,
    title: str,
    detail: str | None = None,
    type_slug: str | None = None,
    extra: dict[str, Any] | None = None,
) -> JSONResponse:
    """Return an RFC 7807 ``application/problem+json`` response."""
    body: dict[str, Any] = {
        "type": f"{PROBLEM_BASE_TYPE}/{type_slug}" if type_slug else "about:blank",
        "title": title,
        "status": status,
    }
    if detail:
        body["detail"] = detail
    if extra:
        body.update(extra)
    return JSONResponse(
        status_code=status,
        content=body,
        media_type="application/problem+json",
    )


async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Replace FastAPI's default ``{"detail": "..."}`` with a problem doc.

    Wired in ``main.py`` via ``app.add_exception_handler``.
    """
    title = _DEFAULT_TITLES.get(exc.status_code, "Error")
    detail: str | None
    extra: dict[str, Any] = {}
    payload = exc.detail
    if isinstance(payload, dict):
        detail = payload.get("detail") or payload.get("message")
        type_slug = payload.get("type_slug")
        extra = {k: v for k, v in payload.items() if k not in {"detail", "message", "type_slug"}}
    else:
        detail = str(payload) if payload is not None else None
        type_slug = None
    return problem(
        status=exc.status_code,
        title=title,
        detail=detail,
        type_slug=type_slug,
        extra=extra,
    )


def raise_problem(
    *, status: int, type_slug: str, detail: str, **extra: Any
) -> NoReturn:
    """Convenience helper inside route handlers.

    Annotated ``NoReturn`` because it always raises. With ``-> None`` a type
    checker believes control can fall through, so every caller that assigns
    after a guarded ``raise_problem`` reads as possibly-unbound and has to be
    written around.
    """
    raise HTTPException(
        status_code=status,
        detail={"detail": detail, "type_slug": type_slug, **extra},
    )


_DEFAULT_TITLES = {
    400: "Bad Request",
    401: "Unauthorized",
    403: "Forbidden",
    404: "Not Found",
    405: "Method Not Allowed",
    409: "Conflict",
    422: "Unprocessable Entity",
    429: "Too Many Requests",
    500: "Internal Server Error",
    503: "Service Unavailable",
}
