"""AgentRuntimeConnector — the versioned boundary from ``/v1/agents`` to the engine.

The youtab-ai-os gateway is the product control plane (auth, tenant/user authz,
entitlements, audit, public contracts). The real agent execution — runtime
lifecycle, dispatcher, retries, checkpoints, tools, skills, sandbox execution,
events, artifacts — lives in the Youtab Agent Runtime engine and is reached
ONLY through this connector. The browser never calls the engine directly and
never holds the engine credential.

```
/v1/agents handler  →  AgentRuntimeConnector  →  engine /api/runtime/v1/*  →  kanban engine
```

Security (matches the engine's ``runtime_command_auth`` + ``require_service_identity``):

* **Service auth** — every request carries ``Authorization: Bearer <service
  secret>``; the engine's ``runtime-service`` provider verifies it (constant-time).
* **Identity propagation** — the gateway is the identity authority; it forwards
  the *already-verified* end-user context as ``X-Youtab-Tenant-Id`` /
  ``-User-Id`` / ``-Roles`` / ``-Correlation-Id``. These come from the gateway's
  own JWT/authz, NEVER from the browser.
* **Signed commands** — mutations (create/cancel/retry) additionally carry an
  HMAC signature over ``method|path|tenant|user|timestamp|nonce|sha256(body)``
  plus a single-use nonce and a fresh timestamp, so a captured command cannot be
  replayed or lifted onto another identity.

Failures are translated into a small, honest taxonomy (see
:class:`AgentRuntimeError`); an authenticated-but-empty result is never confused
with an unavailable or incompatible runtime.
"""

from __future__ import annotations

import os

import hashlib
import hmac
import json
import time
import uuid
from collections.abc import Mapping
from typing import Any, cast

import httpx

# Must match youtab_agent_cli.runtime_command_auth on the engine side.
_SIGNATURE_HEADER = "X-Youtab-Runtime-Signature"
_TIMESTAMP_HEADER = "X-Youtab-Runtime-Timestamp"
_NONCE_HEADER = "X-Youtab-Runtime-Nonce"

_API_PREFIX = "/api/runtime/v1"


def _runtime_segment(value: object) -> str:
    """Sign and send exactly one canonical run or artifact identifier."""
    import re
    from urllib.parse import quote

    token = re.fullmatch(r"[A-Za-z0-9_-]{1,256}", str(value)) if value is not None else None
    if not token:
        raise AgentRuntimeError("invalid_identifier", "Invalid runtime identifier", 400)
    return quote(token.group(), safe="")


class AgentRuntimeError(Exception):
    """A connector-level failure translated to a stable product error class.

    ``code`` is machine-readable and safe to surface; ``http_status`` is the
    status the ``/v1/agents`` handler should return to the product client.
    """

    def __init__(self, code: str, message: str, http_status: int = 502) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status


# Engine error code -> (product code, http status). An engine failure never
# leaks as a fake empty success.
_ENGINE_ERROR_MAP: dict[str, tuple[str, int]] = {
    "unauthorized": ("runtime_unauthorized", 502),
    "identity_unverified": ("runtime_identity_unverified", 502),
    "runtime_disabled": ("runtime_unavailable", 503),
    "runtime_unavailable": ("runtime_unavailable", 503),
    "agent_not_found": ("agent_not_found", 404),
    "run_not_found": ("run_not_found", 404),
    "agent_and_task_required": ("invalid_request", 422),
    "missing_signature": ("runtime_command_rejected", 502),
    "bad_signature": ("runtime_command_rejected", 502),
    "expired": ("runtime_command_rejected", 502),
    "replayed": ("conflict", 409),
    "secret_unavailable": ("runtime_unavailable", 503),
    # The engine accepted the request but the SELECTED branded engine cannot
    # serve it (its model tag is unset, it is unknown, or it is unbound). These
    # are about the engine *selection*, not the task, so an Auto run can retry a
    # different rung. Distinct product code so engine_delegate can catch exactly
    # these and fall through the Auto ladder instead of failing the whole run.
    "eco_model_unconfigured": ("engine_selection_unavailable", 409),
    "unknown_engine": ("engine_selection_unavailable", 409),
    "engine_unbound": ("engine_selection_unavailable", 409),
}

# HTTP status (when the body carries no known error code) -> (product code, status).
_STATUS_FALLBACK: dict[int, tuple[str, int]] = {
    401: ("runtime_unauthorized", 502),
    403: ("runtime_forbidden", 502),
    404: ("not_found", 404),
    409: ("conflict", 409),
    422: ("invalid_request", 422),
    429: ("rate_limited", 429),
    503: ("runtime_unavailable", 503),
}


def managed_transport_enabled() -> bool:
    mode = os.getenv("YOUTAB_RUNTIME_TRUST_MODE", "local-standalone")
    if mode not in {"managed", "local-standalone"}:
        raise AgentRuntimeError("invalid_trust_mode", "Invalid Runtime trust mode.", 503)
    return mode == "managed"


class AgentRuntimeConnector:
    """Async client for the engine's ``/api/runtime/v1`` surface."""

    def __init__(
        self,
        base_url: str,
        secret: str,
        *,
        contract_version: str = "1",
        timeout: float = 30.0,
        host_header: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not base_url:
            raise ValueError("AgentRuntimeConnector requires a base_url")
        if not secret or len(secret) < 43:
            # Same bar the engine enforces; a short/absent secret means the
            # boundary is not configured — fail loudly rather than send an
            # unauthenticatable request.
            raise ValueError("AgentRuntimeConnector requires a >=43-char service secret")
        self._base_url = httpx.URL(base_url.rstrip("/"))
        if (self._base_url.scheme not in {"http", "https"} or not self._base_url.host
                or self._base_url.userinfo or self._base_url.query or self._base_url.fragment):
            raise ValueError("Invalid runtime origin")
        self._secret = secret
        self._contract_version = str(contract_version)
        self._timeout = timeout
        # Optional Host header override (loopback-forwarding / reverse-proxy
        # setups where the TCP target differs from the host the engine validates).
        self._host_header = (host_header or "").strip() or None
        # An injected client (tests / shared pool) is not closed by this class.
        self._external_client = client is not None
        self._client = client or httpx.AsyncClient(timeout=timeout)

    async def aclose(self) -> None:
        if not self._external_client:
            await self._client.aclose()

    # ---- header construction ---------------------------------------------

    def _identity_headers(
        self,
        *,
        tenant_id: str,
        user_id: str,
        scope=None,
        roles: list[str] | None,
        correlation_id: str | None,
        idempotency_key: str | None,
    ) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._secret}",
            "X-Youtab-Tenant-Id": tenant_id,
            "X-Youtab-User-Id": user_id,
            "X-Youtab-Roles": ",".join(roles or []),
            "X-Youtab-Correlation-Id": correlation_id or f"cid-{uuid.uuid4().hex}",
        }
        if managed_transport_enabled():
            if scope is None or (scope.tenant_id, scope.user_id) != (tenant_id, user_id):
                raise AgentRuntimeError("scope_denied", "Current managed workspace required.", 403)
            headers["X-Youtab-Workspace-Id"] = scope.workspace_id
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        if self._host_header:
            headers["Host"] = self._host_header
        return headers

    def _sign_headers(
        self,
        *,
        method: str,
        path: str,
        tenant_id: str,
        user_id: str,
        body: bytes,
        correlation_id: str,
    ) -> dict[str, str]:
        ts = str(int(time.time()))
        nonce = f"n-{uuid.uuid4().hex}"
        body_hash = hashlib.sha256(body or b"").hexdigest()
        # Canonical signature v1 (8 fields). Field 8 is the per-request
        # correlation id — the SAME value carried on X-Youtab-Correlation-Id, so
        # a tampered correlation header now fails as bad_signature. The engine
        # (runtime_command_auth.canonical_string) treats the absent proto header
        # as v1 and requires + binds correlation; omitting it here produced a
        # 7-field string that mismatched the engine's 8-field digest → 401.
        canonical = "\n".join(
            [method.upper(), path, tenant_id, user_id, ts, nonce, body_hash, correlation_id]
        )
        sig = hmac.new(
            self._secret.encode("utf-8"), canonical.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        return {
            _SIGNATURE_HEADER: sig,
            _TIMESTAMP_HEADER: ts,
            _NONCE_HEADER: nonce,
        }

    # ---- core request ----------------------------------------------------

    def _runtime_url(self, path: str) -> httpx.URL:
        """Only the configured origin can receive the signed request and service credential."""
        base = self._base_url
        target = base.copy_with(path=base.path.rstrip("/") + path)
        if target.raw_path != base.raw_path.rstrip(b"/") + path.encode("ascii"):
            raise AgentRuntimeError("invalid_path", "Non-canonical runtime path", 400)
        return target

    async def _request(
        self,
        method: str,
        subpath: str,
        *,
        tenant_id: str,
        user_id: str,
        scope=None,
        roles: list[str] | None = None,
        correlation_id: str | None = None,
        params: Mapping[str, Any] | None = None,
        json_body: Mapping[str, Any] | None = None,
        signed: bool = False,
        account_session_id: str | None = None,
        account_thread_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        path = f"{_API_PREFIX}{subpath}"
        url = self._runtime_url(path)
        # Canonical body bytes: exactly what is sent, so the engine's body hash
        # matches. httpx would re-encode json=..., so we encode once here and
        # send content=... to keep the signed bytes identical to the wire bytes.
        body_bytes = b""
        # Resolve the correlation id ONCE so the value on X-Youtab-Correlation-Id
        # and the value bound into the signature (canonical v1 field 8) are
        # identical. Minting it independently in two places would sign one id and
        # send another → guaranteed bad_signature on the engine.
        correlation = correlation_id or f"cid-{uuid.uuid4().hex}"
        headers = self._identity_headers(
            tenant_id=tenant_id,
            user_id=user_id,
            scope=scope, roles=roles,
            correlation_id=correlation,
            idempotency_key=idempotency_key,
        )
        if signed and managed_transport_enabled():
            nonce = "n-" + uuid.uuid4().hex
            json_body = dict(json_body or {})
            from app.brain import get_brain
            key_id, grant = get_brain().issue_runtime_grant(scope, subpath, json_body, correlation, nonce)
            headers.update({"X-Youtab-Execution-Grant": grant, "X-Youtab-Runtime-Keyid": key_id,
                            "X-Youtab-Runtime-Proto": "youtab.runtime-sig.v2"})
            if subpath == "/runs":
                from urllib.parse import urlsplit

                destination = urlsplit(url)
                if destination.scheme != "https" and not (
                    destination.scheme == "http" and destination.hostname in {"localhost", "127.0.0.1", "::1"}
                ):
                    raise AgentRuntimeError("handoff_tls_required", "Account handoff requires TLS.", 503)
                if not account_session_id or not account_thread_id:
                    raise AgentRuntimeError("account_binding_required", "Account and thread required.", 403)
                from app.auth.tokens import create_managed_read_token

                token = create_managed_read_token(
                    scope=scope, session_id=account_session_id, thread_id=account_thread_id,
                    original=json_body["task"], expires_in=json_body["max_runtime_seconds"],
                )
                json_body["account_handoff_thread_id"] = account_thread_id
                json_body["account_handoff_sha256"] = hashlib.sha256(token.encode("ascii")).hexdigest()
                headers["X-Youtab-Account-Handoff"] = token
        if json_body is not None:
            body_bytes = json.dumps(json_body, separators=(",", ":")).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if signed and "X-Youtab-Execution-Grant" in headers:
            ts = str(int(time.time()))
            canonical = "\n".join([headers["X-Youtab-Runtime-Proto"], method.upper(), path,
                                   tenant_id, scope.workspace_id, user_id, ts, nonce,
                                   hashlib.sha256(body_bytes).hexdigest(), correlation, key_id])
            headers.update({_SIGNATURE_HEADER: hmac.new(self._secret.encode(), canonical.encode(),
                                                        hashlib.sha256).hexdigest(),
                            _TIMESTAMP_HEADER: ts, _NONCE_HEADER: nonce})
        elif signed:
            headers.update(
                self._sign_headers(
                    method=method,
                    path=path,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    body=body_bytes,
                    correlation_id=correlation,
                )
            )
        try:
            resp = await self._client.request(
                method,
                url,
                headers=headers,
                follow_redirects=False,
                params=dict(params) if params else None,
                content=body_bytes if json_body is not None else None,
            )
        except httpx.TimeoutException as exc:
            raise AgentRuntimeError("timeout", f"runtime request timed out: {exc}", 504) from exc
        except httpx.HTTPError as exc:
            raise AgentRuntimeError(
                "runtime_unavailable", f"runtime unreachable: {exc}", 503
            ) from exc

        if resp.status_code >= 400:
            self._raise_for_response(resp)
        try:
            return cast("dict[str, Any]", resp.json())
        except ValueError as exc:
            raise AgentRuntimeError(
                "runtime_bad_response", "runtime returned a non-JSON body", 502
            ) from exc

    def _raise_for_response(self, resp: httpx.Response) -> None:
        code = None
        try:
            payload = resp.json()
            if isinstance(payload, dict):
                err = payload.get("error") or payload.get("detail")
                if isinstance(err, dict):
                    err = err.get("error")
                code = err if isinstance(err, str) else None
        except ValueError:
            code = None
        if code and code in _ENGINE_ERROR_MAP:
            product_code, status = _ENGINE_ERROR_MAP[code]
            raise AgentRuntimeError(product_code, f"engine: {code}", status)
        fallback = _STATUS_FALLBACK.get(resp.status_code)
        if fallback:
            product_code, status = fallback
            raise AgentRuntimeError(product_code, f"engine http {resp.status_code}", status)
        raise AgentRuntimeError("runtime_error", f"engine http {resp.status_code}", 502)

    # ---- version negotiation --------------------------------------------

    async def handshake(self, *, tenant_id: str, user_id: str, scope=None, roles=None) -> dict:
        """Confirm the engine speaks a compatible contract. Raise on mismatch."""
        caps = await self._request(
            "GET", "/capabilities", tenant_id=tenant_id, user_id=user_id, scope=scope, roles=roles
        )
        engine_contract = str(caps.get("contract_version", ""))
        if engine_contract != self._contract_version:
            raise AgentRuntimeError(
                "runtime_incompatible",
                f"engine contract {engine_contract!r} != connector {self._contract_version!r}",
                502,
            )
        return caps

    # ---- reads -----------------------------------------------------------

    async def health(self, *, tenant_id: str, user_id: str, scope=None, roles=None) -> dict:
        return await self._request(
            "GET", "/health", tenant_id=tenant_id, user_id=user_id, scope=scope, roles=roles
        )

    async def list_agents(self, *, tenant_id, user_id, scope=None, roles=None, correlation_id=None) -> dict:
        return await self._request(
            "GET",
            "/agents",
            tenant_id=tenant_id,
            user_id=user_id,
            scope=scope, roles=roles,
            correlation_id=correlation_id,
        )

    async def list_engine_catalog(
        self, *, tenant_id, user_id, scope=None, roles=None, correlation_id=None
    ) -> dict:
        """The engine's branded product-engine catalogue with honest availability.

        The engine is the execution authority and therefore the authority on
        which product engine (Eco, Amour, …) can serve a run right now. The
        gateway projects this into the consumer catalogue; it never invents
        availability of its own.
        """
        return await self._request(
            "GET",
            "/engines",
            tenant_id=tenant_id,
            user_id=user_id,
            scope=scope, roles=roles,
            correlation_id=correlation_id,
        )

    async def list_runs(
        self,
        *,
        tenant_id,
        user_id,
        scope=None, roles=None,
        correlation_id=None,
        limit: int = 25,
        offset: int = 0,
        status: str | None = None,
    ) -> dict:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if status:
            params["status"] = status
        return await self._request(
            "GET",
            "/runs",
            tenant_id=tenant_id,
            user_id=user_id,
            scope=scope, roles=roles,
            correlation_id=correlation_id,
            params=params,
        )

    async def get_run(self, run_id, *, tenant_id, user_id, scope=None, roles=None, correlation_id=None) -> dict:
        return await self._request(
            "GET",
            f"/runs/{_runtime_segment(run_id)}",
            tenant_id=tenant_id,
            user_id=user_id,
            scope=scope, roles=roles,
            correlation_id=correlation_id,
        )

    async def get_events(
        self,
        run_id,
        *,
        tenant_id,
        user_id,
        scope=None, roles=None,
        correlation_id=None,
        after: int = 0,
        limit: int = 500,
    ) -> dict:
        return await self._request(
            "GET",
            f"/runs/{_runtime_segment(run_id)}/events",
            tenant_id=tenant_id,
            user_id=user_id,
            scope=scope, roles=roles,
            correlation_id=correlation_id,
            params={"after": after, "limit": limit},
        )

    async def get_artifacts(
        self, run_id, *, tenant_id, user_id, scope=None, roles=None, correlation_id=None
    ) -> dict:
        return await self._request(
            "GET",
            f"/runs/{_runtime_segment(run_id)}/artifacts",
            tenant_id=tenant_id,
            user_id=user_id,
            scope=scope, roles=roles,
            correlation_id=correlation_id,
        )

    async def get_logs(
        self,
        run_id,
        *,
        tenant_id,
        user_id,
        scope=None, roles=None,
        correlation_id=None,
        tail_bytes: int = 65536,
    ) -> dict:
        return await self._request(
            "GET",
            f"/runs/{_runtime_segment(run_id)}/logs",
            tenant_id=tenant_id,
            user_id=user_id,
            scope=scope, roles=roles,
            correlation_id=correlation_id,
            params={"tail_bytes": tail_bytes},
        )

    async def get_artifact_content(
        self,
        run_id,
        artifact_id,
        *,
        tenant_id,
        user_id,
        scope=None, roles=None,
        correlation_id=None,
    ) -> tuple[bytes, str, str]:
        """Fetch one artifact's raw bytes. Returns (data, content_type, filename).

        A raw (non-JSON) GET so binary artifacts stream through unchanged. Errors
        are mapped to the same taxonomy as :meth:`_request`.
        """
        path = f"{_API_PREFIX}/runs/{_runtime_segment(run_id)}/artifacts/{_runtime_segment(artifact_id)}"
        url = self._runtime_url(path)
        headers = self._identity_headers(
            tenant_id=tenant_id,
            user_id=user_id,
            scope=scope, roles=roles,
            correlation_id=correlation_id,
            idempotency_key=None,
        )
        try:
            resp = await self._client.request("GET", url, headers=headers, follow_redirects=False)
        except httpx.TimeoutException as exc:
            raise AgentRuntimeError("timeout", f"runtime request timed out: {exc}", 504) from exc
        except httpx.HTTPError as exc:
            raise AgentRuntimeError(
                "runtime_unavailable", f"runtime unreachable: {exc}", 503
            ) from exc
        if resp.status_code >= 400:
            self._raise_for_response(resp)
        cd = resp.headers.get("content-disposition", "")
        filename = ""
        if "filename=" in cd:
            filename = cd.split("filename=", 1)[1].strip().strip('"')
        return (
            resp.content,
            resp.headers.get("content-type", "application/octet-stream"),
            filename or f"artifact-{artifact_id}",
        )

    async def list_tools(self, *, tenant_id, user_id, scope=None, roles=None, correlation_id=None) -> dict:
        return await self._request(
            "GET",
            "/tools",
            tenant_id=tenant_id,
            user_id=user_id,
            scope=scope, roles=roles,
            correlation_id=correlation_id,
        )

    async def list_skills(self, *, tenant_id, user_id, scope=None, roles=None, correlation_id=None) -> dict:
        return await self._request(
            "GET",
            "/skills",
            tenant_id=tenant_id,
            user_id=user_id,
            scope=scope, roles=roles,
            correlation_id=correlation_id,
        )

    async def list_sandboxes(self, *, tenant_id, user_id, scope=None, roles=None, correlation_id=None) -> dict:
        return await self._request(
            "GET",
            "/sandboxes",
            tenant_id=tenant_id,
            user_id=user_id,
            scope=scope, roles=roles,
            correlation_id=correlation_id,
        )

    # ---- mutations (signed) ---------------------------------------------

    async def create_run(
        self,
        *,
        tenant_id,
        user_id,
        scope=None, roles=None,
        correlation_id=None,
        agent: str,
        task: str,
        idempotency_key: str | None = None,
        goal_mode: bool = False,
        title: str | None = None,
        skills: list[str] | None = None,
        max_runtime_seconds: int | None = None,
        deterministic: bool = False,
        engine: str | None = None,
        account_session_id: str | None = None,
        account_thread_id: str | None = None,
    ) -> dict:
        body: dict[str, Any] = {"agent": agent, "task": task, "goal_mode": goal_mode}
        if title:
            body["title"] = title
        # The resolved PRODUCT ENGINE selection (a profile id, e.g. "amour.v03").
        # The engine maps it to its own worker profile/model and executes; the
        # gateway never sends a raw provider, model or endpoint. Absent -> the
        # engine runs its own default (the working default path is unchanged).
        if engine:
            body["engine"] = engine
        if skills is not None:
            body["skills"] = skills
        if max_runtime_seconds is not None:
            body["max_runtime_seconds"] = max_runtime_seconds
        # Opt-in to the NON-PRODUCTION deterministic integration worker. The
        # engine honours it only in non-production; a production run is never
        # downgraded from the real model-backed agent.
        if deterministic:
            body["deterministic"] = True
        return await self._request(
            "POST",
            "/runs",
            tenant_id=tenant_id,
            user_id=user_id,
            scope=scope, roles=roles,
            correlation_id=correlation_id,
            json_body=body,
            signed=True,
            account_session_id=account_session_id,
            account_thread_id=account_thread_id,
            idempotency_key=idempotency_key,
        )

    async def cancel_run(
        self, run_id, *, tenant_id, user_id, scope=None, roles=None, correlation_id=None
    ) -> dict:
        return await self._request(
            "POST",
            f"/runs/{_runtime_segment(run_id)}/cancel",
            tenant_id=tenant_id,
            user_id=user_id,
            scope=scope, roles=roles,
            correlation_id=correlation_id,
            json_body={},
            signed=True,
        )

    async def retry_run(
        self, run_id, *, tenant_id, user_id, scope=None, roles=None, correlation_id=None
    ) -> dict:
        return await self._request(
            "POST",
            f"/runs/{_runtime_segment(run_id)}/retry",
            tenant_id=tenant_id,
            user_id=user_id,
            scope=scope, roles=roles,
            correlation_id=correlation_id,
            json_body={},
            signed=True,
        )


# ---------------------------------------------------------------------------
# Settings-backed shared instance
# ---------------------------------------------------------------------------

_shared: AgentRuntimeConnector | None = None


def get_runtime_connector() -> AgentRuntimeConnector | None:
    """Return the process-wide connector, or None when the engine isn't configured.

    Lazily builds one shared connector (pooled AsyncClient) from settings. A
    None return means ``/v1/agents`` should use its in-gateway fallback rather
    than the engine — the caller must handle both, honestly (never present a
    fallback as the live engine).
    """
    global _shared
    if _shared is not None:
        return _shared
    # Import lazily so this module stays importable (and unit-testable) without
    # the full settings/app import graph.
    from app.core.settings import get_settings

    settings = get_settings()
    if not settings.agent_runtime_enabled:
        return None
    _shared = AgentRuntimeConnector(
        settings.agent_runtime_engine_url,
        settings.agent_runtime_service_secret,
        contract_version=settings.agent_runtime_contract_version,
        timeout=float(settings.agent_runtime_timeout_seconds),
        host_header=settings.agent_runtime_engine_host_header or None,
    )
    return _shared


def reset_runtime_connector() -> None:
    """Drop the cached connector (test teardown / settings reload)."""
    global _shared
    _shared = None
