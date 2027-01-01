"""Authenticated internal transport for separated Learning DB authorities.

The serving Gateway authenticates users and owns adoption effects, but it does
not receive producer/verifier database credentials.  These calls preserve the
existing synchronous API while moving those two SQL authorities into internal,
non-ingress processes.  Producer and verifier channels have distinct
credentials and signed audiences, so compromise of one sidecar cannot
authenticate to the other.  Neither channel key can mint Ed25519 evidence.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
import uuid
from typing import Any
from uuid import UUID

import httpx
from fastapi import HTTPException

AUTHORITY_PATH_PREFIX = "/internal/learning-authority"
MAX_CLOCK_SKEW_SECONDS = 30
AUTHORITY_OPERATIONS = frozenset({"candidates", "evidence", "evaluations", "eligibility"})
AUTHORITY_AUDIENCES = frozenset({"producer", "verifier"})
AUTHORITY_ROLES = {
    "producer": "learning-producer-api",
    "verifier": "learning-verifier-api",
}


def canonical_body(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def request_signature(*, key: str, audience: str, path: str, timestamp: str, body: bytes) -> str:
    if audience not in AUTHORITY_AUDIENCES:
        raise ValueError("unknown Learning authority audience")
    material = (
        b"youtab:learning-authority-request:v2\n"
        + audience.encode()
        + b"\n"
        + timestamp.encode()
        + b"\n"
        + path.encode()
        + b"\n"
        + body
    )
    return hmac.new(key.encode(), material, hashlib.sha256).hexdigest()


def verify_request_signature(
    *,
    key: str,
    audience: str,
    path: str,
    timestamp: str,
    body: bytes,
    signature: str,
    now: int | None = None,
) -> bool:
    if audience not in AUTHORITY_AUDIENCES:
        return False
    try:
        observed = int(timestamp)
    except ValueError:
        return False
    current = int(time.time()) if now is None else now
    if abs(current - observed) > MAX_CLOCK_SKEW_SECONDS:
        return False
    expected = request_signature(
        key=key, audience=audience, path=path, timestamp=timestamp, body=body
    )
    return hmac.compare_digest(expected, signature)


def call_internal_authority(
    *,
    service_url: str,
    service_key: str,
    audience: str,
    operation: str,
    body: dict[str, Any],
    actor: dict[str, Any],
) -> dict[str, Any]:
    """Call one exact authority service and preserve its structured HTTP failure."""

    if operation not in AUTHORITY_OPERATIONS:
        raise HTTPException(status_code=500, detail="learning_authority_operation_invalid")
    if audience not in AUTHORITY_AUDIENCES:
        raise HTTPException(status_code=500, detail="learning_authority_audience_invalid")
    if not service_url or len(service_key) < 32:
        raise HTTPException(status_code=503, detail="learning_authority_service_unavailable")
    principal_type = actor.get("principal_type", "user")
    if principal_type not in {"user", "agent", "system"}:
        raise HTTPException(status_code=403, detail="learning_authority_actor_invalid")
    authority_actor = {
        "user_id": str(actor.get("user_id", "")),
        "tenant_id": str(actor.get("tenant_id", "")),
        "role": str(actor.get("role", "")),
        "principal_type": principal_type,
    }
    if not authority_actor["user_id"] or not authority_actor["tenant_id"]:
        raise HTTPException(status_code=403, detail="learning_authority_actor_invalid")
    base_url = service_url.rstrip("/")
    try:
        health_response = httpx.get(base_url + "/health", timeout=10.0)
        health_payload = health_response.json()
        authority_instance_id = UUID(str(health_payload.get("authority_instance_id", "")))
    except (httpx.HTTPError, ValueError, AttributeError) as error:
        raise HTTPException(
            status_code=503, detail="learning_authority_service_unavailable"
        ) from error
    if (
        health_response.status_code != 200
        or not isinstance(health_payload, dict)
        or health_payload.get("status") != "ok"
        or health_payload.get("authority") != AUTHORITY_ROLES[audience]
    ):
        raise HTTPException(status_code=503, detail="learning_authority_service_unavailable")
    path = f"{AUTHORITY_PATH_PREFIX}/{operation}"
    payload = canonical_body(
        {
            "authority_instance_id": str(authority_instance_id),
            "request_id": str(uuid.uuid4()),
            "actor": authority_actor,
            "body": body,
        }
    )
    timestamp = str(int(time.time()))
    signature = request_signature(
        key=service_key, audience=audience, path=path, timestamp=timestamp, body=payload
    )
    try:
        response = httpx.post(
            base_url + path,
            content=payload,
            headers={
                "content-type": "application/json",
                "x-youtab-authority-audience": audience,
                "x-youtab-authority-timestamp": timestamp,
                "x-youtab-authority-signature": signature,
            },
            timeout=10.0,
        )
    except httpx.HTTPError as error:
        raise HTTPException(
            status_code=503, detail="learning_authority_service_unavailable"
        ) from error
    try:
        decoded = response.json()
    except ValueError as error:
        raise HTTPException(
            status_code=502, detail="learning_authority_response_invalid"
        ) from error
    if response.status_code >= 400:
        detail = decoded.get("detail") if isinstance(decoded, dict) else None
        if not isinstance(detail, str):
            detail = "learning_authority_request_failed"
        raise HTTPException(status_code=response.status_code, detail=detail)
    if not isinstance(decoded, dict):
        raise HTTPException(status_code=502, detail="learning_authority_response_invalid")
    return decoded


__all__ = [
    "AUTHORITY_AUDIENCES",
    "AUTHORITY_PATH_PREFIX",
    "AUTHORITY_OPERATIONS",
    "call_internal_authority",
    "canonical_body",
    "request_signature",
    "verify_request_signature",
]
