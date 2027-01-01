"""Non-ingress producer/verifier API with exact process and DB authority."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from typing import Any, Literal
from uuid import UUID, uuid4

from app.core.settings import get_settings
from app.db.database import LearningProducerSessionLocal, LearningVerifierSessionLocal
from app.learning_authority import routes
from app.learning_authority.internal_transport import (
    MAX_CLOCK_SKEW_SECONDS,
    verify_request_signature,
)
from app.learning_authority.schemas import (
    CandidateIntakeBody,
    EligibilityBody,
    EvaluationBody,
    EvidenceBody,
)
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

# This private boundary accepts compact typed envelopes, never arbitrary files.
# Bound work before signature/JSON parsing so an authenticated or unauthenticated
# peer cannot turn the authority sidecar into an unbounded memory sink.
MAX_AUTHORITY_REQUEST_BYTES = 1024 * 1024

# Bind every signed request to one unpredictable process lifetime. That makes a
# captured envelope invalid in a sibling blue/green generation and after a
# restart; within its one valid lifetime, the request UUID is consumed under a
# process lock. A legitimate transport retry discovers the current instance and
# creates a fresh UUID while the mutation's durable object/idempotency contract
# still recovers the original result.
_AUTHORITY_INSTANCE_ID = uuid4()
_request_ids_lock = threading.Lock()
_consumed_request_ids: dict[UUID, int] = {}


def _consume_request_id(request_id: UUID, *, timestamp: str) -> bool:
    observed = int(timestamp)
    current = int(time.time())
    expires_at = observed + MAX_CLOCK_SKEW_SECONDS
    with _request_ids_lock:
        for stale in tuple(
            key for key, expiry in _consumed_request_ids.items() if expiry < current
        ):
            _consumed_request_ids.pop(stale, None)
        if request_id in _consumed_request_ids:
            return False
        _consumed_request_ids[request_id] = expires_at
        return True


class InternalAuthorityActor(BaseModel):
    """The complete trusted actor surface accepted from Gateway."""

    model_config = ConfigDict(extra="forbid")
    user_id: str = Field(min_length=1, max_length=255)
    tenant_id: str = Field(min_length=1, max_length=255)
    role: Literal["super_admin"]
    principal_type: Literal["user", "agent", "system"] = "user"


class InternalAuthorityEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")
    authority_instance_id: UUID
    request_id: UUID
    actor: InternalAuthorityActor
    body: dict[str, Any]


@app.get("/health")
def health() -> dict[str, str]:
    """Report ready only after the process proves its exact PostgreSQL identity.

    Compose and Gateway both use this endpoint as a readiness decision, not as
    a process-only liveness ping.  Returning ``ok`` without opening the
    dedicated database allowed a sidecar with an unreachable or crossed DSN to
    pass deployment readiness even though its first mutation would fail.
    """

    settings = get_settings()
    role = settings.process_role
    if role == "learning-producer-api":
        factory = LearningProducerSessionLocal
        expected_database_role = routes.LEARNING_PRODUCER_DB_ROLE
    elif role == "learning-verifier-api":
        factory = LearningVerifierSessionLocal
        expected_database_role = routes.LEARNING_VERIFIER_DB_ROLE
    else:
        raise HTTPException(status_code=503, detail="learning_authority_role_invalid")
    if factory is None:
        raise HTTPException(status_code=503, detail="learning_authority_database_unavailable")
    session = factory()
    try:
        observed_database_role = session.execute(text("SELECT current_user")).scalar_one()
    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=503, detail="learning_authority_database_unavailable"
        ) from error
    finally:
        session.close()
    if observed_database_role != expected_database_role:
        raise HTTPException(status_code=503, detail="learning_authority_database_identity_invalid")
    return {
        "status": "ok",
        "authority": role,
        "authority_instance_id": str(_AUTHORITY_INSTANCE_ID),
    }


@app.post("/internal/learning-authority/{operation}")
async def execute(operation: str, request: Request) -> dict[str, Any]:
    settings = get_settings()
    producer_operations = {"candidates"}
    verifier_operations = {"evidence", "evaluations", "eligibility"}
    role = settings.process_role
    if role == "learning-producer-api":
        expected_audience = "producer"
        service_key = settings.learning_producer_service_key
        allowed_operations = producer_operations
        factory = LearningProducerSessionLocal
    elif role == "learning-verifier-api":
        expected_audience = "verifier"
        service_key = settings.learning_verifier_service_key
        allowed_operations = verifier_operations
        factory = LearningVerifierSessionLocal
    else:
        raise HTTPException(status_code=503, detail="learning_authority_role_invalid")
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            declared_length = int(content_length)
        except ValueError as error:
            raise HTTPException(
                status_code=400, detail="learning_authority_content_length_invalid"
            ) from error
        if declared_length < 0:
            raise HTTPException(
                status_code=400, detail="learning_authority_content_length_invalid"
            )
        if declared_length > MAX_AUTHORITY_REQUEST_BYTES:
            raise HTTPException(status_code=413, detail="learning_authority_request_too_large")
    chunks: list[bytes] = []
    received = 0
    async for chunk in request.stream():
        received += len(chunk)
        if received > MAX_AUTHORITY_REQUEST_BYTES:
            raise HTTPException(status_code=413, detail="learning_authority_request_too_large")
        chunks.append(chunk)
    raw = b"".join(chunks)
    audience = request.headers.get("x-youtab-authority-audience", "")
    timestamp = request.headers.get("x-youtab-authority-timestamp", "")
    signature = request.headers.get("x-youtab-authority-signature", "")
    if audience != expected_audience or not verify_request_signature(
        key=service_key,
        audience=audience,
        path=request.url.path,
        timestamp=timestamp,
        body=raw,
        signature=signature,
    ):
        raise HTTPException(status_code=401, detail="learning_authority_request_unauthenticated")
    try:
        envelope = InternalAuthorityEnvelope.model_validate(json.loads(raw))
    except (json.JSONDecodeError, ValidationError) as error:
        raise HTTPException(status_code=422, detail="learning_authority_request_invalid") from error

    if envelope.authority_instance_id != _AUTHORITY_INSTANCE_ID:
        raise HTTPException(status_code=409, detail="learning_authority_instance_changed")
    if operation not in allowed_operations:
        raise HTTPException(status_code=403, detail="learning_authority_operation_forbidden")
    if factory is None:
        raise HTTPException(status_code=503, detail="learning_authority_database_unavailable")

    dispatch: dict[str, tuple[type[BaseModel], Callable[..., BaseModel]]] = {
        "candidates": (CandidateIntakeBody, routes.register_candidate),
        "evidence": (EvidenceBody, routes.record_evidence),
        "evaluations": (EvaluationBody, routes.record_evaluation),
        "eligibility": (EligibilityBody, routes.issue_eligibility),
    }
    schema, handler = dispatch[operation]
    try:
        parsed = schema.model_validate(envelope.body)
    except ValidationError as error:
        raise HTTPException(status_code=422, detail="learning_authority_body_invalid") from error
    if not _consume_request_id(envelope.request_id, timestamp=timestamp):
        raise HTTPException(status_code=409, detail="learning_authority_request_replayed")
    session = factory()
    try:
        result = handler(
            parsed,
            actor=envelope.actor.model_dump(),
            _step_up=None,
            session=session,
        )
        return result.model_dump(mode="json")
    finally:
        session.close()
