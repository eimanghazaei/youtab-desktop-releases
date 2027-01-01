"""Public HTTP surface for the memory subsystem.

Mounted under ``/v1/memory`` (additive — the legacy ``/v1/memory/{user_id}``
endpoint remains for backwards compatibility until callers migrate).
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from uuid import uuid4

from app.auth.dependencies import get_current_user
from app.memory.authority import (
    MemoryConsentBasis,
    MemoryOperation,
    MemoryPurpose,
    MemoryRetentionClass,
    personal_write_authority,
)
from app.memory.bus import (
    ReflectionGenerationError,
    ReflectionGrantRenewalRequiredError,
    ReflectionGrantReplayError,
    get_memory_bus,
)
from app.memory.http_authority import require_private_memory_workspace_http
from app.memory.limits import (
    MAX_PUBLIC_REFLECTION_HORIZON_HOURS_PER_GRANT,
    MAX_PUBLIC_REFLECTION_QUESTIONS_PER_GRANT,
    MAX_PUBLIC_REMEMBER_CONTENT_BYTES,
    MAX_PUBLIC_REMEMBER_ENTITIES,
    MAX_PUBLIC_REMEMBER_LABEL_BYTES,
    MAX_PUBLIC_REMEMBER_TAGS,
    RECALL_RATE_LIMIT_PER_PRINCIPAL_PER_MIN,
    REFLECTION_RATE_LIMIT_PER_PRINCIPAL_PER_MIN,
    WRITE_RATE_LIMIT_PER_TENANT_PER_MIN,
)
from app.memory.resource_security import MemoryProviderWorkRefusedError
from app.memory.types import (
    EventSource,
    MemoryEvent,
    MemoryKind,
    MemoryScope,
    RecallContinuation,
    RecallQuery,
    ReflectionContinuation,
    ReflectionScope,
)
from app.memory.workspace_authority import MemoryWorkspaceAuthorityDeniedError
from app.office.enums import WorkspaceCapability
from app.office.scope import WorkspaceScope
from app.security.rate_limit import ScopedRateLimitUnavailable, check_scoped_rate_limit
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

router = APIRouter(prefix="/v1/memory", tags=["memory"])


class PublicRememberRequest(BaseModel):
    """User data accepted by the public durable-Memory write boundary.

    Attribution, scope and persistence policy are intentionally absent. Those
    fields are authority and must be supplied by an authenticated server
    caller, never smuggled through request JSON as extra properties.
    """

    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list, max_length=MAX_PUBLIC_REMEMBER_TAGS)
    entities: list[str] = Field(default_factory=list, max_length=MAX_PUBLIC_REMEMBER_ENTITIES)

    @field_validator("content")
    @classmethod
    def content_must_fit_public_write_budget(cls, value: str) -> str:
        if len(value.encode("utf-8")) > MAX_PUBLIC_REMEMBER_CONTENT_BYTES:
            raise ValueError("content exceeds the configured public Memory write byte budget")
        return value

    @field_validator("tags", "entities")
    @classmethod
    def labels_must_fit_public_write_budget(cls, values: list[str]) -> list[str]:
        normalized: list[str] = []
        for value in values:
            label = value.strip()
            if not label:
                raise ValueError("labels must not be empty")
            if len(label.encode("utf-8")) > MAX_PUBLIC_REMEMBER_LABEL_BYTES:
                raise ValueError("label exceeds the configured public Memory byte budget")
            normalized.append(label)
        return normalized


class PublicReflectRequest(BaseModel):
    """Reflection preferences; identity and agent attribution stay server-owned."""

    model_config = ConfigDict(extra="forbid")

    horizon_hours: int = Field(
        168,
        ge=1,
        le=MAX_PUBLIC_REFLECTION_HORIZON_HOURS_PER_GRANT,
    )
    max_questions: int = Field(
        5,
        ge=1,
        le=MAX_PUBLIC_REFLECTION_QUESTIONS_PER_GRANT,
    )
    continuation: ReflectionContinuation | None = None
    renewable: bool = False
    renew: bool = False


class PublicRecallRequest(BaseModel):
    """Bounded recall preferences; attribution and authority are server-owned."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    kinds: list[MemoryKind] = Field(
        default_factory=lambda: [MemoryKind.EPISODIC, MemoryKind.REFLECTIVE],
        min_length=1,
        max_length=len(MemoryKind),
    )
    limit: int = Field(8, ge=1)
    explain: bool = False
    continuation: RecallContinuation | None = None
    time_window_start: datetime | None = None
    time_window_end: datetime | None = None
    tags_any: list[str] = Field(default_factory=list, max_length=MAX_PUBLIC_REMEMBER_TAGS)
    tags_all: list[str] = Field(default_factory=list, max_length=MAX_PUBLIC_REMEMBER_TAGS)

    @field_validator("query")
    @classmethod
    def query_must_fit_public_memory_budget(cls, value: str) -> str:
        if len(value.encode("utf-8")) > MAX_PUBLIC_REMEMBER_CONTENT_BYTES:
            raise ValueError("query exceeds the configured public Memory byte budget")
        return value

    @field_validator("tags_any", "tags_all")
    @classmethod
    def recall_labels_must_fit_public_memory_budget(cls, values: list[str]) -> list[str]:
        return PublicRememberRequest.labels_must_fit_public_write_budget(values)


def _public_principal_rate_key(user: dict) -> str:
    principal = f'{user["tenant_id"]}\x00{user["user_id"]}'.encode()
    return hashlib.sha256(principal).hexdigest()


def _scope_for(
    user: dict,
    *,
    workspace: WorkspaceScope,
    agent_id: str | None = None,
    run_id: str | None = None,
) -> MemoryScope:
    """Build a MemoryScope from the get_current_user JWT dict."""
    return MemoryScope(
        tenant_id=user["tenant_id"],
        user_id=user["user_id"],
        agent_id=agent_id,
        run_id=run_id,
        workspace=workspace,
    )


def _private_workspace_for(
    user: dict,
    *required: WorkspaceCapability,
) -> WorkspaceScope:
    return require_private_memory_workspace_http(
        principal_user_id=user["user_id"],
        required_capabilities=required,
    )


@router.post("/remember")
async def remember(
    body: PublicRememberRequest,
    user=Depends(get_current_user),
):
    """Write user data under server-owned identity and attribution.

    Example::

        POST /v1/memory/remember
        { "content": "User prefers Persian voice for outbound calls." }
    """
    try:
        rate_granted = check_scoped_rate_limit(
            scope="rate_limit:memory_public_write",
            resource_key=_public_principal_rate_key(user),
            limit=WRITE_RATE_LIMIT_PER_TENANT_PER_MIN,
        )
    except ScopedRateLimitUnavailable as exc:
        raise HTTPException(
            status_code=503,
            detail="memory_write_enforcement_unavailable",
        ) from exc
    if not rate_granted:
        raise HTTPException(status_code=429, detail="memory_write_rate_limit_exceeded")

    workspace = _private_workspace_for(user, WorkspaceCapability.WRITE_CONTENT)
    event = MemoryEvent(
        scope=_scope_for(user, workspace=workspace),
        authority=personal_write_authority(
            tenant_id=user["tenant_id"],
            user_id=user["user_id"],
            agent_id=None,
            operation=MemoryOperation.WRITE,
            purpose=MemoryPurpose.PERSONAL_CONTINUITY,
            consent_basis=MemoryConsentBasis.EXPLICIT_USER_ACTION,
            retention_class=MemoryRetentionClass.USER_MANAGED,
            source_surface="public_memory_api",
            correlation_id=str(uuid4()),
            workspace=workspace,
        ),
        # Public callers provide only untrusted content. Storage class,
        # selective-write inputs and trust metadata are server policy.
        kind=MemoryKind.EPISODIC,
        # An authenticated user calling an explicit remember operation has
        # asserted persistence intent. This server-owned source makes the real
        # selective-write policy durable without exposing force_persist.
        source=EventSource.USER_ASSERTION,
        content=body.content,
        tags=body.tags,
        entities=body.entities,
        importance_hint=None,
        confidence=0.5,
        provenance={
            "surface": "public_memory_api",
            "authority": "authenticated_principal",
            "content_trust": "unverified_user_input",
        },
    )
    try:
        result = await get_memory_bus().remember(event)
    except MemoryWorkspaceAuthorityDeniedError as exc:
        raise HTTPException(status_code=403, detail="memory_workspace_not_available") from exc
    except MemoryProviderWorkRefusedError as exc:
        raise HTTPException(status_code=503, detail="memory_provider_work_refused") from exc
    if result.dropped:
        raise HTTPException(status_code=503, detail="memory_write_not_persisted")
    return result.model_dump()


@router.post("/recall")
async def recall(
    body: PublicRecallRequest,
    user=Depends(get_current_user),
):
    """Retrieve relevant memories using the composite-score algorithm."""
    try:
        rate_granted = check_scoped_rate_limit(
            scope="rate_limit:memory_public_recall",
            resource_key=_public_principal_rate_key(user),
            limit=RECALL_RATE_LIMIT_PER_PRINCIPAL_PER_MIN,
        )
    except ScopedRateLimitUnavailable as exc:
        raise HTTPException(
            status_code=503,
            detail="memory_recall_enforcement_unavailable",
        ) from exc
    if not rate_granted:
        raise HTTPException(status_code=429, detail="memory_recall_rate_limit_exceeded")

    workspace = _private_workspace_for(user, WorkspaceCapability.READ_CONTENT)
    query = RecallQuery(
        scope=_scope_for(user, workspace=workspace),
        query_text=body.query,
        kinds=body.kinds,
        limit=body.limit,
        explain=body.explain,
        time_window_start=body.time_window_start,
        time_window_end=body.time_window_end,
        tags_any=body.tags_any,
        tags_all=body.tags_all,
        continuation=body.continuation,
    )
    try:
        result = await get_memory_bus().recall(query)
    except MemoryWorkspaceAuthorityDeniedError as exc:
        raise HTTPException(status_code=403, detail="memory_workspace_not_available") from exc
    except MemoryProviderWorkRefusedError as exc:
        raise HTTPException(status_code=503, detail="memory_provider_work_refused") from exc
    return result.model_dump()


@router.post("/reflect")
async def reflect(
    body: PublicReflectRequest,
    user=Depends(get_current_user),
):
    """Trigger a reflection cycle for the caller's scope."""
    try:
        rate_granted = check_scoped_rate_limit(
            scope="rate_limit:memory_public_reflect",
            resource_key=_public_principal_rate_key(user),
            limit=REFLECTION_RATE_LIMIT_PER_PRINCIPAL_PER_MIN,
        )
    except ScopedRateLimitUnavailable as exc:
        raise HTTPException(
            status_code=503,
            detail="memory_reflection_enforcement_unavailable",
        ) from exc
    if not rate_granted:
        raise HTTPException(status_code=429, detail="memory_reflection_rate_limit_exceeded")

    workspace = _private_workspace_for(
        user,
        WorkspaceCapability.READ_CONTENT,
        WorkspaceCapability.WRITE_CONTENT,
    )
    cursor = body.continuation
    if body.renew and cursor is None:
        raise HTTPException(status_code=422, detail="memory_reflection_renewal_requires_cursor")
    if cursor is not None and not body.renew:
        if (
            "horizon_hours" in body.model_fields_set
            and body.horizon_hours != cursor.grant_horizon_hours
        ):
            raise HTTPException(
                status_code=422, detail="memory_reflection_grant_parameters_changed"
            )
        if (
            "max_questions" in body.model_fields_set
            and body.max_questions != cursor.grant_max_questions
        ):
            raise HTTPException(
                status_code=422, detail="memory_reflection_grant_parameters_changed"
            )
        horizon_hours = cursor.grant_horizon_hours
        max_questions = cursor.grant_max_questions
    else:
        horizon_hours = body.horizon_hours
        max_questions = body.max_questions
    authorization_id = cursor.authorization_id if cursor is not None else str(uuid4())
    consent_epoch = (
        cursor.authority_consent_epoch + 1
        if cursor is not None and body.renew
        else (cursor.authority_consent_epoch if cursor is not None else 1)
    )
    scope = ReflectionScope(
        scope=_scope_for(user, workspace=workspace),
        authority=personal_write_authority(
            tenant_id=user["tenant_id"],
            user_id=user["user_id"],
            agent_id=None,
            operation=MemoryOperation.REFLECT,
            purpose=MemoryPurpose.REFLECTION,
            consent_basis=MemoryConsentBasis.EXPLICIT_USER_ACTION,
            retention_class=MemoryRetentionClass.SOURCE_BOUNDED,
            source_surface="public_memory_api",
            correlation_id=authorization_id,
            consent_epoch=consent_epoch,
            grant_reference=f"reflection-grant:{authorization_id}",
            workspace=workspace,
        ),
        horizon_hours=horizon_hours,
        max_questions=max_questions,
        continuation=cursor,
        renewable=(cursor.renewable if cursor is not None else body.renewable),
        renew=body.renew,
    )
    try:
        reflection = await get_memory_bus().reflect(scope)
    except MemoryWorkspaceAuthorityDeniedError as exc:
        raise HTTPException(status_code=403, detail="memory_workspace_not_available") from exc
    except ReflectionGenerationError as exc:
        raise HTTPException(status_code=502, detail=exc.error_code) from exc
    except ReflectionGrantRenewalRequiredError as exc:
        raise HTTPException(status_code=409, detail=exc.error_code) from exc
    except ReflectionGrantReplayError as exc:
        raise HTTPException(status_code=409, detail=exc.error_code) from exc
    except MemoryProviderWorkRefusedError as exc:
        raise HTTPException(status_code=503, detail="memory_provider_work_refused") from exc
    return reflection.model_dump()


@router.get("/health")
async def memory_health(_user=Depends(get_current_user)):
    """Authenticated component evidence; provider identities are not public."""
    bus = get_memory_bus()
    return {
        "status": "ok",
        "embedding_provider": bus.embed.name,
        "embedding_dim": bus.embed.dim,
        "is_semantic": bus.embed.is_semantic,
        "importance_provider": bus.importance.name,
        "pii_provider": bus.pii.name,
    }
