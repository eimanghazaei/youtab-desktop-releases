"""Typed, immutable authority evidence for governed Memory operations.

The HTTP body never constructs these values. Production routes and trusted
adapters bind them to authenticated server context before the MemoryBus sees
content. The store persists the exact decision beside the resulting row so a
restart cannot erase why a durable write was admitted.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.office.scope import WorkspaceScope

MEMORY_AUTHORITY_POLICY_EPOCH = "wp12-memory-authority-v1"


class MemoryOperation(str, Enum):
    WRITE = "write"
    REFLECT = "reflect"
    DELETE = "delete"


class MemoryPurpose(str, Enum):
    PERSONAL_CONTINUITY = "personal_continuity"
    CONVERSATION_CONTINUITY = "conversation_continuity"
    CALL_CONTINUITY = "call_continuity"
    REFLECTION = "reflection"
    CONSOLIDATION = "consolidation"
    LIFECYCLE = "lifecycle"
    LEGACY_UNRESOLVED = "legacy_unresolved"


class MemoryConsentBasis(str, Enum):
    EXPLICIT_USER_ACTION = "explicit_user_action"
    EXPLICIT_VOICE_MEMORY_GRANT = "explicit_voice_memory_grant"
    AUTHENTICATED_INTERACTION = "authenticated_interaction"
    VERIFIED_CALL_SESSION = "verified_call_session"
    INHERITED_SOURCE_GRANT = "inherited_source_grant"
    GOVERNED_MAINTENANCE = "governed_maintenance"
    LEGACY_UNRESOLVED = "legacy_unresolved"


class MemoryRetentionClass(str, Enum):
    USER_MANAGED = "user_managed"
    STANDARD = "standard"
    SESSION = "session"
    SOURCE_BOUNDED = "source_bounded"
    LEGACY_UNRESOLVED = "legacy_unresolved"


class MemoryWriteAuthority(BaseModel):
    """Server-bound authority snapshot presented to one durable write.

    This is admission input, not durable evidence by itself. ``MemoryStore``
    writes a separate immutable ``MemoryAuthorityDecision`` row in the same
    transaction and links the Memory row to it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str = Field(min_length=1, max_length=128)
    user_id: str | None = Field(default=None, max_length=128)
    agent_id: str | None = Field(default=None, max_length=128)
    operation: MemoryOperation
    purpose: MemoryPurpose
    consent_basis: MemoryConsentBasis
    retention_class: MemoryRetentionClass
    retention_expires_at: datetime | None = None
    source_surface: str = Field(min_length=1, max_length=64)
    grant_reference: str = Field(min_length=1, max_length=192)
    actor_id: str = Field(min_length=1, max_length=128)
    correlation_id: str = Field(min_length=1, max_length=128)
    policy_epoch: str = Field(min_length=1, max_length=128)
    consent_epoch: int = Field(ge=1)
    workspace_id: str | None = Field(default=None, max_length=128)
    membership_id: str | None = Field(default=None, max_length=128)
    membership_generation: int | None = Field(default=None, ge=1)
    workspace_authorization_version: int | None = Field(default=None, ge=1)
    workspace_epoch: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def workspace_evidence_is_all_or_nothing(self) -> "MemoryWriteAuthority":
        workspace_values = (
            self.workspace_id,
            self.membership_id,
            self.membership_generation,
            self.workspace_authorization_version,
            self.workspace_epoch,
        )
        if any(value is not None for value in workspace_values) and not all(
            value is not None for value in workspace_values
        ):
            raise ValueError("workspace authority evidence must be complete")
        return self


class MemoryAuthorityValidationError(ValueError):
    """A server-created authority envelope does not admit the requested effect."""


_WRITE_PURPOSE_BY_SOURCE: dict[str, tuple[MemoryPurpose, MemoryConsentBasis]] = {
    "user_assertion": (
        MemoryPurpose.PERSONAL_CONTINUITY,
        MemoryConsentBasis.EXPLICIT_USER_ACTION,
    ),
    "chat_turn": (
        MemoryPurpose.CONVERSATION_CONTINUITY,
        MemoryConsentBasis.AUTHENTICATED_INTERACTION,
    ),
    "call_segment": (
        MemoryPurpose.CALL_CONTINUITY,
        MemoryConsentBasis.EXPLICIT_VOICE_MEMORY_GRANT,
    ),
    "reflection": (
        MemoryPurpose.REFLECTION,
        MemoryConsentBasis.INHERITED_SOURCE_GRANT,
    ),
    "observation": (
        MemoryPurpose.CONSOLIDATION,
        MemoryConsentBasis.GOVERNED_MAINTENANCE,
    ),
    "system": (
        MemoryPurpose.CONSOLIDATION,
        MemoryConsentBasis.GOVERNED_MAINTENANCE,
    ),
    "tool_result": (
        MemoryPurpose.CONSOLIDATION,
        MemoryConsentBasis.GOVERNED_MAINTENANCE,
    ),
    "agent_plan": (
        MemoryPurpose.CONSOLIDATION,
        MemoryConsentBasis.GOVERNED_MAINTENANCE,
    ),
}


def _validate_scope(scope: Any, authority: MemoryWriteAuthority) -> None:
    """Bind admission evidence to exact tenant and principal coordinates."""

    actual = (scope.tenant_id, scope.user_id, scope.agent_id)
    expected = (authority.tenant_id, authority.user_id, authority.agent_id)
    if actual != expected:
        raise MemoryAuthorityValidationError("Memory authority does not match its exact scope")
    if authority.actor_id not in {authority.user_id, authority.agent_id}:
        raise MemoryAuthorityValidationError("Memory authority actor does not own its scope")
    if authority.policy_epoch != MEMORY_AUTHORITY_POLICY_EPOCH:
        raise MemoryAuthorityValidationError("Memory authority policy epoch is not current")
    workspace = getattr(scope, "workspace", None)
    actual_workspace = (
        (
            workspace.workspace_id,
            workspace.membership_id,
            workspace.membership_generation,
            workspace.authorization_version,
            workspace.workspace_epoch,
        )
        if workspace is not None
        else (None, None, None, None, None)
    )
    expected_workspace = (
        authority.workspace_id,
        authority.membership_id,
        authority.membership_generation,
        authority.workspace_authorization_version,
        authority.workspace_epoch,
    )
    if actual_workspace != expected_workspace:
        raise MemoryAuthorityValidationError("Memory authority does not match workspace scope")
    expires_at = authority.retention_expires_at
    if expires_at is not None:
        if expires_at.tzinfo is None:
            raise MemoryAuthorityValidationError("Memory retention expiry must be timezone-aware")
        if expires_at <= datetime.now(timezone.utc):
            raise MemoryAuthorityValidationError("Memory retention authority has expired")


def validate_write_authority(*, scope: Any, authority: MemoryWriteAuthority, source: str) -> None:
    """Validate a durable write before PII, provider, embedding or DB effects."""

    _validate_scope(scope, authority)
    if authority.operation is not MemoryOperation.WRITE:
        raise MemoryAuthorityValidationError("Memory write requires write authority")
    expected = _WRITE_PURPOSE_BY_SOURCE.get(source)
    if expected is None or (authority.purpose, authority.consent_basis) != expected:
        raise MemoryAuthorityValidationError(
            "Memory source does not match purpose and consent authority"
        )


def validate_reflection_authority(*, scope: Any, authority: MemoryWriteAuthority) -> None:
    """Validate reflection authority at orchestration and storage boundaries."""

    _validate_scope(scope, authority)
    if authority.operation is not MemoryOperation.REFLECT:
        raise MemoryAuthorityValidationError("Reflection requires reflect authority")
    if authority.purpose is not MemoryPurpose.REFLECTION:
        raise MemoryAuthorityValidationError("Reflection authority has the wrong purpose")
    if authority.consent_basis not in {
        MemoryConsentBasis.EXPLICIT_USER_ACTION,
        MemoryConsentBasis.INHERITED_SOURCE_GRANT,
    }:
        raise MemoryAuthorityValidationError("Reflection authority has no valid consent basis")


def validate_delete_authority(*, scope: Any, authority: MemoryWriteAuthority) -> None:
    """Validate explicit lifecycle authority before any erasure effect."""

    _validate_scope(scope, authority)
    if authority.operation is not MemoryOperation.DELETE:
        raise MemoryAuthorityValidationError("Memory erasure requires delete authority")
    if authority.purpose is not MemoryPurpose.LIFECYCLE:
        raise MemoryAuthorityValidationError("Memory erasure authority has the wrong purpose")
    if authority.consent_basis is not MemoryConsentBasis.EXPLICIT_USER_ACTION:
        raise MemoryAuthorityValidationError("Memory erasure requires explicit user action")


def personal_write_authority(
    *,
    tenant_id: str,
    user_id: str | None,
    agent_id: str | None,
    operation: MemoryOperation,
    purpose: MemoryPurpose,
    consent_basis: MemoryConsentBasis,
    retention_class: MemoryRetentionClass,
    source_surface: str,
    correlation_id: str,
    consent_epoch: int = 1,
    retention_expires_at: datetime | None = None,
    grant_reference: str | None = None,
    workspace: WorkspaceScope | None = None,
) -> MemoryWriteAuthority:
    """Construct a personal-domain grant from already authenticated server context."""

    actor_id = user_id or agent_id
    if actor_id is None:
        raise ValueError("personal Memory authority requires an authenticated owner or agent")
    resolved_grant_reference = grant_reference or (
        f"user-action:{correlation_id}"
        if consent_basis is MemoryConsentBasis.EXPLICIT_USER_ACTION
        else f"server-contract:{source_surface}:{consent_basis.value}:v1"
    )
    return MemoryWriteAuthority(
        tenant_id=tenant_id,
        user_id=user_id,
        agent_id=agent_id,
        operation=operation,
        purpose=purpose,
        consent_basis=consent_basis,
        retention_class=retention_class,
        retention_expires_at=retention_expires_at,
        source_surface=source_surface,
        grant_reference=resolved_grant_reference,
        actor_id=actor_id,
        correlation_id=correlation_id,
        policy_epoch=MEMORY_AUTHORITY_POLICY_EPOCH,
        consent_epoch=consent_epoch,
        workspace_id=workspace.workspace_id if workspace is not None else None,
        membership_id=workspace.membership_id if workspace is not None else None,
        membership_generation=(workspace.membership_generation if workspace is not None else None),
        workspace_authorization_version=(
            workspace.authorization_version if workspace is not None else None
        ),
        workspace_epoch=workspace.workspace_epoch if workspace is not None else None,
    )


__all__ = [
    "MemoryConsentBasis",
    "MemoryAuthorityValidationError",
    "MemoryOperation",
    "MemoryPurpose",
    "MemoryRetentionClass",
    "MemoryWriteAuthority",
    "MEMORY_AUTHORITY_POLICY_EPOCH",
    "personal_write_authority",
    "validate_delete_authority",
    "validate_reflection_authority",
    "validate_write_authority",
]
