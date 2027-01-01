"""Shared Chat, Agent, Workflow, and effect service/event contracts.

The shapes in this module are public Youtab identities.  They intentionally
contain no model, provider, vendor, runtime, hardware, or quantization fields.
Physical execution metadata belongs in governed internal evidence and must not
leak into product or domain contracts.

Human-maintainer note: an ``EffectPayload`` is a request or record, never an
authorization by itself.  Irreversible and critical effects require an explicit
authorization reference and remain subject to the runtime authority gate.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .routing import EffectClass, RiskClass
from .versioning import SemanticVersion, VersionDomain


class ContractRef(BaseModel):
    """Stable versioned reference to a registry-managed contract."""

    # Event consumers must tolerate same-major additive fields. Unknown wire
    # fields are ignored rather than reflected into the governed contract.
    model_config = ConfigDict(frozen=True, extra="ignore")

    domain: VersionDomain
    name: str = Field(min_length=1, max_length=128, pattern=r"^[a-z][a-z0-9.-]+$")
    version: SemanticVersion

    @property
    def contract_id(self) -> str:
        """Return the registry identity used by compatibility checks."""

        return f"{self.domain.value}-{self.name}"


class TraceContext(BaseModel):
    """Tenant-bound correlation fields shared by requests and events."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    trace_id: str = Field(min_length=16, max_length=128)
    correlation_id: str = Field(min_length=1, max_length=128)
    causation_id: str | None = Field(default=None, max_length=128)
    tenant_id: str = Field(min_length=1, max_length=64)
    actor_id: str = Field(min_length=1, max_length=128)


class ServiceStatus(StrEnum):
    """Provider-neutral service outcome."""

    ACCEPTED = "accepted"
    COMPLETED = "completed"
    REJECTED = "rejected"
    FAILED = "failed"


class EventStreamKind(StrEnum):
    """Provider-neutral identity of an ordered Youtab domain stream."""

    CHAT_THREAD = "chat.thread"
    AGENT_TASK = "agent.task"
    WORKFLOW_RUN = "workflow.run"
    EFFECT_TICKET = "effect.ticket"


class EventStreamPosition(BaseModel):
    """Stable cursor used for replay, gap detection, and idempotent recovery."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: EventStreamKind
    stream_id: str = Field(min_length=1, max_length=64)
    sequence: int = Field(ge=0, le=9_223_372_036_854_775_807)


class ChatMessagePayload(BaseModel):
    """Conversation event fields that remain stable across engine replacement."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    kind: Literal["chat.message"] = "chat.message"
    thread_id: str = Field(min_length=1, max_length=64)
    message_id: str = Field(min_length=1, max_length=64)
    role: Literal["user", "assistant", "system"]
    sequence: int = Field(ge=0)
    content_ref: str | None = Field(default=None, max_length=256)
    attachment_refs: tuple[str, ...] = Field(default=())


class ConversationLifecyclePayload(BaseModel):
    """Ordered archive, restore, or erasure event for one chat thread.

    Lifecycle changes occupy the same sequence spine as messages so a device
    cannot observe post-delete activity without first observing the tombstone.
    The payload carries no message content and no provider or runtime identity.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    kind: Literal["chat.lifecycle"] = "chat.lifecycle"
    thread_id: str = Field(min_length=1, max_length=64)
    action: Literal["archive", "unarchive", "delete"]
    from_state: Literal["active", "archived"]
    to_state: Literal["active", "archived", "deleted"]
    sequence: int = Field(ge=0)
    tombstone_id: str | None = Field(default=None, max_length=64)
    content_erased: bool = False
    deletion_reason: (
        Literal["user_request", "account_erasure", "retention_expiry", "migration_recovery"] | None
    ) = None
    authorization_ref: str | None = Field(default=None, max_length=256)

    @model_validator(mode="after")
    def validate_transition_shape(self) -> Self:
        """Reject relabelled actions and deletion without erasure evidence."""

        expected = {
            ("active", "archive"): "archived",
            ("archived", "unarchive"): "active",
            ("active", "delete"): "deleted",
            ("archived", "delete"): "deleted",
        }.get((self.from_state, self.action))
        if expected != self.to_state:
            raise ValueError("invalid conversation lifecycle transition")
        is_delete = self.action == "delete"
        has_delete_proof = (
            self.tombstone_id is not None
            and self.content_erased
            and self.deletion_reason is not None
            and self.authorization_ref is not None
        )
        if is_delete != has_delete_proof:
            raise ValueError("delete requires tombstone and erasure authorization evidence")
        return self


class AgentTaskPayload(BaseModel):
    """Task lifecycle event without binding Agent identity to an engine."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    kind: Literal["agent.task"] = "agent.task"
    task_id: str = Field(min_length=1, max_length=64)
    agent_id: str = Field(min_length=1, max_length=64)
    state: Literal[
        "accepted",
        "running",
        "awaiting_approval",
        "paused",
        "completed",
        "failed",
        "revoked",
    ]
    checkpoint_ref: str | None = Field(default=None, max_length=256)
    result_ref: str | None = Field(default=None, max_length=256)


class WorkflowTransitionPayload(BaseModel):
    """Durable Workflow transition with optimistic sequence ordering."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    kind: Literal["workflow.transition"] = "workflow.transition"
    workflow_id: str = Field(min_length=1, max_length=64)
    run_id: str = Field(min_length=1, max_length=64)
    from_state: str = Field(min_length=1, max_length=64)
    to_state: str = Field(min_length=1, max_length=64)
    transition: str = Field(min_length=1, max_length=64)
    sequence: int = Field(ge=1)
    checkpoint_ref: str | None = Field(default=None, max_length=256)


class EffectPayload(BaseModel):
    """External-effect ticket that cannot self-authorize sensitive work."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    kind: Literal["effect.ticket"] = "effect.ticket"
    effect_id: str = Field(min_length=1, max_length=64)
    effect_kind: str = Field(min_length=1, max_length=128)
    effect_class: EffectClass
    risk: RiskClass
    target_ref: str = Field(min_length=1, max_length=512)
    idempotency_key: str = Field(min_length=16, max_length=128)
    state: Literal[
        "requested",
        "awaiting_approval",
        "authorized",
        "executing",
        "completed",
        "failed",
        "compensated",
        "revoked",
    ]
    authorization_ref: str | None = Field(default=None, max_length=256)
    compensation_ref: str | None = Field(default=None, max_length=256)

    @model_validator(mode="after")
    def require_sensitive_authorization(self) -> Self:
        """Fail closed when a sensitive effect claims an authorized state."""

        sensitive = self.effect_class in {
            EffectClass.IRREVERSIBLE,
            EffectClass.CRITICAL,
        }
        authorization_claimed = self.state in {"authorized", "executing", "completed"}
        if sensitive and authorization_claimed and self.authorization_ref is None:
            raise ValueError("sensitive effect state requires authorization_ref")
        return self


SharedPayload = Annotated[
    ChatMessagePayload
    | ConversationLifecyclePayload
    | AgentTaskPayload
    | WorkflowTransitionPayload
    | EffectPayload,
    Field(discriminator="kind"),
]


def _payload_stream_identity(
    payload: SharedPayload,
) -> tuple[EventStreamKind, str, int | None]:
    """Return the only valid ordered-stream identity for a shared payload."""

    if isinstance(payload, ChatMessagePayload):
        return EventStreamKind.CHAT_THREAD, payload.thread_id, payload.sequence
    if isinstance(payload, ConversationLifecyclePayload):
        return EventStreamKind.CHAT_THREAD, payload.thread_id, payload.sequence
    if isinstance(payload, AgentTaskPayload):
        return EventStreamKind.AGENT_TASK, payload.task_id, None
    if isinstance(payload, WorkflowTransitionPayload):
        return EventStreamKind.WORKFLOW_RUN, payload.run_id, payload.sequence
    if isinstance(payload, EffectPayload):
        return EventStreamKind.EFFECT_TICKET, payload.effect_id, None
    raise TypeError(f"unsupported shared payload: {type(payload).__name__}")


_PAYLOAD_CONTRACTS: dict[str, tuple[VersionDomain, str]] = {
    "chat.message": (VersionDomain.EVT, "chat-message"),
    "chat.lifecycle": (VersionDomain.EVT, "conversation-lifecycle"),
    "agent.task": (VersionDomain.TASK, "agent-task"),
    "workflow.transition": (VersionDomain.WF, "workflow-transition"),
    "effect.ticket": (VersionDomain.TOOL, "effect-ticket"),
}


def _validate_payload_contract(payload: SharedPayload, contract: ContractRef) -> None:
    """Bind each shared payload to its registered identity and reject relabeling."""

    expected_domain, expected_name = _PAYLOAD_CONTRACTS[payload.kind]
    if contract.domain is not expected_domain or contract.name != expected_name:
        raise ValueError(
            f"{payload.kind} requires {expected_domain.value}-{expected_name}; "
            f"got {contract.contract_id}"
        )


def _validate_service_contract(contract: ContractRef) -> None:
    """Pin service wrappers to their API registry identity."""

    if contract.domain is not VersionDomain.API or contract.name != "shared-service-envelope":
        raise ValueError(
            f"service envelope requires API-shared-service-envelope; got {contract.contract_id}"
        )


class EventEnvelope(BaseModel):
    """Immutable event envelope with explicit schema and tenant correlation."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    event_id: str = Field(min_length=1, max_length=128)
    contract: ContractRef
    trace: TraceContext
    occurred_at: datetime
    payload: SharedPayload

    @model_validator(mode="after")
    def validate_contract_binding(self) -> Self:
        """Prevent a valid payload from being mislabeled as another contract."""

        _validate_payload_contract(self.payload, self.contract)
        return self

    def canonical_sha256(self) -> str:
        """Hash canonical semantic content for tamper and rerun evidence."""

        raw = json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


class OrderedEventEnvelope(EventEnvelope):
    """EventEnvelope with a tenant-bound, replay-safe domain-stream position.

    Existing v1 EventEnvelope consumers remain compatible. Producers that need
    persistence ordering, replay, or sync use this additive shape and cannot
    relabel a payload onto another stream or use wall-clock time as ordering.
    """

    stream: EventStreamPosition

    @model_validator(mode="after")
    def validate_stream_binding(self) -> Self:
        """Bind stream kind, identity, and payload sequence fail-closed."""

        if self.occurred_at.tzinfo is None or self.occurred_at.utcoffset() is None:
            raise ValueError("occurred_at must be timezone-aware")

        expected_kind, expected_id, payload_sequence = _payload_stream_identity(self.payload)
        if self.stream.kind is not expected_kind:
            raise ValueError(f"{self.payload.kind} requires stream kind {expected_kind.value}")
        if self.stream.stream_id != expected_id:
            raise ValueError(f"{self.payload.kind} stream_id must match its aggregate identity")
        if payload_sequence is not None and self.stream.sequence != payload_sequence:
            raise ValueError(f"{self.payload.kind} stream sequence must match payload sequence")
        return self

    @property
    def canonical_order_key(self) -> tuple[str, str, str, int, str]:
        """Return the deterministic cross-stream ordering key for evidence."""

        return (
            self.trace.tenant_id,
            self.stream.kind.value,
            self.stream.stream_id,
            self.stream.sequence,
            self.event_id,
        )


class OrderedEventBatch(BaseModel):
    """One contiguous tenant/stream replay batch with tamper-evident identity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    events: tuple[OrderedEventEnvelope, ...] = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def validate_contiguous_single_stream(self) -> Self:
        """Reject tenant mixing, cross-stream batches, replay, and sequence gaps."""

        first = self.events[0]
        expected_identity = (
            first.trace.tenant_id,
            first.stream.kind,
            first.stream.stream_id,
        )
        previous_sequence: int | None = None
        event_ids: set[str] = set()

        for event in self.events:
            identity = (
                event.trace.tenant_id,
                event.stream.kind,
                event.stream.stream_id,
            )
            if identity != expected_identity:
                raise ValueError("ordered batch must contain one tenant and one stream")
            if event.event_id in event_ids:
                raise ValueError("ordered batch contains a duplicate event_id")
            if previous_sequence is not None and event.stream.sequence != previous_sequence + 1:
                raise ValueError("ordered batch contains a sequence gap or replay")
            event_ids.add(event.event_id)
            previous_sequence = event.stream.sequence
        return self

    @property
    def first_sequence(self) -> int:
        """Sequence at which this independently verifiable replay window starts."""

        return self.events[0].stream.sequence

    @property
    def last_sequence(self) -> int:
        """Inclusive sequence at which this replay window ends."""

        return self.events[-1].stream.sequence

    def canonical_sha256(self) -> str:
        """Hash canonical batch content for deterministic Smoke and evidence."""

        raw = json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


class ServiceRequestEnvelope(BaseModel):
    """Versioned service request carrying only governed shared payloads."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str = Field(min_length=1, max_length=128)
    contract: ContractRef
    trace: TraceContext
    payload: SharedPayload
    idempotency_key: str = Field(min_length=16, max_length=128)

    @model_validator(mode="after")
    def validate_contract_binding(self) -> Self:
        """Keep every service request on the single shared API wrapper."""

        _validate_service_contract(self.contract)
        return self


class ServiceError(BaseModel):
    """Safe error shape that never echoes credentials or physical internals."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=512)
    retryable: bool = False
    evidence_ref: str | None = Field(default=None, max_length=256)


class ServiceResponseEnvelope(BaseModel):
    """Unambiguous service result: success payload or safe error, never both."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str = Field(min_length=1, max_length=128)
    contract: ContractRef
    trace: TraceContext
    status: ServiceStatus
    payload: SharedPayload | None = None
    error: ServiceError | None = None

    @model_validator(mode="after")
    def validate_result_union(self) -> Self:
        """Reject ambiguous response states that could become a fake success."""

        successful = self.status in {ServiceStatus.ACCEPTED, ServiceStatus.COMPLETED}
        if successful and (self.payload is None or self.error is not None):
            raise ValueError("successful response requires payload and forbids error")
        if not successful and (self.error is None or self.payload is not None):
            raise ValueError("unsuccessful response requires error and forbids payload")
        _validate_service_contract(self.contract)
        return self


__all__ = [
    "AgentTaskPayload",
    "ChatMessagePayload",
    "ContractRef",
    "ConversationLifecyclePayload",
    "EffectPayload",
    "EventEnvelope",
    "EventStreamKind",
    "EventStreamPosition",
    "OrderedEventBatch",
    "OrderedEventEnvelope",
    "ServiceError",
    "ServiceRequestEnvelope",
    "ServiceResponseEnvelope",
    "ServiceStatus",
    "SharedPayload",
    "TraceContext",
    "WorkflowTransitionPayload",
]
