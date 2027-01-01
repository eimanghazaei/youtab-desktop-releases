"""Contract tests for shared Chat, Agent, Workflow, and effect envelopes.

These tests protect cross-surface identity, tenant/trace propagation, strict
payload binding, provider neutrality, and the authorization boundary around
sensitive effects.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from app.contracts.events import (
    AgentTaskPayload,
    ChatMessagePayload,
    ContractRef,
    ConversationLifecyclePayload,
    EffectPayload,
    EventEnvelope,
    EventStreamKind,
    EventStreamPosition,
    OrderedEventBatch,
    OrderedEventEnvelope,
    ServiceError,
    ServiceResponseEnvelope,
    ServiceStatus,
    TraceContext,
    WorkflowTransitionPayload,
)
from app.contracts.routing import EffectClass, RiskClass
from app.contracts.versioning import SemanticVersion, VersionDomain
from pydantic import ValidationError


def _trace(*, tenant_id: str = "tenant-1") -> TraceContext:
    """Return a tenant-bound correlation fixture with no physical identity."""

    return TraceContext(
        trace_id="trace-0000000000000001",
        correlation_id="correlation-1",
        tenant_id=tenant_id,
        actor_id="user-1",
    )


def _contract(domain: VersionDomain, name: str) -> ContractRef:
    """Build a strict 1.0.0 contract reference for one shared shape."""

    return ContractRef(
        domain=domain,
        name=name,
        version=SemanticVersion.parse("1.0.0"),
    )


@pytest.mark.parametrize(
    ("payload", "domain", "name"),
    [
        (
            ChatMessagePayload(
                thread_id="thread-1",
                message_id="message-1",
                role="user",
                sequence=1,
            ),
            VersionDomain.EVT,
            "chat-message",
        ),
        (
            ConversationLifecyclePayload(
                thread_id="thread-1",
                action="delete",
                from_state="active",
                to_state="deleted",
                sequence=2,
                tombstone_id="tombstone-1",
                content_erased=True,
                deletion_reason="user_request",
                authorization_ref="user_request:delete-1",
            ),
            VersionDomain.EVT,
            "conversation-lifecycle",
        ),
        (
            AgentTaskPayload(task_id="task-1", agent_id="agent-1", state="running"),
            VersionDomain.TASK,
            "agent-task",
        ),
        (
            WorkflowTransitionPayload(
                workflow_id="workflow-1",
                run_id="run-1",
                from_state="pending",
                to_state="running",
                transition="start",
                sequence=1,
            ),
            VersionDomain.WF,
            "workflow-transition",
        ),
        (
            EffectPayload(
                effect_id="effect-1",
                effect_kind="send-notification",
                effect_class=EffectClass.REVERSIBLE,
                risk=RiskClass.MODERATE,
                target_ref="recipient:1",
                idempotency_key="test-test-test-aa",
                state="requested",
            ),
            VersionDomain.TOOL,
            "effect-ticket",
        ),
    ],
)
def test_event_payload_union_round_trips_without_shape_loss(
    payload: object,
    domain: VersionDomain,
    name: str,
) -> None:
    """All shared event domains survive serialization and discriminated parsing."""

    envelope = EventEnvelope(
        event_id="event-1",
        contract=_contract(domain, name),
        trace=_trace(),
        occurred_at=datetime(2026, 7, 18, tzinfo=UTC),
        payload=payload,
    )
    parsed = EventEnvelope.model_validate_json(envelope.model_dump_json())
    assert type(parsed.payload) is type(payload)
    assert parsed.model_dump(mode="json") == envelope.model_dump(mode="json")


def test_event_consumer_tolerates_same_major_additive_fields() -> None:
    """An older consumer ignores additive envelope and payload fields safely."""

    wire = {
        "event_id": "event-additive",
        "contract": {
            "domain": "EVT",
            "name": "chat-message",
            "version": {"major": 1, "minor": 1, "patch": 0},
            "new_registry_hint": "ignored-by-v1-consumer",
        },
        "trace": {
            "trace_id": "trace-0000000000000001",
            "correlation_id": "correlation-1",
            "tenant_id": "tenant-1",
            "actor_id": "user-1",
            "new_trace_field": "ignored-by-v1-consumer",
        },
        "occurred_at": "2026-07-18T00:00:00Z",
        "payload": {
            "kind": "chat.message",
            "thread_id": "thread-1",
            "message_id": "message-1",
            "role": "user",
            "sequence": 1,
            "new_additive_field": {"safe": True},
        },
        "new_envelope_field": "ignored-by-v1-consumer",
    }
    parsed = EventEnvelope.model_validate(wire)
    assert isinstance(parsed.payload, ChatMessagePayload)
    assert parsed.payload.message_id == "message-1"
    serialized = parsed.model_dump(mode="json")
    assert "new_envelope_field" not in serialized
    assert "new_additive_field" not in serialized["payload"]


def test_event_payload_cannot_be_relabelled_as_another_contract() -> None:
    """Contract ID and discriminated payload kind are one integrity boundary."""

    with pytest.raises(ValidationError, match="requires EVT-chat-message"):
        EventEnvelope(
            event_id="event-mislabeled",
            contract=_contract(VersionDomain.TASK, "agent-task"),
            trace=_trace(),
            occurred_at=datetime(2026, 7, 18, tzinfo=UTC),
            payload=ChatMessagePayload(
                thread_id="thread-1",
                message_id="message-1",
                role="user",
                sequence=1,
            ),
        )


def test_sensitive_effect_cannot_claim_authorized_state_without_reference() -> None:
    """A payload cannot bootstrap its own irreversible authorization."""

    with pytest.raises(ValidationError, match="authorization_ref"):
        EffectPayload(
            effect_id="effect-2",
            effect_kind="infrastructure-change",
            effect_class=EffectClass.IRREVERSIBLE,
            risk=RiskClass.HIGH,
            target_ref="resource:critical",
            idempotency_key="test-test-test-bb",
            state="authorized",
        )


def test_success_and_failure_response_states_are_unambiguous() -> None:
    """A response cannot carry a success payload and an error simultaneously."""

    payload = ChatMessagePayload(
        thread_id="thread-1",
        message_id="message-1",
        role="assistant",
        sequence=2,
    )
    successful = ServiceResponseEnvelope(
        request_id="request-1",
        contract=_contract(VersionDomain.API, "shared-service-envelope"),
        trace=_trace(),
        status=ServiceStatus.COMPLETED,
        payload=payload,
    )
    assert successful.error is None
    with pytest.raises(ValidationError):
        ServiceResponseEnvelope(
            request_id="request-2",
            contract=_contract(VersionDomain.API, "shared-service-envelope"),
            trace=_trace(),
            status=ServiceStatus.COMPLETED,
            payload=payload,
            error=ServiceError(code="unexpected", message="must not coexist"),
        )


def test_event_hash_is_deterministic_and_changes_with_semantic_content() -> None:
    """Evidence hashing detects content drift while ignoring no hidden state."""

    common = {
        "event_id": "event-digest",
        "contract": _contract(VersionDomain.EVT, "chat-message"),
        "trace": _trace(),
        "occurred_at": datetime(2026, 7, 18, tzinfo=UTC),
    }
    first = EventEnvelope(
        **common,
        payload=ChatMessagePayload(
            thread_id="thread-1",
            message_id="message-1",
            role="user",
            sequence=1,
        ),
    )
    same = EventEnvelope.model_validate(first.model_dump())
    changed = EventEnvelope(
        **common,
        payload=ChatMessagePayload(
            thread_id="thread-1",
            message_id="message-2",
            role="user",
            sequence=2,
        ),
    )
    assert first.canonical_sha256() == same.canonical_sha256()
    assert first.canonical_sha256() != changed.canonical_sha256()


def test_public_json_schemas_contain_no_physical_execution_identity() -> None:
    """Provider/runtime replacement must not alter the shared contract surface."""

    schemas = (
        EventEnvelope.model_json_schema(),
        OrderedEventEnvelope.model_json_schema(),
        OrderedEventBatch.model_json_schema(),
        ServiceResponseEnvelope.model_json_schema(),
        EffectPayload.model_json_schema(),
    )
    forbidden_property_names = {
        "provider",
        "provider_id",
        "vendor",
        "vendor_id",
        "engine",
        "engine_id",
        "model",
        "model_id",
        "runtime",
        "runtime_id",
        "hardware",
        "quantization",
    }

    def property_names(value: object) -> set[str]:
        """Walk a JSON schema and collect only field names, not documentation text."""

        if isinstance(value, dict):
            found = set(value.get("properties", {}).keys())
            for child in value.values():
                found.update(property_names(child))
            return found
        if isinstance(value, list):
            found: set[str] = set()
            for child in value:
                found.update(property_names(child))
            return found
        return set()

    observed = set().union(*(property_names(schema) for schema in schemas))
    assert forbidden_property_names.isdisjoint(observed)


def _ordered_chat_event(
    sequence: int,
    *,
    event_id: str | None = None,
    tenant_id: str = "tenant-1",
    thread_id: str = "thread-1",
    occurred_at: datetime | None = None,
) -> OrderedEventEnvelope:
    """Build one fully bound ordered Chat event for replay tests."""

    return OrderedEventEnvelope(
        event_id=event_id or f"event-chat-{sequence}",
        contract=_contract(VersionDomain.EVT, "chat-message"),
        trace=_trace(tenant_id=tenant_id),
        occurred_at=occurred_at or datetime(2026, 7, 19, tzinfo=UTC),
        payload=ChatMessagePayload(
            thread_id=thread_id,
            message_id=f"message-{sequence}",
            role="user" if sequence % 2 == 0 else "assistant",
            sequence=sequence,
        ),
        stream=EventStreamPosition(
            kind=EventStreamKind.CHAT_THREAD,
            stream_id=thread_id,
            sequence=sequence,
        ),
    )


def test_ordered_event_round_trips_with_provider_neutral_stream_position() -> None:
    """The additive ordered envelope preserves the canonical event identity."""

    event = _ordered_chat_event(4)
    parsed = OrderedEventEnvelope.model_validate_json(event.model_dump_json())
    assert parsed == event
    assert parsed.stream.kind is EventStreamKind.CHAT_THREAD
    assert parsed.canonical_order_key == (
        "tenant-1",
        "chat.thread",
        "thread-1",
        4,
        "event-chat-4",
    )


@pytest.mark.parametrize(
    ("stream", "message"),
    [
        (
            EventStreamPosition(
                kind=EventStreamKind.AGENT_TASK,
                stream_id="thread-1",
                sequence=1,
            ),
            "requires stream kind chat.thread",
        ),
        (
            EventStreamPosition(
                kind=EventStreamKind.CHAT_THREAD,
                stream_id="another-thread",
                sequence=1,
            ),
            "stream_id must match",
        ),
        (
            EventStreamPosition(
                kind=EventStreamKind.CHAT_THREAD,
                stream_id="thread-1",
                sequence=9,
            ),
            "stream sequence must match",
        ),
    ],
)
def test_ordered_event_rejects_stream_relabelling(
    stream: EventStreamPosition,
    message: str,
) -> None:
    """Payloads cannot be moved to another aggregate or sequence."""

    with pytest.raises(ValidationError, match=message):
        OrderedEventEnvelope(
            event_id="event-stream-binding",
            contract=_contract(VersionDomain.EVT, "chat-message"),
            trace=_trace(),
            occurred_at=datetime(2026, 7, 19, tzinfo=UTC),
            payload=ChatMessagePayload(
                thread_id="thread-1",
                message_id="message-1",
                role="user",
                sequence=1,
            ),
            stream=stream,
        )


def test_ordered_event_rejects_naive_wall_clock_time() -> None:
    """Replay evidence must carry an unambiguous timezone-aware timestamp."""

    naive_time = datetime(2026, 7, 19, tzinfo=UTC).replace(tzinfo=None)
    with pytest.raises(ValidationError, match="timezone-aware"):
        OrderedEventEnvelope(
            event_id="event-naive-time",
            contract=_contract(VersionDomain.EVT, "chat-message"),
            trace=_trace(),
            occurred_at=naive_time,
            payload=ChatMessagePayload(
                thread_id="thread-1",
                message_id="message-1",
                role="user",
                sequence=1,
            ),
            stream=EventStreamPosition(
                kind=EventStreamKind.CHAT_THREAD,
                stream_id="thread-1",
                sequence=1,
            ),
        )


def test_ordered_batch_accepts_contiguous_replay_and_hashes_deterministically() -> None:
    """A replay window is contiguous and independently tamper-evident."""

    events = tuple(_ordered_chat_event(sequence) for sequence in range(7, 10))
    batch = OrderedEventBatch(events=events)
    parsed = OrderedEventBatch.model_validate_json(batch.model_dump_json())
    assert parsed == batch
    assert batch.first_sequence == 7
    assert batch.last_sequence == 9
    assert batch.canonical_sha256() == parsed.canonical_sha256()


@pytest.mark.parametrize(
    ("events", "message"),
    [
        (
            (
                _ordered_chat_event(1),
                _ordered_chat_event(2, tenant_id="tenant-2"),
            ),
            "one tenant and one stream",
        ),
        (
            (
                _ordered_chat_event(1),
                _ordered_chat_event(2, thread_id="thread-2"),
            ),
            "one tenant and one stream",
        ),
        (
            (
                _ordered_chat_event(1),
                _ordered_chat_event(3),
            ),
            "sequence gap or replay",
        ),
        (
            (
                _ordered_chat_event(1, event_id="event-duplicate"),
                _ordered_chat_event(2, event_id="event-duplicate"),
            ),
            "duplicate event_id",
        ),
    ],
)
def test_ordered_batch_fails_closed_on_tenant_stream_gap_or_replay(
    events: tuple[OrderedEventEnvelope, ...],
    message: str,
) -> None:
    """Corrupt or cross-tenant replay batches never reach a consumer."""

    with pytest.raises(ValidationError, match=message):
        OrderedEventBatch(events=events)


def test_sequence_not_wall_clock_controls_replay_order() -> None:
    """Clock skew cannot reorder persisted events."""

    later = datetime(2026, 7, 19, 12, tzinfo=UTC)
    events = (
        _ordered_chat_event(20, occurred_at=later),
        _ordered_chat_event(21, occurred_at=later - timedelta(hours=2)),
    )
    batch = OrderedEventBatch(events=events)
    assert tuple(event.stream.sequence for event in batch.events) == (20, 21)
