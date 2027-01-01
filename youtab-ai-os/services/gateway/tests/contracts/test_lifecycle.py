"""Contract tests for conversation lifecycle, sync, tombstone, and recovery.

These tests protect the non-corrupting invariants WP-A-04 owns: sequence-based
lifecycle transitions, deletion that preserves continuity, multi-device
reconciliation without duplication or reordering, cross-tenant/cross-stream
isolation, provider neutrality, and safe expand-migrate-contract ordering.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from app.contracts.events import (
    ChatMessagePayload,
    ContractRef,
    ConversationLifecyclePayload,
    EventStreamKind,
    EventStreamPosition,
    OrderedEventBatch,
    OrderedEventEnvelope,
    TraceContext,
)
from app.contracts.lifecycle import (
    ConversationDescriptor,
    ConversationExtension,
    ConversationState,
    LifecycleAction,
    MigrationPhase,
    SchemaEvolutionPlan,
    SchemaEvolutionStep,
    SyncCursor,
    SyncOutcome,
    Tombstone,
    advance_continuity,
    apply_lifecycle_action,
    open_conversation,
    reconcile_conversation_sync,
    reconcile_sync,
)
from app.contracts.versioning import SemanticVersion, VersionDomain
from pydantic import ValidationError

FORBIDDEN_PHYSICAL_PROPERTIES = {
    "engine",
    "engine_id",
    "hardware",
    "model",
    "model_id",
    "provider",
    "provider_id",
    "quantization",
    "runtime",
    "runtime_id",
    "vendor",
    "vendor_id",
}


def _event(
    sequence: int,
    *,
    tenant_id: str = "tenant-1",
    thread_id: str = "thread-1",
) -> OrderedEventEnvelope:
    """Build one provider-neutral chat-thread event at a fixed sequence."""

    return OrderedEventEnvelope(
        event_id=f"event-{sequence}",
        contract=ContractRef(
            domain=VersionDomain.EVT,
            name="chat-message",
            version=SemanticVersion.parse("1.0.0"),
        ),
        trace=TraceContext(
            trace_id="trace-0000000000000001",
            correlation_id="correlation-1",
            tenant_id=tenant_id,
            actor_id="user-1",
        ),
        occurred_at=datetime(2026, 7, 19, 12, tzinfo=UTC),
        payload=ChatMessagePayload(
            thread_id=thread_id,
            message_id=f"message-{sequence}",
            role="user",
            sequence=sequence,
        ),
        stream=EventStreamPosition(
            kind=EventStreamKind.CHAT_THREAD,
            stream_id=thread_id,
            sequence=sequence,
        ),
    )


def _batch(
    *sequences: int, tenant_id: str = "tenant-1", thread_id: str = "thread-1"
) -> OrderedEventBatch:
    """Build a contiguous single-stream batch for the given sequences."""

    return OrderedEventBatch(
        events=tuple(_event(s, tenant_id=tenant_id, thread_id=thread_id) for s in sequences)
    )


def _lifecycle_event(
    sequence: int,
    *,
    action: str,
    from_state: str,
    to_state: str,
) -> OrderedEventEnvelope:
    """Build one lifecycle event on the same authoritative thread stream."""

    deleting = action == "delete"
    return OrderedEventEnvelope(
        event_id=f"lifecycle-{sequence}",
        contract=ContractRef(
            domain=VersionDomain.EVT,
            name="conversation-lifecycle",
            version=SemanticVersion.parse("1.0.0"),
        ),
        trace=TraceContext(
            trace_id="trace-0000000000000001",
            correlation_id="correlation-1",
            tenant_id="tenant-1",
            actor_id="user-1",
        ),
        occurred_at=datetime(2026, 7, 19, 12, tzinfo=UTC),
        payload=ConversationLifecyclePayload(
            thread_id="thread-1",
            action=action,
            from_state=from_state,
            to_state=to_state,
            sequence=sequence,
            tombstone_id="tombstone-0001" if deleting else None,
            content_erased=deleting,
            deletion_reason="user_request" if deleting else None,
            authorization_ref="user_request:delete-0001" if deleting else None,
        ),
        stream=EventStreamPosition(
            kind=EventStreamKind.CHAT_THREAD,
            stream_id="thread-1",
            sequence=sequence,
        ),
    )


def _cursor(
    sequence: int, *, tenant_id: str = "tenant-1", thread_id: str = "thread-1"
) -> SyncCursor:
    """Build a device sync cursor on the chat-thread stream."""

    return SyncCursor(
        tenant_id=tenant_id,
        position=EventStreamPosition(
            kind=EventStreamKind.CHAT_THREAD,
            stream_id=thread_id,
            sequence=sequence,
        ),
    )


def _evolution_plan() -> SchemaEvolutionPlan:
    """Build a representative expand-migrate-contract plan for one contract."""

    return SchemaEvolutionPlan(
        contract_id="DATA-youtab-chat-thread",
        base_version=1,
        steps=(
            SchemaEvolutionStep(
                phase=MigrationPhase.EXPAND,
                from_version=1,
                to_version=2,
                description="add nullable lifecycle_state column",
                reverse_recovery="drop lifecycle_state column",
            ),
            SchemaEvolutionStep(
                phase=MigrationPhase.MIGRATE,
                from_version=2,
                to_version=3,
                description="backfill lifecycle_state from legacy flags",
                reverse_recovery="clear lifecycle_state backfill",
            ),
            SchemaEvolutionStep(
                phase=MigrationPhase.CONTRACT,
                from_version=3,
                to_version=4,
                description="drop legacy is_archived column",
                reverse_recovery="re-add is_archived column",
            ),
        ),
    )


# ---------------------------------------------------------------------------
# Lifecycle transitions
# ---------------------------------------------------------------------------


def test_open_conversation_starts_active_at_creation_sequence() -> None:
    """A new conversation begins ACTIVE with matching created/last sequence."""

    descriptor = open_conversation(tenant_id="tenant-1", thread_id="thread-1", created_sequence=7)
    assert descriptor.state is ConversationState.ACTIVE
    assert descriptor.created_sequence == descriptor.last_sequence == 7
    assert descriptor.tombstone is None
    assert descriptor.stream_position.sequence == 7


def test_archive_then_unarchive_returns_to_active() -> None:
    """Archiving and unarchiving are legal and advance the ordered spine."""

    descriptor = open_conversation(tenant_id="tenant-1", thread_id="thread-1")
    archived = apply_lifecycle_action(descriptor, LifecycleAction.ARCHIVE, at_sequence=1)
    assert archived.state is ConversationState.ARCHIVED
    active = apply_lifecycle_action(archived, LifecycleAction.UNARCHIVE, at_sequence=2)
    assert active.state is ConversationState.ACTIVE
    assert active.last_sequence == 2


def test_unarchive_from_active_is_illegal() -> None:
    """Unarchiving a conversation that is already ACTIVE fails closed."""

    descriptor = open_conversation(tenant_id="tenant-1", thread_id="thread-1")
    with pytest.raises(ValueError, match="illegal lifecycle transition"):
        apply_lifecycle_action(descriptor, LifecycleAction.UNARCHIVE, at_sequence=1)


def test_re_archive_from_archived_is_illegal() -> None:
    """Archiving a conversation that is already ARCHIVED fails closed."""

    descriptor = open_conversation(tenant_id="tenant-1", thread_id="thread-1")
    archived = apply_lifecycle_action(descriptor, LifecycleAction.ARCHIVE, at_sequence=1)
    with pytest.raises(ValueError, match="illegal lifecycle transition"):
        apply_lifecycle_action(archived, LifecycleAction.ARCHIVE, at_sequence=2)


def test_delete_is_terminal_and_preserves_continuity() -> None:
    """Deletion tombstones the thread and blocks any further activity."""

    descriptor = open_conversation(tenant_id="tenant-1", thread_id="thread-1")
    descriptor = advance_continuity(descriptor, to_sequence=5)
    deleted = apply_lifecycle_action(
        descriptor,
        LifecycleAction.DELETE,
        at_sequence=6,
        authorization_ref="user_request:delete-0001",
        tombstone_id="tombstone-0001",
    )
    assert deleted.state is ConversationState.DELETED
    assert deleted.is_terminal
    assert deleted.tombstone is not None
    assert deleted.tombstone.deleted_at_sequence == 6
    assert deleted.tombstone.content_erased is True
    assert deleted.tombstone.continuity_metadata_retained is True
    # Continuity spine is preserved: the last sequence still reflects history.
    assert deleted.last_sequence == 6
    with pytest.raises(ValueError, match="illegal lifecycle transition"):
        apply_lifecycle_action(deleted, LifecycleAction.ARCHIVE, at_sequence=7)


def test_advance_continuity_rejects_activity_after_deletion() -> None:
    """A tombstoned conversation cannot accept new message continuity."""

    descriptor = open_conversation(tenant_id="tenant-1", thread_id="thread-1")
    deleted = apply_lifecycle_action(
        descriptor,
        LifecycleAction.DELETE,
        at_sequence=1,
        authorization_ref="user_request:delete-0001",
        tombstone_id="tombstone-0001",
    )
    with pytest.raises(ValueError, match="deleted conversation"):
        advance_continuity(deleted, to_sequence=2)


def test_lifecycle_action_must_be_next_contiguous_sequence() -> None:
    """A lifecycle action off the next sequence is rejected to keep ordering."""

    descriptor = open_conversation(tenant_id="tenant-1", thread_id="thread-1", created_sequence=3)
    with pytest.raises(ValueError, match="next contiguous stream sequence"):
        apply_lifecycle_action(descriptor, LifecycleAction.ARCHIVE, at_sequence=9)


def test_advance_continuity_must_move_strictly_forward() -> None:
    """Continuity cannot move sideways or backward by sequence."""

    descriptor = open_conversation(tenant_id="tenant-1", thread_id="thread-1", created_sequence=4)
    with pytest.raises(ValueError, match="strictly forward"):
        advance_continuity(descriptor, to_sequence=4)


# ---------------------------------------------------------------------------
# Descriptor and tombstone invariants
# ---------------------------------------------------------------------------


def test_descriptor_rejects_regressing_last_sequence() -> None:
    """A descriptor whose last sequence precedes creation is invalid."""

    with pytest.raises(ValidationError, match="last_sequence must not precede"):
        ConversationDescriptor(
            tenant_id="tenant-1",
            thread_id="thread-1",
            schema_version=1,
            state=ConversationState.ACTIVE,
            created_sequence=5,
            last_sequence=4,
        )


def test_descriptor_requires_tombstone_to_match_deleted_state() -> None:
    """DELETED state without a tombstone (or vice versa) fails closed."""

    with pytest.raises(ValidationError, match="tombstone presence must agree"):
        ConversationDescriptor(
            tenant_id="tenant-1",
            thread_id="thread-1",
            schema_version=1,
            state=ConversationState.DELETED,
            created_sequence=0,
            last_sequence=1,
        )


def test_tombstone_cannot_disable_content_erasure() -> None:
    """Deletion cannot retain retrievable content behind its tombstone."""

    with pytest.raises(ValidationError):
        Tombstone(
            tombstone_id="tombstone-0001",
            deleted_at_sequence=1,
            reason="user_request",
            authorization_ref="user_request:delete-0001",
            content_erased=False,
        )


def test_governed_deletion_requires_authorization_reference() -> None:
    """Every deletion tombstone must carry explicit human authorization."""

    with pytest.raises(ValidationError, match="authorization_ref"):
        Tombstone(
            tombstone_id="tombstone-0001",
            deleted_at_sequence=1,
            reason="user_request",
        )
    approved = Tombstone(
        tombstone_id="tombstone-0001",
        deleted_at_sequence=1,
        reason="user_request",
        authorization_ref="user_request:delete-0001",
    )
    assert approved.authorization_ref == "user_request:delete-0001"


def test_descriptor_hash_is_deterministic() -> None:
    """Two identical descriptors hash to the same canonical digest."""

    first = open_conversation(tenant_id="tenant-1", thread_id="thread-1", created_sequence=2)
    second = open_conversation(tenant_id="tenant-1", thread_id="thread-1", created_sequence=2)
    assert first.canonical_sha256() == second.canonical_sha256()


# ---------------------------------------------------------------------------
# Multi-device synchronization
# ---------------------------------------------------------------------------


def test_sync_applies_contiguous_batch_and_advances_cursor() -> None:
    """A batch starting exactly after the cursor applies fully and advances it."""

    result = reconcile_sync(_cursor(2), _batch(3, 4, 5))
    assert result.outcome is SyncOutcome.APPLIED
    assert result.applied_count == 3
    assert result.duplicates_skipped == 0
    assert result.new_cursor.position.sequence == 5
    assert result.expected_next_sequence == 6


def test_reconnect_skips_duplicates_without_reordering() -> None:
    """An overlapping replay skips already-seen events and applies the rest."""

    result = reconcile_sync(_cursor(2), _batch(1, 2, 3, 4))
    assert result.outcome is SyncOutcome.APPLIED
    assert result.applied_count == 2
    assert result.duplicates_skipped == 2
    assert result.new_cursor.position.sequence == 4


def test_fully_seen_batch_reports_already_current() -> None:
    """A batch entirely at or below the cursor leaves the cursor unchanged."""

    result = reconcile_sync(_cursor(5), _batch(1, 2, 3))
    assert result.outcome is SyncOutcome.ALREADY_CURRENT
    assert result.applied_count == 0
    assert result.duplicates_skipped == 3
    assert result.new_cursor.position.sequence == 5


def test_gap_detection_does_not_apply_or_reorder() -> None:
    """A batch beyond cursor+1 is reported as a gap and applied to nothing."""

    result = reconcile_sync(_cursor(2), _batch(5, 6))
    assert result.outcome is SyncOutcome.GAP_DETECTED
    assert result.applied_count == 0
    assert result.new_cursor.position.sequence == 2
    assert result.expected_next_sequence == 3


def test_sync_rejects_cross_tenant_batch() -> None:
    """Reconciling another tenant's batch is a cross-object access and fails."""

    with pytest.raises(ValueError, match="tenant does not match"):
        reconcile_sync(_cursor(2), _batch(3, 4, tenant_id="tenant-2"))


def test_sync_rejects_cross_stream_batch() -> None:
    """A batch from a different thread cannot advance this thread's cursor."""

    with pytest.raises(ValueError, match="stream does not match"):
        reconcile_sync(_cursor(2), _batch(3, 4, thread_id="thread-2"))


def test_sync_rejects_mismatched_stream_kind() -> None:
    """A cursor bound to another stream kind cannot consume chat events."""

    agent_cursor = SyncCursor(
        tenant_id="tenant-1",
        position=EventStreamPosition(
            kind=EventStreamKind.AGENT_TASK,
            stream_id="thread-1",
            sequence=2,
        ),
    )
    with pytest.raises(ValueError, match="stream does not match"):
        reconcile_sync(agent_cursor, _batch(3, 4))


def test_stateful_sync_replays_lifecycle_and_tombstone() -> None:
    """A second device derives archive, restore, and delete from ordered events."""

    descriptor = open_conversation(tenant_id="tenant-1", thread_id="thread-1")
    batch = OrderedEventBatch(
        events=(
            _event(1),
            _lifecycle_event(2, action="archive", from_state="active", to_state="archived"),
            _lifecycle_event(3, action="unarchive", from_state="archived", to_state="active"),
            _lifecycle_event(4, action="delete", from_state="active", to_state="deleted"),
        )
    )
    updated, result = reconcile_conversation_sync(descriptor, _cursor(0), batch)
    assert result.outcome is SyncOutcome.APPLIED
    assert updated.state is ConversationState.DELETED
    assert updated.last_sequence == 4
    assert updated.tombstone is not None
    assert updated.tombstone.content_erased is True


# ---------------------------------------------------------------------------
# Agent / Workflow extension points
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind",
    [EventStreamKind.AGENT_TASK, EventStreamKind.WORKFLOW_RUN, EventStreamKind.EFFECT_TICKET],
)
def test_conversation_extension_accepts_delegated_streams(kind: EventStreamKind) -> None:
    """Extensions may point to Agent, Workflow, or effect streams."""

    extension = ConversationExtension(
        tenant_id="tenant-1",
        thread_id="thread-1",
        at_sequence=3,
        target=EventStreamPosition(kind=kind, stream_id="target-1", sequence=0),
    )
    assert extension.target.kind is kind


def test_conversation_extension_rejects_chat_target() -> None:
    """A conversation cannot extend into a chat stream, including itself."""

    with pytest.raises(ValidationError, match="non-chat stream"):
        ConversationExtension(
            tenant_id="tenant-1",
            thread_id="thread-1",
            at_sequence=3,
            target=EventStreamPosition(
                kind=EventStreamKind.CHAT_THREAD,
                stream_id="thread-1",
                sequence=3,
            ),
        )


# ---------------------------------------------------------------------------
# Expand-migrate-contract recovery
# ---------------------------------------------------------------------------


def test_valid_plan_reports_versions_and_reversibility() -> None:
    """A well-formed plan exposes its target and last clean-rollback version."""

    plan = _evolution_plan()
    assert plan.target_version == 4
    assert plan.last_reversible_version == 3


def test_plan_without_contract_is_fully_reversible() -> None:
    """With no contract phase, rollback needs no forward recovery."""

    plan = SchemaEvolutionPlan(
        contract_id="DATA-youtab-chat-thread",
        base_version=1,
        steps=(
            SchemaEvolutionStep(
                phase=MigrationPhase.EXPAND,
                from_version=1,
                to_version=2,
                description="add nullable column",
                reverse_recovery="drop the added column",
            ),
            SchemaEvolutionStep(
                phase=MigrationPhase.MIGRATE,
                from_version=2,
                to_version=3,
                description="backfill the new column",
                reverse_recovery="clear the backfill",
            ),
        ),
    )
    assert plan.last_reversible_version == plan.target_version == 3


def test_expand_migrate_contract_order_is_enforced() -> None:
    """A contract placed before migrate corrupts data and is rejected."""

    with pytest.raises(ValidationError, match="expand-migrate-contract order violated"):
        SchemaEvolutionPlan(
            contract_id="DATA-youtab-chat-thread",
            base_version=1,
            steps=(
                SchemaEvolutionStep(
                    phase=MigrationPhase.CONTRACT,
                    from_version=1,
                    to_version=2,
                    description="drop before migrate",
                    reverse_recovery="re-add dropped column",
                ),
                SchemaEvolutionStep(
                    phase=MigrationPhase.MIGRATE,
                    from_version=2,
                    to_version=3,
                    description="too late to migrate",
                    reverse_recovery="clear",
                ),
            ),
        )


def test_contract_requires_prior_migrate() -> None:
    """A contract phase without any migrate phase fails closed."""

    with pytest.raises(ValidationError, match="requires a preceding migrate"):
        SchemaEvolutionPlan(
            contract_id="DATA-youtab-chat-thread",
            base_version=1,
            steps=(
                SchemaEvolutionStep(
                    phase=MigrationPhase.EXPAND,
                    from_version=1,
                    to_version=2,
                    description="add column",
                    reverse_recovery="drop column",
                ),
                SchemaEvolutionStep(
                    phase=MigrationPhase.CONTRACT,
                    from_version=2,
                    to_version=3,
                    description="drop without migrate",
                    reverse_recovery="re-add",
                ),
            ),
        )


def test_plan_rejects_non_contiguous_versions() -> None:
    """Steps must form one contiguous version chain from the base."""

    with pytest.raises(ValidationError, match="contiguous version chain"):
        SchemaEvolutionPlan(
            contract_id="DATA-youtab-chat-thread",
            base_version=1,
            steps=(
                SchemaEvolutionStep(
                    phase=MigrationPhase.EXPAND,
                    from_version=1,
                    to_version=2,
                    description="add column",
                    reverse_recovery="drop column",
                ),
                SchemaEvolutionStep(
                    phase=MigrationPhase.MIGRATE,
                    from_version=3,
                    to_version=4,
                    description="skips a version",
                    reverse_recovery="clear",
                ),
            ),
        )


def test_step_must_advance_by_exactly_one_version() -> None:
    """A single step cannot jump more than one schema version."""

    with pytest.raises(ValidationError, match="exactly one version"):
        SchemaEvolutionStep(
            phase=MigrationPhase.EXPAND,
            from_version=1,
            to_version=3,
            description="jumps two versions",
            reverse_recovery="undo",
        )


def test_compensating_recovery_restores_pre_plan_shape() -> None:
    """Recovery rolls forward as a valid expand-migrate-contract plan."""

    plan = _evolution_plan()
    recovery = plan.compensating_recovery_plan()
    assert recovery.base_version == plan.target_version == 4
    assert recovery.target_version == 7
    assert [step.phase for step in recovery.steps] == [
        MigrationPhase.EXPAND,
        MigrationPhase.MIGRATE,
        MigrationPhase.CONTRACT,
    ]
    # The recovery re-adds what the original contract dropped (is_archived) first,
    # and drops what the original expand added (lifecycle_state) last, so the
    # pre-plan schema shape is restored without a data-losing reorder.
    assert recovery.steps[0].phase is MigrationPhase.EXPAND
    assert "re-add is_archived column" in recovery.steps[0].description
    assert recovery.steps[-1].phase is MigrationPhase.CONTRACT
    assert "drop lifecycle_state column" in recovery.steps[-1].description


def test_plan_hash_is_deterministic() -> None:
    """Two identical plans hash to the same canonical digest."""

    assert _evolution_plan().canonical_sha256() == _evolution_plan().canonical_sha256()


# ---------------------------------------------------------------------------
# Provider neutrality
# ---------------------------------------------------------------------------


def _schema_property_names(value: object) -> set[str]:
    """Collect declared JSON-schema property names recursively."""

    if isinstance(value, dict):
        found = set(value.get("properties", {}).keys())
        for child in value.values():
            found.update(_schema_property_names(child))
        return found
    if isinstance(value, list):
        found = set()
        for child in value:
            found.update(_schema_property_names(child))
        return found
    return set()


@pytest.mark.parametrize(
    "model",
    [ConversationDescriptor, SyncCursor, ConversationExtension, SchemaEvolutionPlan, Tombstone],
)
def test_public_lifecycle_schema_is_provider_neutral(model: type) -> None:
    """No lifecycle contract may leak a physical execution identity."""

    observed = _schema_property_names(model.model_json_schema())
    assert FORBIDDEN_PHYSICAL_PROPERTIES.isdisjoint(observed)
