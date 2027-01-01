"""Provider-neutral conversation lifecycle, sync, tombstone, and schema recovery.

This module implements the P2-S1/WP-A-04 conversation-domain contract on top of
the WP-A-02 ordered-event foundation.  It owns the shapes and pure functions for
conversation lifecycle, multi-device synchronization, non-corrupting deletion
(tombstone) semantics, Agent/Workflow extension points, and expand-migrate-
contract schema recovery.

Boundary and non-goals: the module never mounts an HTTP route, opens a database
connection, applies a migration, selects an engine, or executes an effect.  It
carries no model, provider, vendor, runtime, hardware, or quantization identity.
Ordering is always by explicit stream ``sequence`` — never wall-clock time — so
two devices reconcile the same conversation deterministically.

Human-maintainer note: deletion erases retrievable content while retaining a
minimal tombstone on the ordered sequence spine.  Continuity metadata survives;
message bodies, file references, titles, and physical execution metadata do not.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .events import (
    ChatMessagePayload,
    ConversationLifecyclePayload,
    EventStreamKind,
    EventStreamPosition,
    OrderedEventBatch,
)


def _canonical_sha256(value: object) -> str:
    """Hash canonical JSON so two independent runs prove identical state."""

    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# Conversation lifecycle
# ---------------------------------------------------------------------------


class ConversationState(StrEnum):
    """Provider-neutral lifecycle state of one conversation thread."""

    ACTIVE = "active"
    ARCHIVED = "archived"
    DELETED = "deleted"


class LifecycleAction(StrEnum):
    """Actions that advance a conversation between lifecycle states."""

    ARCHIVE = "archive"
    UNARCHIVE = "unarchive"
    DELETE = "delete"


# The only permitted (state, action) -> next-state edges. Anything absent from
# this table fails closed: a deleted conversation is terminal, an active
# conversation cannot be unarchived, and an archived one cannot be re-archived.
_ALLOWED_TRANSITIONS: dict[tuple[ConversationState, LifecycleAction], ConversationState] = {
    (ConversationState.ACTIVE, LifecycleAction.ARCHIVE): ConversationState.ARCHIVED,
    (ConversationState.ACTIVE, LifecycleAction.DELETE): ConversationState.DELETED,
    (ConversationState.ARCHIVED, LifecycleAction.UNARCHIVE): ConversationState.ACTIVE,
    (ConversationState.ARCHIVED, LifecycleAction.DELETE): ConversationState.DELETED,
}

_DELETION_REASONS = Literal[
    "user_request",
    "account_erasure",
    "retention_expiry",
    "migration_recovery",
]


class Tombstone(BaseModel):
    """Terminal erasure marker that preserves only continuity metadata.

    Message bodies, file references, titles, and model metadata are erased by
    the runtime.  This marker retains only the minimum sequence and authority
    evidence required to tell reconnecting devices that prior content is gone.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tombstone_id: str = Field(min_length=1, max_length=64)
    deleted_at_sequence: int = Field(ge=1)
    reason: _DELETION_REASONS
    content_erased: Literal[True] = True
    continuity_metadata_retained: Literal[True] = True
    authorization_ref: str = Field(min_length=1, max_length=256)

    @model_validator(mode="after")
    def require_erasure_without_history_retention(self) -> Self:
        """Pin content erasure and minimal-metadata retention together."""

        if not self.content_erased or not self.continuity_metadata_retained:
            raise ValueError("tombstone requires erased content and retained continuity metadata")
        return self


class ConversationDescriptor(BaseModel):
    """Immutable snapshot of one conversation's lifecycle and continuity state.

    The descriptor binds a conversation to exactly one tenant and thread and
    tracks the highest observed stream ``sequence``.  It is the unit a device
    persists and reconciles; every field that could drift between devices is
    derived from the ordered stream, not from local time.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str = Field(min_length=1, max_length=64)
    thread_id: str = Field(min_length=1, max_length=64)
    schema_version: int = Field(ge=1)
    state: ConversationState
    created_sequence: int = Field(ge=0)
    last_sequence: int = Field(ge=0)
    tombstone: Tombstone | None = None

    @model_validator(mode="after")
    def validate_continuity_invariants(self) -> Self:
        """Keep sequence monotonicity and delete/tombstone agreement fail-closed."""

        if self.last_sequence < self.created_sequence:
            raise ValueError("last_sequence must not precede created_sequence")
        is_deleted = self.state is ConversationState.DELETED
        if is_deleted != (self.tombstone is not None):
            raise ValueError("DELETED state and tombstone presence must agree")
        if self.tombstone is not None and self.tombstone.deleted_at_sequence != self.last_sequence:
            raise ValueError("tombstone must be anchored at the conversation's last sequence")
        return self

    @property
    def is_terminal(self) -> bool:
        """Return whether the conversation can no longer accept new activity."""

        return self.state is ConversationState.DELETED

    @property
    def stream_position(self) -> EventStreamPosition:
        """Return the ordered-stream cursor a device would resume from."""

        return EventStreamPosition(
            kind=EventStreamKind.CHAT_THREAD,
            stream_id=self.thread_id,
            sequence=self.last_sequence,
        )

    def canonical_sha256(self) -> str:
        """Hash canonical descriptor content for deterministic evidence."""

        return _canonical_sha256(self.model_dump(mode="json"))


def open_conversation(
    *,
    tenant_id: str,
    thread_id: str,
    created_sequence: int = 0,
    schema_version: int = 1,
) -> ConversationDescriptor:
    """Create the initial ACTIVE descriptor for a new conversation thread."""

    return ConversationDescriptor(
        tenant_id=tenant_id,
        thread_id=thread_id,
        schema_version=schema_version,
        state=ConversationState.ACTIVE,
        created_sequence=created_sequence,
        last_sequence=created_sequence,
    )


def advance_continuity(
    descriptor: ConversationDescriptor,
    *,
    to_sequence: int,
) -> ConversationDescriptor:
    """Advance the continuity cursor for new message activity on the thread.

    Appending to a tombstoned conversation is rejected: reviving deleted history
    would corrupt every peer device that already reconciled the deletion.
    """

    if descriptor.is_terminal:
        raise ValueError("cannot advance continuity on a deleted conversation")
    if to_sequence <= descriptor.last_sequence:
        raise ValueError("continuity must advance strictly forward by sequence")
    return descriptor.model_copy(update={"last_sequence": to_sequence})


def apply_lifecycle_action(
    descriptor: ConversationDescriptor,
    action: LifecycleAction,
    *,
    at_sequence: int,
    reason: _DELETION_REASONS = "user_request",
    authorization_ref: str | None = None,
    tombstone_id: str | None = None,
) -> ConversationDescriptor:
    """Apply one lifecycle action as the next ordered event on the stream.

    The action must land at exactly ``last_sequence + 1`` so lifecycle changes
    share the single ordered spine with messages; illegal state transitions and
    out-of-order sequences both fail closed.
    """

    next_state = _ALLOWED_TRANSITIONS.get((descriptor.state, action))
    if next_state is None:
        raise ValueError(
            f"illegal lifecycle transition: {descriptor.state.value} -> {action.value}"
        )
    if at_sequence != descriptor.last_sequence + 1:
        raise ValueError("a lifecycle action must be the next contiguous stream sequence")

    update: dict[str, object] = {"state": next_state, "last_sequence": at_sequence}
    if next_state is ConversationState.DELETED:
        if authorization_ref is None or tombstone_id is None:
            raise ValueError("delete requires authorization_ref and tombstone_id")
        update["tombstone"] = Tombstone(
            tombstone_id=tombstone_id,
            deleted_at_sequence=at_sequence,
            reason=reason,
            authorization_ref=authorization_ref,
        )
    return descriptor.model_copy(update=update)


def reconcile_conversation_sync(
    descriptor: ConversationDescriptor,
    cursor: SyncCursor,
    batch: OrderedEventBatch,
) -> tuple[ConversationDescriptor, SyncReconciliation]:
    """Apply a contiguous message/lifecycle batch to conversation state.

    This is the stateful companion to :func:`reconcile_sync`.  It prevents a
    device from accepting a message after a tombstone and proves that archive,
    restore, and erasure events replay on the same ordered stream as messages.
    """

    if descriptor.tenant_id != cursor.tenant_id:
        raise ValueError("conversation tenant does not match sync cursor")
    if descriptor.thread_id != cursor.position.stream_id:
        raise ValueError("conversation thread does not match sync cursor")
    if descriptor.last_sequence != cursor.position.sequence:
        raise ValueError("descriptor and cursor must start at the same sequence")

    outcome = reconcile_sync(cursor, batch)
    if outcome.outcome is not SyncOutcome.APPLIED:
        return descriptor, outcome

    current = descriptor
    for envelope in batch.events:
        if envelope.stream.sequence <= cursor.position.sequence:
            continue
        payload = envelope.payload
        if isinstance(payload, ChatMessagePayload):
            current = advance_continuity(current, to_sequence=envelope.stream.sequence)
            continue
        if isinstance(payload, ConversationLifecyclePayload):
            current = apply_lifecycle_action(
                current,
                LifecycleAction(payload.action),
                at_sequence=payload.sequence,
                reason=payload.deletion_reason or "user_request",
                authorization_ref=payload.authorization_ref,
                tombstone_id=payload.tombstone_id,
            )
            continue
        raise ValueError("chat stream contains a non-conversation payload")
    return current, outcome


# ---------------------------------------------------------------------------
# Multi-device synchronization
# ---------------------------------------------------------------------------


class SyncCursor(BaseModel):
    """Per-device consumption cursor for one tenant-bound ordered stream."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str = Field(min_length=1, max_length=64)
    position: EventStreamPosition


class SyncOutcome(StrEnum):
    """Deterministic result class of reconciling a cursor against a batch."""

    APPLIED = "applied"
    ALREADY_CURRENT = "already_current"
    GAP_DETECTED = "gap_detected"


class SyncReconciliation(BaseModel):
    """Outcome of a single sequence-based reconciliation, safe to persist."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    outcome: SyncOutcome
    new_cursor: SyncCursor
    applied_count: int = Field(ge=0)
    duplicates_skipped: int = Field(ge=0)
    expected_next_sequence: int = Field(ge=1)


def reconcile_sync(
    cursor: SyncCursor,
    batch: OrderedEventBatch,
) -> SyncReconciliation:
    """Reconcile a device cursor against one contiguous ordered batch.

    Ordering is purely by ``sequence``.  Events at or below the cursor are
    treated as already-seen duplicates (the reconnect case) and skipped; a batch
    that starts beyond ``cursor + 1`` is reported as a gap and applied to nothing
    so the client can fetch the missing window without reordering. A batch from a
    different tenant or stream is a cross-object access and fails closed.
    """

    head = batch.events[0]
    if head.trace.tenant_id != cursor.tenant_id:
        raise ValueError("sync batch tenant does not match the cursor tenant")
    if (
        head.stream.kind is not cursor.position.kind
        or head.stream.stream_id != cursor.position.stream_id
    ):
        raise ValueError("sync batch stream does not match the cursor stream")

    current = cursor.position.sequence
    first = batch.first_sequence
    last = batch.last_sequence

    if last <= current:
        # Everything in the batch was already consumed; the cursor stands.
        return SyncReconciliation(
            outcome=SyncOutcome.ALREADY_CURRENT,
            new_cursor=cursor,
            applied_count=0,
            duplicates_skipped=last - first + 1,
            expected_next_sequence=current + 1,
        )
    if first > current + 1:
        # A hole exists between the cursor and the batch; do not reorder or fill.
        return SyncReconciliation(
            outcome=SyncOutcome.GAP_DETECTED,
            new_cursor=cursor,
            applied_count=0,
            duplicates_skipped=0,
            expected_next_sequence=current + 1,
        )

    duplicates = max(0, current - first + 1)
    applied = last - current
    advanced = cursor.model_copy(
        update={"position": cursor.position.model_copy(update={"sequence": last})}
    )
    return SyncReconciliation(
        outcome=SyncOutcome.APPLIED,
        new_cursor=advanced,
        applied_count=applied,
        duplicates_skipped=duplicates,
        expected_next_sequence=last + 1,
    )


# ---------------------------------------------------------------------------
# Agent / Workflow extension points
# ---------------------------------------------------------------------------


class ConversationExtension(BaseModel):
    """Typed link from a conversation to a delegated Agent or Workflow stream.

    This is a governed seam only.  It names the target ordered stream so a later
    authorized integration can attach delegated execution; it grants no
    authority and starts nothing.  A conversation cannot extend into a chat
    stream (including itself), which keeps delegation and messaging distinct.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str = Field(min_length=1, max_length=64)
    thread_id: str = Field(min_length=1, max_length=64)
    at_sequence: int = Field(ge=0)
    target: EventStreamPosition
    authorization_ref: str | None = Field(default=None, max_length=256)

    @model_validator(mode="after")
    def validate_extension_target(self) -> Self:
        """Reject chat-stream targets so extensions only reach delegated work."""

        if self.target.kind is EventStreamKind.CHAT_THREAD:
            raise ValueError("a conversation extension must target a non-chat stream")
        return self


# ---------------------------------------------------------------------------
# Expand-migrate-contract schema recovery
# ---------------------------------------------------------------------------


class MigrationPhase(StrEnum):
    """The three phases of a non-corrupting online schema evolution."""

    EXPAND = "expand"
    MIGRATE = "migrate"
    CONTRACT = "contract"


_PHASE_RANK: dict[MigrationPhase, int] = {
    MigrationPhase.EXPAND: 0,
    MigrationPhase.MIGRATE: 1,
    MigrationPhase.CONTRACT: 2,
}

# The compensating recovery of an evolution re-adds what a contract removed and
# removes what an expand added, so each phase maps to its structural inverse.
# Migrate remains migrate because the recovery re-backfills in the other
# direction rather than dropping a shape.
_INVERSE_PHASE: dict[MigrationPhase, MigrationPhase] = {
    MigrationPhase.EXPAND: MigrationPhase.CONTRACT,
    MigrationPhase.MIGRATE: MigrationPhase.MIGRATE,
    MigrationPhase.CONTRACT: MigrationPhase.EXPAND,
}


class SchemaEvolutionStep(BaseModel):
    """One version-advancing step in an expand-migrate-contract plan."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    phase: MigrationPhase
    from_version: int = Field(ge=1)
    to_version: int = Field(ge=2)
    description: str = Field(min_length=1, max_length=256)
    reverse_recovery: str = Field(min_length=1, max_length=256)

    @model_validator(mode="after")
    def validate_single_version_advance(self) -> Self:
        """Require each step to advance the schema by exactly one version."""

        if self.to_version != self.from_version + 1:
            raise ValueError("each evolution step must advance the schema by exactly one version")
        return self


class SchemaEvolutionPlan(BaseModel):
    """A non-corrupting online schema evolution over a persisted contract.

    The plan is a pure, ordered description — it applies nothing.  Its validators
    encode the safety property that makes expand-migrate-contract non-corrupting:
    a new shape is added (expand) and populated (migrate) before any old shape is
    removed (contract).  Reordering that sequence is exactly the data-loss bug
    the pattern exists to prevent, so it fails closed here.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Matches the registry identity convention: uppercase version domain, a
    # dash, then a lowercase dotted-or-dashed contract name (e.g. DATA-chat-thread).
    contract_id: str = Field(
        min_length=3, max_length=128, pattern=r"^[A-Z][A-Z0-9]*-[a-z][a-z0-9.-]+$"
    )
    base_version: int = Field(ge=1)
    steps: tuple[SchemaEvolutionStep, ...] = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def validate_non_corrupting_order(self) -> Self:
        """Enforce contiguous versions and strict expand->migrate->contract order."""

        expected = self.base_version
        for step in self.steps:
            if step.from_version != expected:
                raise ValueError("evolution steps must form a contiguous version chain")
            expected = step.to_version

        ranks = [_PHASE_RANK[step.phase] for step in self.steps]
        if ranks != sorted(ranks):
            raise ValueError(
                "expand-migrate-contract order violated: a contract must not precede migrate/expand"
            )
        phases = {step.phase for step in self.steps}
        if MigrationPhase.CONTRACT in phases and MigrationPhase.MIGRATE not in phases:
            raise ValueError("a contract phase requires a preceding migrate phase")
        return self

    @property
    def target_version(self) -> int:
        """Return the schema version reached once the plan completes."""

        return self.steps[-1].to_version

    @property
    def last_reversible_version(self) -> int:
        """Return the highest version rollback can reach without forward recovery.

        Expand and migrate are additive and reverse cleanly; the first contract
        drops a shape, so any version at or past it can only be restored by
        rolling forward with a compensating plan.
        """

        for step in self.steps:
            if step.phase is MigrationPhase.CONTRACT:
                return step.from_version
        return self.target_version

    def compensating_recovery_plan(self) -> SchemaEvolutionPlan:
        """Build the forward-recovery plan that restores the pre-plan schema.

        Rolling backward past an applied contract is impossible, so recovery
        rolls *forward*: it re-expands what was dropped, re-migrates, then
        contracts what the original plan had added. The result is itself a valid
        expand-migrate-contract plan starting at ``target_version``.
        """

        inverted = [
            (
                _INVERSE_PHASE[step.phase],
                f"recover: {step.reverse_recovery}",
                f"re-apply: {step.description}",
            )
            for step in self.steps
        ]
        inverted.sort(key=lambda item: _PHASE_RANK[item[0]])

        recovery_steps: list[SchemaEvolutionStep] = []
        version = self.target_version
        for phase, description, reverse_recovery in inverted:
            recovery_steps.append(
                SchemaEvolutionStep(
                    phase=phase,
                    from_version=version,
                    to_version=version + 1,
                    description=description,
                    reverse_recovery=reverse_recovery,
                )
            )
            version += 1
        return SchemaEvolutionPlan(
            contract_id=self.contract_id,
            base_version=self.target_version,
            steps=tuple(recovery_steps),
        )

    def canonical_sha256(self) -> str:
        """Hash canonical plan content for deterministic Smoke and evidence."""

        return _canonical_sha256(self.model_dump(mode="json"))


__all__ = [
    "ConversationDescriptor",
    "ConversationExtension",
    "ConversationState",
    "LifecycleAction",
    "MigrationPhase",
    "SchemaEvolutionPlan",
    "SchemaEvolutionStep",
    "SyncCursor",
    "SyncOutcome",
    "SyncReconciliation",
    "Tombstone",
    "advance_continuity",
    "apply_lifecycle_action",
    "open_conversation",
    "reconcile_conversation_sync",
    "reconcile_sync",
]
