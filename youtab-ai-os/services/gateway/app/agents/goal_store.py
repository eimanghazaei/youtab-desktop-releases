"""Transactional coordination for durable, honestly terminal agent goals."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import cast

from app.agents.goal_contracts import GoalContract
from app.agents.goal_db_models import (
    TERMINAL_GOAL_RUN_STATES,
    AgentGoalAttempt,
    AgentGoalCheckpoint,
    AgentGoalEvidence,
    AgentGoalIterationWork,
    AgentGoalQueueItem,
    AgentGoalRun,
)
from app.agents.verification import (
    GoalVerificationStatus,
    VerificationContext,
    VerificationEvidence,
    VerificationReason,
    VerificationResult,
    verify_goal,
)
from app.db.database import SessionLocal
from app.effects.db_models import EffectIntentRow, EffectReceiptRow
from cryptography.fernet import Fernet, InvalidToken
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

SessionFactory = Callable[[], Session]


class GoalStoreRefusalError(RuntimeError):
    """The requested transition would weaken tenancy or terminal truth."""


GoalStoreRefused = GoalStoreRefusalError


@dataclass(frozen=True)
class GoalClaim:
    run_id: str
    attempt_number: int
    lease_owner: str
    lease_token: str
    lease_expires_at: datetime
    version: int
    stage_number: int = 1


@dataclass(frozen=True)
class GoalRunSnapshot:
    run_id: str
    state: str
    attempts_started: int
    iterations_completed: int
    cost_microunits: int
    input_tokens: int
    output_tokens: int
    elapsed_seconds: int
    cancellation_requested: bool
    delegation_issued_at: datetime
    delegation_expires_at: datetime
    delegation_seconds_remaining: int
    authority_epoch: int


@dataclass(frozen=True)
class GoalIterationReservation:
    """Conservative durable charge committed before one fallible invocation."""

    cost_microunits: int
    input_tokens: int
    output_tokens: int
    work_id: str
    effect_idempotency_key: str
    replayed: bool = False


@dataclass(frozen=True)
class GoalContinuationReceipt:
    """Immutable identity/accounting digest for one durable re-enqueue."""

    run_id: str
    attempt_number: int
    stage_number: int
    after_iteration: int
    reason: str
    checkpoint_digest: str


CONTINUATION_REASONS = frozenset(
    {
        "continuation_concurrency_capacity",
        "continuation_iteration_window",
        "continuation_time_window",
        "continuation_worker_recovery",
    }
)


def contract_digest(contract: GoalContract) -> str:
    return hashlib.sha256(contract.model_dump_json().encode()).hexdigest()


def _continuation_payload(
    row: AgentGoalRun,
    *,
    attempt_number: int,
    stage_number: int,
    reason: str,
) -> dict[str, object]:
    return {
        "attempt_number": attempt_number,
        "authority_epoch": int(row.authority_epoch),
        "cost_microunits": int(row.cost_microunits),
        "goal_digest": str(row.goal_digest),
        "idempotency_key": str(row.idempotency_key),
        "input_tokens": int(row.input_tokens),
        "iteration": int(row.iterations_completed),
        "output_tokens": int(row.output_tokens),
        "parent_run_id": str(row.parent_run_id) if row.parent_run_id else None,
        "reason": reason,
        "run_id": str(row.id),
        "stage_number": stage_number,
        "tenant_id": str(row.tenant_id),
        "user_id": str(row.user_id),
    }


def _payload_digest(payload: dict[str, object]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class ContinuationSigningKeyring:
    """Dedicated versioned keys for durable continuation envelopes.

    ``AGENT_CONTINUATION_SIGNING_KEY`` and its positive integer
    ``AGENT_CONTINUATION_SIGNING_KEY_VERSION`` are mandatory in every
    environment, including local and test.  Rotation installs the new current
    pair and retains old versions in ``AGENT_CONTINUATION_VERIFY_KEYS`` as a
    JSON object until every envelope signed by them has drained.  Old keys
    verify/decrypt only; they never sign new work.
    """

    current_version: int
    keys: dict[int, bytes]

    @property
    def current_key(self) -> bytes:
        return self.keys[self.current_version]


def continuation_signing_keyring() -> ContinuationSigningKeyring:
    configured = os.getenv("AGENT_CONTINUATION_SIGNING_KEY", "").strip()
    raw_version = os.getenv("AGENT_CONTINUATION_SIGNING_KEY_VERSION", "").strip()
    if not configured or len(configured.encode()) < 32:
        raise GoalStoreRefused("continuation_signing_key_unavailable")
    if not raw_version.isascii() or not raw_version.isdigit() or int(raw_version) < 1:
        raise GoalStoreRefused("continuation_signing_key_version_invalid")
    current_version = int(raw_version)
    raw_previous = os.getenv("AGENT_CONTINUATION_VERIFY_KEYS", "{}").strip() or "{}"
    try:
        previous = json.loads(raw_previous)
    except json.JSONDecodeError as exc:
        raise GoalStoreRefused("continuation_verify_keyring_invalid") from exc
    if not isinstance(previous, dict):
        raise GoalStoreRefused("continuation_verify_keyring_invalid")
    keys: dict[int, bytes] = {}
    for version_text, key_text in previous.items():
        if (
            not isinstance(version_text, str)
            or not version_text.isascii()
            or not version_text.isdigit()
            or int(version_text) < 1
            or not isinstance(key_text, str)
            or len(key_text.encode()) < 32
        ):
            raise GoalStoreRefused("continuation_verify_keyring_invalid")
        keys[int(version_text)] = key_text.encode()
    current_key = configured.encode()
    if current_version in keys and not hmac.compare_digest(keys[current_version], current_key):
        raise GoalStoreRefused("continuation_signing_key_version_conflict")
    keys[current_version] = current_key
    return ContinuationSigningKeyring(current_version=current_version, keys=keys)


def validate_continuation_signing_config() -> None:
    """Fail startup before the autonomous worker sees an unverifiable queue."""

    continuation_signing_keyring()


def _envelope_payload(item: AgentGoalQueueItem) -> dict[str, object]:
    return {
        "attempt_number": int(item.attempt_number),
        "authority_epoch": int(item.authority_epoch),
        "checkpoint_digest": str(item.checkpoint_digest),
        "checkpoint_evidence_id": str(item.checkpoint_evidence_id),
        "contract_digest": hashlib.sha256(
            json.dumps(item.contract_payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "cost_microunits": int(item.cost_microunits),
        "executor_payload_digest": item.executor_payload_digest,
        "goal_digest": str(item.goal_digest),
        "idempotency_key": str(item.idempotency_key),
        "input_tokens": int(item.input_tokens),
        "iteration_frontier": int(item.iteration_frontier),
        "output_tokens": int(item.output_tokens),
        "parent_run_id": str(item.parent_run_id) if item.parent_run_id else None,
        "previous_envelope_digest": str(item.previous_envelope_digest),
        "queue_id": str(item.id),
        "reason_code": str(item.reason_code),
        "signing_key_version": int(item.signing_key_version),
        "run_id": str(item.run_id),
        "spawn_depth": int(item.spawn_depth),
        "stage_number": int(item.stage_number),
        "tenant_id": str(item.tenant_id),
        "user_id": str(item.user_id),
    }


def _envelope_digest(item: AgentGoalQueueItem) -> str:
    return _payload_digest(_envelope_payload(item))


def _key_for_version(version: int) -> bytes:
    key = continuation_signing_keyring().keys.get(version)
    if key is None:
        raise GoalStoreRefused("continuation_signing_key_version_unavailable")
    return key


def _envelope_signature(digest: str, *, key_version: int) -> str:
    return hmac.new(_key_for_version(key_version), digest.encode(), hashlib.sha256).hexdigest()


def _executor_cipher(*, key_version: int) -> Fernet:
    derived = hashlib.sha256(
        _key_for_version(key_version) + b":agent-continuation-executor-payload:v1"
    ).digest()
    return Fernet(base64.urlsafe_b64encode(derived))


def seal_continuation_executor_payload(
    payload: dict[str, object] | None,
) -> tuple[str | None, str | None, int]:
    keyring = continuation_signing_keyring()
    if payload is None:
        return None, None, keyring.current_version
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return (
        _executor_cipher(key_version=keyring.current_version).encrypt(encoded).decode(),
        hashlib.sha256(encoded).hexdigest(),
        keyring.current_version,
    )


def open_continuation_executor_payload(item: AgentGoalQueueItem) -> dict[str, object] | None:
    if item.executor_payload_ciphertext is None or item.executor_payload_digest is None:
        return None
    try:
        encoded = _executor_cipher(key_version=int(item.signing_key_version)).decrypt(
            item.executor_payload_ciphertext.encode()
        )
    except InvalidToken as exc:
        raise GoalStoreRefused("continuation_executor_payload_signature_invalid") from exc
    if not hmac.compare_digest(hashlib.sha256(encoded).hexdigest(), item.executor_payload_digest):
        raise GoalStoreRefused("continuation_executor_payload_digest_invalid")
    decoded = json.loads(encoded)
    if not isinstance(decoded, dict):
        raise GoalStoreRefused("continuation_executor_payload_shape_invalid")
    return cast(dict[str, object], decoded)


def _validate_continuation_queue_binding(
    db: Session,
    row: AgentGoalRun,
    *,
    worker_id: str,
) -> AgentGoalQueueItem:
    """Revalidate the immutable checkpoint at delivery and admission.

    Both checks are intentional: polling validates what it leases, and this
    admission-time check closes a mutation/race between delivery and run claim.
    """

    item = db.scalar(
        select(AgentGoalQueueItem)
        .where(
            AgentGoalQueueItem.run_id == row.id,
            AgentGoalQueueItem.tenant_id == row.tenant_id,
            AgentGoalQueueItem.user_id == row.user_id,
            AgentGoalQueueItem.state == "leased",
            AgentGoalQueueItem.lease_owner == worker_id,
        )
        .order_by(AgentGoalQueueItem.stage_number.desc())
        .limit(1)
    )
    if item is None:
        raise GoalStoreRefused("continuation_queue_admission_missing")
    evidence = db.scalar(
        select(AgentGoalEvidence).where(
            AgentGoalEvidence.id == item.checkpoint_evidence_id,
            AgentGoalEvidence.run_id == row.id,
            AgentGoalEvidence.tenant_id == row.tenant_id,
            AgentGoalEvidence.user_id == row.user_id,
            AgentGoalEvidence.evidence_kind == "continuation_checkpoint",
        )
    )
    reason = str(item.reason_code)
    # Rebuild the prior checkpoint from the signed queue snapshot, never from
    # mutable run counters.  After an external effect but before checkpoint, a
    # replacement process legitimately sees the next iteration's reservation
    # already charged to the run; that in-flight delta is validated separately.
    payload = {
        "attempt_number": int(item.attempt_number),
        "authority_epoch": int(item.authority_epoch),
        "cost_microunits": int(item.cost_microunits),
        "goal_digest": str(item.goal_digest),
        "idempotency_key": str(item.idempotency_key),
        "input_tokens": int(item.input_tokens),
        "iteration": int(item.iteration_frontier),
        "output_tokens": int(item.output_tokens),
        "parent_run_id": str(item.parent_run_id) if item.parent_run_id else None,
        "reason": reason,
        "run_id": str(item.run_id),
        "stage_number": int(item.stage_number) - 1,
        "tenant_id": str(item.tenant_id),
        "user_id": str(item.user_id),
    }
    digest = _payload_digest(payload)
    in_flight = db.scalar(
        select(AgentGoalIterationWork).where(
            AgentGoalIterationWork.run_id == row.id,
            AgentGoalIterationWork.tenant_id == row.tenant_id,
            AgentGoalIterationWork.user_id == row.user_id,
            AgentGoalIterationWork.iteration_number == int(item.iteration_frontier) + 1,
            AgentGoalIterationWork.attempt_number == item.attempt_number,
            AgentGoalIterationWork.authority_epoch == item.authority_epoch,
            AgentGoalIterationWork.state.in_(("reserved", "observed")),
        )
    )
    counters_match_checkpoint = (
        int(row.cost_microunits) == int(item.cost_microunits)
        and int(row.input_tokens) == int(item.input_tokens)
        and int(row.output_tokens) == int(item.output_tokens)
    )
    counters_match_in_flight = in_flight is not None and (
        int(row.cost_microunits)
        == int(item.cost_microunits) + int(in_flight.reserved_cost_microunits)
        and int(row.input_tokens) == int(item.input_tokens) + int(in_flight.reserved_input_tokens)
        and int(row.output_tokens)
        == int(item.output_tokens) + int(in_flight.reserved_output_tokens)
    )
    previous = (
        db.scalar(
            select(AgentGoalQueueItem).where(
                AgentGoalQueueItem.run_id == row.id,
                AgentGoalQueueItem.stage_number == int(item.stage_number) - 1,
                AgentGoalQueueItem.state == "completed",
            )
        )
        if int(item.stage_number) > 2
        else None
    )
    expected_previous = previous.envelope_digest if previous is not None else "0" * 64
    calculated_envelope = _envelope_digest(item)
    bindings_match = (
        evidence is not None
        and evidence.evidence_digest == digest == item.checkpoint_digest
        and int(item.authority_epoch) == int(row.authority_epoch)
        and item.goal_digest == row.goal_digest
        and item.reason_code == row.blocked_reason_code
        and item.idempotency_key == row.idempotency_key
        and item.parent_run_id == row.parent_run_id
        and int(item.spawn_depth) == int(row.spawn_depth)
        and int(item.iteration_frontier) == int(row.iterations_completed)
        and (counters_match_checkpoint or counters_match_in_flight)
        and int(item.attempt_number) == int(row.attempts_started)
        and item.previous_envelope_digest == expected_previous
        and item.envelope_digest == calculated_envelope
        and hmac.compare_digest(
            item.envelope_signature,
            _envelope_signature(calculated_envelope, key_version=int(item.signing_key_version)),
        )
    )
    if not bindings_match:
        raise GoalStoreRefused("continuation_checkpoint_binding_invalid")
    return cast(AgentGoalQueueItem, item)


def _now() -> datetime:
    return datetime.now(UTC)


def _aware(value: datetime) -> datetime:
    """SQLite test/dev may drop timezone metadata; comparisons stay UTC-safe."""

    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _run_for_update(db: Session, *, run_id: str, tenant_id: str, user_id: str) -> AgentGoalRun:
    row = db.scalar(
        select(AgentGoalRun)
        .where(
            AgentGoalRun.id == run_id,
            AgentGoalRun.tenant_id == tenant_id,
            AgentGoalRun.user_id == user_id,
        )
        .with_for_update()
    )
    if row is None:
        raise GoalStoreRefused("goal_run_not_found")
    return cast(AgentGoalRun, row)


def create_or_get_run(
    contract: GoalContract,
    *,
    idempotency_key: str,
    authority_epoch: int = 1,
    session_factory: SessionFactory = SessionLocal,
) -> tuple[str, bool]:
    """Claim tenant idempotency before execution; mismatched reuse is refused."""

    if not 8 <= len(idempotency_key) <= 128:
        raise GoalStoreRefused("idempotency_key_invalid")
    if authority_epoch < 1:
        raise GoalStoreRefused("delegation_authority_epoch_invalid")
    digest = contract_digest(contract)
    run_id = str(uuid.uuid4())
    now = _now()
    policy = contract.execution_policy
    row = AgentGoalRun(
        id=run_id,
        tenant_id=contract.tenant_id,
        user_id=contract.user_id,
        goal_id=contract.goal_id,
        agent_id=contract.agent_id,
        delegation_lease_id=contract.delegation.lease_id,
        delegation_issued_at=now,
        delegation_expires_at=now + timedelta(seconds=contract.delegation.ttl_seconds),
        authority_epoch=authority_epoch,
        verifier_name=contract.verifier_policy.verifier_id,
        verifier_version=contract.verifier_policy.verifier_version,
        verifier_policy_version=contract.verifier_policy.policy_version,
        idempotency_key=idempotency_key,
        goal_digest=digest,
        state="queued",
        version=1,
        max_attempts=policy.max_retries + 1,
        max_iterations=policy.max_iterations,
        max_elapsed_seconds=policy.max_elapsed_seconds,
        max_cost_microunits=policy.max_cost_microunits,
        max_input_tokens=policy.max_input_tokens,
        max_output_tokens=policy.max_output_tokens,
        created_at=now,
        updated_at=now,
    )
    with session_factory() as db:
        db.add(row)
        try:
            db.commit()
            return run_id, True
        except IntegrityError:
            db.rollback()
            existing = db.scalar(
                select(AgentGoalRun).where(
                    AgentGoalRun.tenant_id == contract.tenant_id,
                    AgentGoalRun.user_id == contract.user_id,
                    AgentGoalRun.idempotency_key == idempotency_key,
                )
            )
            if existing is None:
                replayed_lease = db.scalar(
                    select(AgentGoalRun).where(
                        AgentGoalRun.tenant_id == contract.tenant_id,
                        AgentGoalRun.user_id == contract.user_id,
                        AgentGoalRun.delegation_lease_id == contract.delegation.lease_id,
                    )
                )
                if replayed_lease is not None:
                    raise GoalStoreRefused("delegation_lease_replay_refused") from None
                raise GoalStoreRefused("idempotency_claim_race_unresolved") from None
            if (
                existing.user_id != contract.user_id
                or existing.goal_id != contract.goal_id
                or existing.agent_id != contract.agent_id
                or existing.goal_digest != digest
                or existing.authority_epoch != authority_epoch
            ):
                raise GoalStoreRefused("idempotency_key_reused_for_different_goal") from None
            return str(existing.id), False


def get_run_snapshot(
    *,
    run_id: str,
    tenant_id: str,
    user_id: str,
    session_factory: SessionFactory = SessionLocal,
) -> GoalRunSnapshot:
    with session_factory() as db:
        row = db.scalar(
            select(AgentGoalRun).where(
                AgentGoalRun.id == run_id,
                AgentGoalRun.tenant_id == tenant_id,
                AgentGoalRun.user_id == user_id,
            )
        )
        if row is None:
            raise GoalStoreRefused("goal_run_not_found")
        return GoalRunSnapshot(
            run_id=str(row.id),
            state=str(row.state),
            attempts_started=int(row.attempts_started),
            iterations_completed=int(row.iterations_completed),
            cost_microunits=int(row.cost_microunits),
            input_tokens=int(row.input_tokens),
            output_tokens=int(row.output_tokens),
            elapsed_seconds=max(0, int((_now() - _aware(row.created_at)).total_seconds())),
            cancellation_requested=row.cancel_requested_at is not None,
            delegation_issued_at=_aware(row.delegation_issued_at),
            delegation_expires_at=_aware(row.delegation_expires_at),
            delegation_seconds_remaining=max(
                0, int((_aware(row.delegation_expires_at) - _now()).total_seconds())
            ),
            authority_epoch=int(row.authority_epoch),
        )


def claim_run(
    *,
    run_id: str,
    tenant_id: str,
    user_id: str,
    worker_id: str,
    lease_seconds: int = 30,
    session_factory: SessionFactory = SessionLocal,
) -> GoalClaim:
    if not 5 <= lease_seconds <= 300 or not 3 <= len(worker_id) <= 128:
        raise GoalStoreRefused("lease_request_invalid")
    now = _now()
    with session_factory() as db:
        row = _run_for_update(db, run_id=run_id, tenant_id=tenant_id, user_id=user_id)
        if row.state in TERMINAL_GOAL_RUN_STATES:
            raise GoalStoreRefused("goal_run_terminal")
        if row.cancel_requested_at is not None:
            raise GoalStoreRefused("goal_run_cancel_requested")
        if row.state == "awaiting_approval":
            raise GoalStoreRefused("goal_run_awaiting_approval")
        if (
            row.state == "running"
            and row.lease_expires_at is not None
            and _aware(row.lease_expires_at) > now
        ):
            raise GoalStoreRefused("goal_run_already_leased")
        is_continuation = row.state == "queued" and row.blocked_reason_code in CONTINUATION_REASONS
        queue_item = (
            _validate_continuation_queue_binding(db, row, worker_id=worker_id)
            if is_continuation
            else None
        )
        if not is_continuation and row.attempts_started >= row.max_attempts:
            raise GoalStoreRefused("goal_attempt_budget_exhausted")
        if (now - _aware(row.created_at)).total_seconds() > row.max_elapsed_seconds or now > _aware(
            row.delegation_expires_at
        ):
            row.state = "expired"
            row.failure_code = "delegation_or_goal_deadline_expired"
            row.terminal_at = now
            row.updated_at = now
            row.version += 1
            db.commit()
            raise GoalStoreRefused("goal_time_budget_exhausted")

        attempt = int(row.attempts_started) if is_continuation else int(row.attempts_started) + 1
        if attempt < 1:
            raise GoalStoreRefused("continuation_without_original_attempt")
        continuation_count = sum(
            1
            for _evidence_kind in db.scalars(
                select(AgentGoalEvidence.evidence_kind).where(
                    AgentGoalEvidence.run_id == run_id,
                    AgentGoalEvidence.tenant_id == tenant_id,
                    AgentGoalEvidence.user_id == user_id,
                    AgentGoalEvidence.evidence_kind == "continuation_admission",
                )
            )
        )
        stage_number = (
            int(queue_item.stage_number)
            if queue_item is not None
            else continuation_count + (2 if is_continuation else 1)
        )
        token = uuid.uuid4().hex
        row.state = "running"
        if not is_continuation:
            row.attempts_started = attempt
        row.lease_owner = worker_id
        row.lease_token = token
        row.heartbeat_at = now
        row.lease_expires_at = now + timedelta(seconds=lease_seconds)
        row.blocked_reason_code = None
        row.updated_at = now
        row.version += 1
        if is_continuation:
            admission_digest = hashlib.sha256(
                json.dumps(
                    {
                        "authority_epoch": int(row.authority_epoch),
                        "goal_digest": str(row.goal_digest),
                        "idempotency_key": str(row.idempotency_key),
                        "run_id": str(row.id),
                        "stage_number": stage_number,
                        "attempt_number": attempt,
                        "lease_token_sha256": hashlib.sha256(token.encode()).hexdigest(),
                        "tenant_id": tenant_id,
                        "user_id": user_id,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
            ).hexdigest()
            db.add(
                AgentGoalEvidence(
                    id=str(uuid.uuid4()),
                    run_id=run_id,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    attempt_number=attempt,
                    evidence_kind="continuation_admission",
                    evidence_digest=admission_digest,
                    verifier_name=None,
                    verifier_version=None,
                    policy_version=None,
                    verdict="inconclusive",
                    created_at=now,
                )
            )
        else:
            db.add(
                AgentGoalAttempt(
                    id=str(uuid.uuid4()),
                    run_id=run_id,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    attempt_number=attempt,
                    claim_version=row.version,
                    lease_owner=worker_id,
                    lease_token=token,
                    started_at=now,
                )
            )
        db.commit()
        return GoalClaim(
            run_id,
            attempt,
            worker_id,
            token,
            row.lease_expires_at,
            row.version,
            stage_number,
        )


def _require_lease(row: AgentGoalRun, claim: GoalClaim, now: datetime) -> None:
    if (
        row.state != "running"
        or row.lease_owner != claim.lease_owner
        or row.lease_token != claim.lease_token
        or row.attempts_started != claim.attempt_number
        or row.lease_expires_at is None
        or _aware(row.lease_expires_at) <= now
    ):
        raise GoalStoreRefused("goal_lease_invalid_or_expired")


def heartbeat(
    claim: GoalClaim,
    *,
    tenant_id: str,
    user_id: str,
    lease_seconds: int = 30,
    session_factory: SessionFactory = SessionLocal,
) -> GoalClaim:
    now = _now()
    with session_factory() as db:
        row = _run_for_update(db, run_id=claim.run_id, tenant_id=tenant_id, user_id=user_id)
        _require_lease(row, claim, now)
        row.heartbeat_at = now
        row.lease_expires_at = now + timedelta(seconds=lease_seconds)
        row.updated_at = now
        row.version += 1
        db.commit()
        return GoalClaim(
            claim.run_id,
            claim.attempt_number,
            claim.lease_owner,
            claim.lease_token,
            row.lease_expires_at,
            row.version,
            claim.stage_number,
        )


def enqueue_continuation(
    claim: GoalClaim,
    *,
    contract: GoalContract,
    tenant_id: str,
    user_id: str,
    reason: str,
    executor_payload: dict[str, object] | None = None,
    session_factory: SessionFactory = SessionLocal,
) -> GoalContinuationReceipt:
    """Checkpoint and re-enqueue a non-terminal stage without spending a retry.

    The mutable run row remains the queue projection.  The immutable evidence row
    binds the unresolved obligation to its exact identity, authority epoch,
    idempotency key, accounting counters and completed-iteration frontier.  A
    later claim must match that same run and contract digest before it can resume.
    """

    if reason not in CONTINUATION_REASONS:
        raise GoalStoreRefused("continuation_reason_invalid")
    now = _now()
    with session_factory() as db:
        row = _run_for_update(db, run_id=claim.run_id, tenant_id=tenant_id, user_id=user_id)
        _require_lease(row, claim, now)
        if row.goal_digest != contract_digest(contract):
            raise GoalStoreRefused("continuation_contract_binding_mismatch")
        if row.authority_epoch < 1:
            raise GoalStoreRefused("continuation_authority_epoch_invalid")
        payload = _continuation_payload(
            row,
            attempt_number=claim.attempt_number,
            stage_number=claim.stage_number,
            reason=reason,
        )
        digest = _payload_digest(payload)
        evidence = AgentGoalEvidence(
            id=str(uuid.uuid4()),
            run_id=claim.run_id,
            tenant_id=tenant_id,
            user_id=user_id,
            attempt_number=claim.attempt_number,
            evidence_kind="continuation_checkpoint",
            evidence_digest=digest,
            verifier_name=None,
            verifier_version=None,
            policy_version=None,
            verdict="inconclusive",
            created_at=now,
        )
        db.add(evidence)
        db.flush()
        previous = db.scalar(
            select(AgentGoalQueueItem)
            .where(
                AgentGoalQueueItem.run_id == row.id,
                AgentGoalQueueItem.stage_number == claim.stage_number,
            )
            .limit(1)
        )
        previous_digest = previous.envelope_digest if previous is not None else "0" * 64
        executor_ciphertext, executor_digest, signing_key_version = (
            seal_continuation_executor_payload(executor_payload)
        )
        queue_item = AgentGoalQueueItem(
            id=str(uuid.uuid4()),
            run_id=str(row.id),
            tenant_id=tenant_id,
            user_id=user_id,
            stage_number=claim.stage_number + 1,
            attempt_number=claim.attempt_number,
            checkpoint_evidence_id=str(evidence.id),
            checkpoint_digest=digest,
            reason_code=reason,
            signing_key_version=signing_key_version,
            authority_epoch=int(row.authority_epoch),
            goal_digest=str(row.goal_digest),
            idempotency_key=str(row.idempotency_key),
            parent_run_id=str(row.parent_run_id) if row.parent_run_id else None,
            spawn_depth=int(row.spawn_depth),
            iteration_frontier=int(row.iterations_completed),
            cost_microunits=int(row.cost_microunits),
            input_tokens=int(row.input_tokens),
            output_tokens=int(row.output_tokens),
            contract_payload=contract.model_dump(mode="json"),
            executor_payload_ciphertext=executor_ciphertext,
            executor_payload_digest=executor_digest,
            previous_envelope_digest=previous_digest,
            envelope_digest="0" * 64,
            envelope_signature="0" * 64,
            state="pending",
            delivery_attempts=0,
            available_at=now,
            created_at=now,
            updated_at=now,
        )
        queue_item.envelope_digest = _envelope_digest(queue_item)
        queue_item.envelope_signature = _envelope_signature(
            queue_item.envelope_digest, key_version=signing_key_version
        )
        db.add(queue_item)
        row.state = "queued"
        row.blocked_reason_code = reason
        row.lease_owner = None
        row.lease_token = None
        row.lease_expires_at = None
        row.heartbeat_at = None
        row.updated_at = now
        row.version += 1
        db.commit()
        return GoalContinuationReceipt(
            run_id=str(row.id),
            attempt_number=claim.attempt_number,
            stage_number=claim.stage_number,
            after_iteration=int(row.iterations_completed),
            reason=reason,
            checkpoint_digest=digest,
        )


def checkpoint(
    claim: GoalClaim,
    *,
    tenant_id: str,
    user_id: str,
    checkpoint_kind: str,
    checkpoint_digest: str,
    cost_microunits: int,
    input_tokens: int,
    output_tokens: int,
    session_factory: SessionFactory = SessionLocal,
) -> int:
    if len(checkpoint_digest) != 64 or any(c not in "0123456789abcdef" for c in checkpoint_digest):
        raise GoalStoreRefused("checkpoint_digest_invalid")
    now = _now()
    with session_factory() as db:
        row = _run_for_update(db, run_id=claim.run_id, tenant_id=tenant_id, user_id=user_id)
        _require_lease(row, claim, now)
        iteration = int(row.iterations_completed) + 1
        if iteration > row.max_iterations:
            raise GoalStoreRefused("goal_iteration_budget_exhausted")
        if (
            cost_microunits < row.cost_microunits
            or input_tokens < row.input_tokens
            or output_tokens < row.output_tokens
            or cost_microunits > row.max_cost_microunits
            or input_tokens > row.max_input_tokens
            or output_tokens > row.max_output_tokens
        ):
            raise GoalStoreRefused("goal_resource_counters_invalid")
        work = db.scalar(
            select(AgentGoalIterationWork)
            .where(
                AgentGoalIterationWork.run_id == row.id,
                AgentGoalIterationWork.iteration_number == iteration,
            )
            .with_for_update()
        )
        if (
            work is None
            or work.state != "observed"
            or work.observation_digest != checkpoint_digest
            or int(work.authority_epoch) != int(row.authority_epoch)
        ):
            raise GoalStoreRefused("iteration_observation_not_reconciled")
        db.add(
            AgentGoalCheckpoint(
                id=str(uuid.uuid4()),
                run_id=claim.run_id,
                tenant_id=tenant_id,
                user_id=user_id,
                attempt_number=claim.attempt_number,
                iteration_number=iteration,
                checkpoint_kind=checkpoint_kind,
                checkpoint_digest=checkpoint_digest,
                created_at=now,
            )
        )
        row.iterations_completed = iteration
        row.cost_microunits = cost_microunits
        row.input_tokens = input_tokens
        row.output_tokens = output_tokens
        work.state = "checkpointed"
        work.updated_at = now
        row.updated_at = now
        row.version += 1
        db.commit()
        return iteration


def record_iteration_observation(
    claim: GoalClaim,
    reservation: GoalIterationReservation,
    *,
    tenant_id: str,
    user_id: str,
    observation_digest: str,
    effect_intent_id: str | None = None,
    effect_receipt_id: str | None = None,
    effect_evidence_digest: str | None = None,
    session_factory: SessionFactory = SessionLocal,
) -> None:
    """Bind an observation to its pre-effect reservation and typed receipt."""

    if len(observation_digest) != 64:
        raise GoalStoreRefused("iteration_observation_digest_invalid")
    effect_fields = (effect_intent_id, effect_receipt_id, effect_evidence_digest)
    if any(value is not None for value in effect_fields) and not all(
        value is not None for value in effect_fields
    ):
        raise GoalStoreRefused("iteration_effect_binding_incomplete")
    now = _now()
    with session_factory() as db:
        row = _run_for_update(db, run_id=claim.run_id, tenant_id=tenant_id, user_id=user_id)
        _require_lease(row, claim, now)
        work = db.scalar(
            select(AgentGoalIterationWork)
            .where(
                AgentGoalIterationWork.id == reservation.work_id,
                AgentGoalIterationWork.run_id == row.id,
                AgentGoalIterationWork.iteration_number == int(row.iterations_completed) + 1,
            )
            .with_for_update()
        )
        if (
            work is None
            or work.effect_idempotency_key != reservation.effect_idempotency_key
            or int(work.authority_epoch) != int(row.authority_epoch)
        ):
            raise GoalStoreRefused("iteration_work_binding_invalid")
        if work.state == "observed":
            if (
                work.observation_digest != observation_digest
                or work.effect_intent_id != effect_intent_id
                or work.effect_receipt_id != effect_receipt_id
                or work.effect_evidence_digest != effect_evidence_digest
            ):
                raise GoalStoreRefused("iteration_observation_replay_mismatch")
            return
        if work.state != "reserved":
            raise GoalStoreRefused("iteration_work_not_observable")
        if effect_intent_id is not None:
            intent = db.scalar(
                select(EffectIntentRow).where(
                    EffectIntentRow.id == effect_intent_id,
                    EffectIntentRow.tenant_id == tenant_id,
                    EffectIntentRow.principal_user_id == user_id,
                    EffectIntentRow.agent_goal_run_id == row.id,
                    EffectIntentRow.idempotency_key == reservation.effect_idempotency_key,
                    EffectIntentRow.delegation_authority_epoch == str(row.authority_epoch),
                )
            )
            receipt = db.scalar(
                select(EffectReceiptRow).where(
                    EffectReceiptRow.id == effect_receipt_id,
                    EffectReceiptRow.intent_id == effect_intent_id,
                    EffectReceiptRow.tenant_id == tenant_id,
                    EffectReceiptRow.outcome.in_(("applied", "not_applied")),
                )
            )
            if (
                intent is None
                or receipt is None
                or receipt.evidence_digest != effect_evidence_digest
            ):
                raise GoalStoreRefused("iteration_effect_receipt_not_authoritative")
        work.effect_intent_id = effect_intent_id
        work.effect_receipt_id = effect_receipt_id
        work.effect_evidence_digest = effect_evidence_digest
        work.observation_digest = observation_digest
        work.state = "observed"
        work.updated_at = now
        db.commit()


def reserve_iteration_budget(
    claim: GoalClaim,
    *,
    tenant_id: str,
    user_id: str,
    session_factory: SessionFactory = SessionLocal,
) -> GoalIterationReservation:
    """Charge a bounded invocation envelope before provider/tool work can happen."""

    now = _now()
    with session_factory() as db:
        row = _run_for_update(db, run_id=claim.run_id, tenant_id=tenant_id, user_id=user_id)
        _require_lease(row, claim, now)
        if row.cancel_requested_at is not None:
            raise GoalStoreRefused("goal_run_cancel_requested")
        if (now - _aware(row.created_at)).total_seconds() > row.max_elapsed_seconds or now > _aware(
            row.delegation_expires_at
        ):
            raise GoalStoreRefused("goal_time_budget_exhausted")
        remaining_iterations = int(row.max_iterations) - int(row.iterations_completed)
        if remaining_iterations <= 0:
            raise GoalStoreRefused("goal_iteration_budget_exhausted")
        iteration = int(row.iterations_completed) + 1
        existing = db.scalar(
            select(AgentGoalIterationWork)
            .where(
                AgentGoalIterationWork.run_id == row.id,
                AgentGoalIterationWork.tenant_id == tenant_id,
                AgentGoalIterationWork.user_id == user_id,
                AgentGoalIterationWork.iteration_number == iteration,
            )
            .with_for_update()
        )
        if existing is not None:
            if int(existing.authority_epoch) != int(row.authority_epoch) or existing.state not in {
                "reserved",
                "observed",
            }:
                raise GoalStoreRefused("iteration_reconciliation_binding_invalid")
            return GoalIterationReservation(
                cost_microunits=int(existing.reserved_cost_microunits),
                input_tokens=int(existing.reserved_input_tokens),
                output_tokens=int(existing.reserved_output_tokens),
                work_id=str(existing.id),
                effect_idempotency_key=str(existing.effect_idempotency_key),
                replayed=True,
            )

        def reserve(maximum: int, consumed: int) -> int:
            remaining = max(0, int(maximum) - int(consumed))
            return (remaining + remaining_iterations - 1) // remaining_iterations

        reserved_cost = reserve(row.max_cost_microunits, row.cost_microunits)
        reserved_input = reserve(row.max_input_tokens, row.input_tokens)
        reserved_output = reserve(row.max_output_tokens, row.output_tokens)
        work_id = str(uuid.uuid4())
        effect_key = f"goal:{row.id}:iteration:{iteration}"
        reservation = GoalIterationReservation(
            cost_microunits=reserved_cost,
            input_tokens=reserved_input,
            output_tokens=reserved_output,
            work_id=work_id,
            effect_idempotency_key=effect_key,
        )
        reservation_digest = hashlib.sha256(
            (
                f"{claim.run_id}:{claim.attempt_number}:{row.version}:"
                f"{reservation.cost_microunits}:{reservation.input_tokens}:"
                f"{reservation.output_tokens}"
            ).encode()
        ).hexdigest()
        db.add(
            AgentGoalEvidence(
                id=str(uuid.uuid4()),
                run_id=claim.run_id,
                tenant_id=tenant_id,
                user_id=user_id,
                attempt_number=claim.attempt_number,
                evidence_kind="budget_reservation",
                evidence_digest=reservation_digest,
                verifier_name=None,
                verifier_version=None,
                policy_version=None,
                verdict="inconclusive",
                created_at=now,
            )
        )
        db.add(
            AgentGoalIterationWork(
                id=work_id,
                run_id=str(row.id),
                tenant_id=tenant_id,
                user_id=user_id,
                attempt_number=claim.attempt_number,
                iteration_number=iteration,
                authority_epoch=int(row.authority_epoch),
                state="reserved",
                effect_idempotency_key=effect_key,
                reserved_cost_microunits=reserved_cost,
                reserved_input_tokens=reserved_input,
                reserved_output_tokens=reserved_output,
                created_at=now,
                updated_at=now,
            )
        )
        row.cost_microunits += reservation.cost_microunits
        row.input_tokens += reservation.input_tokens
        row.output_tokens += reservation.output_tokens
        row.updated_at = now
        row.version += 1
        db.commit()
        return reservation


def request_cancel(
    *,
    run_id: str,
    tenant_id: str,
    user_id: str,
    requested_by_user_id: str,
    session_factory: SessionFactory = SessionLocal,
) -> str:
    if requested_by_user_id != user_id:
        raise GoalStoreRefused("cross_user_cancellation_refused")
    now = _now()
    with session_factory() as db:
        row = _run_for_update(db, run_id=run_id, tenant_id=tenant_id, user_id=user_id)
        if row.state in TERMINAL_GOAL_RUN_STATES:
            return str(row.state)
        row.cancel_requested_at = row.cancel_requested_at or now
        row.cancel_requested_by_user_id = user_id
        if row.state != "running":
            row.state = "cancelled"
            row.terminal_at = now
            row.lease_owner = None
            row.lease_token = None
            row.lease_expires_at = None
            row.heartbeat_at = None
        row.updated_at = now
        row.version += 1
        db.commit()
        return str(row.state)


def finish(
    claim: GoalClaim,
    result: VerificationResult,
    *,
    contract: GoalContract,
    evidence: tuple[VerificationEvidence, ...] = (),
    evidence_digest: str,
    tenant_id: str,
    user_id: str,
    session_factory: SessionFactory = SessionLocal,
) -> str:
    """Commit a verifier decision; success and its receipt are one transaction."""

    now = _now()
    if result.status is GoalVerificationStatus.CONTINUE:
        raise GoalStoreRefused("continue_is_not_terminal")
    if (
        result.tenant_id != tenant_id
        or result.user_id != user_id
        or result.run_id != claim.run_id
        or result.goal_id != contract.goal_id
        or result.attempt != claim.attempt_number
        or result.verifier_id != contract.verifier_policy.verifier_id
        or result.verifier_version != contract.verifier_policy.verifier_version
        or result.policy_version != contract.verifier_policy.policy_version
    ):
        raise GoalStoreRefused("verification_result_binding_mismatch")
    if result.status is GoalVerificationStatus.SUCCEEDED and (
        result.reasons != (VerificationReason.VERIFIED,) or not result.evidence_ids
    ):
        raise GoalStoreRefused("verified_success_requires_evidence_receipt")
    if len(evidence_digest) != 64 or any(c not in "0123456789abcdef" for c in evidence_digest):
        raise GoalStoreRefused("verification_digest_invalid")
    with session_factory() as db:
        row = _run_for_update(db, run_id=claim.run_id, tenant_id=tenant_id, user_id=user_id)
        _require_lease(row, claim, now)
        if row.goal_digest != contract_digest(contract):
            raise GoalStoreRefused("verification_contract_binding_mismatch")
        success_can_commit = (
            result.status is GoalVerificationStatus.SUCCEEDED
            and row.cancel_requested_at is None
            and (now - _aware(row.created_at)).total_seconds() <= row.max_elapsed_seconds
            and now <= _aware(row.delegation_expires_at)
        )
        if success_can_commit:
            authoritative = verify_goal(
                contract,
                VerificationContext(
                    run_id=claim.run_id,
                    attempt=claim.attempt_number,
                    evaluated_at=result.verified_at,
                    iterations_used=int(row.iterations_completed),
                    elapsed_seconds=max(0, int((now - _aware(row.created_at)).total_seconds())),
                    cost_microunits=int(row.cost_microunits),
                    input_tokens=int(row.input_tokens),
                    output_tokens=int(row.output_tokens),
                    retries_used=claim.attempt_number - 1,
                    cancellation_requested=row.cancel_requested_at is not None,
                ),
                evidence,
            )
            if (
                authoritative.status is not GoalVerificationStatus.SUCCEEDED
                or authoritative.reasons != result.reasons
                or authoritative.evidence_ids != result.evidence_ids
            ):
                raise GoalStoreRefused("verified_success_reverification_failed")
        effective_status = result.status
        effective_failure_code = (
            result.reasons[0].value
            if result.status is not GoalVerificationStatus.SUCCEEDED
            else None
        )
        if row.cancel_requested_at is not None:
            effective_status = GoalVerificationStatus.CANCELLED
            effective_failure_code = "cancelled"
        elif (
            now - _aware(row.created_at)
        ).total_seconds() > row.max_elapsed_seconds or now > _aware(row.delegation_expires_at):
            effective_status = GoalVerificationStatus.EXPIRED
            effective_failure_code = "time_budget_exhausted"

        verified = effective_status is GoalVerificationStatus.SUCCEEDED
        verdict = "verified" if verified else "rejected"
        for item in evidence:
            db.add(
                AgentGoalEvidence(
                    id=str(uuid.uuid4()),
                    run_id=claim.run_id,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    attempt_number=claim.attempt_number,
                    source_evidence_id=item.evidence_id,
                    evidence_kind="verifier_observation",
                    evidence_digest=hashlib.sha256(item.model_dump_json().encode()).hexdigest(),
                    verifier_name=item.verifier_id,
                    verifier_version=item.verifier_version,
                    policy_version=item.policy_version,
                    verdict=verdict,
                    created_at=now,
                )
            )
        receipt = AgentGoalEvidence(
            id=str(uuid.uuid4()),
            run_id=claim.run_id,
            tenant_id=tenant_id,
            user_id=user_id,
            attempt_number=claim.attempt_number,
            source_evidence_id=None,
            evidence_kind=("verifier_receipt" if verified else "verification_decision"),
            evidence_digest=evidence_digest,
            verifier_name=result.verifier_id,
            verifier_version=result.verifier_version,
            policy_version=result.policy_version,
            verdict=verdict,
            created_at=now,
        )
        db.add(receipt)
        db.flush()
        row.state = effective_status.value
        row.failure_code = effective_failure_code
        row.verified_marker = verified
        row.verifier_receipt_id = receipt.id if row.verified_marker else None
        row.verifier_receipt_digest = evidence_digest if row.verified_marker else None
        row.verified_at = result.verified_at if row.verified_marker else None
        row.terminal_at = now if row.state in TERMINAL_GOAL_RUN_STATES else None
        row.lease_owner = None
        row.lease_token = None
        row.lease_expires_at = None
        row.heartbeat_at = None
        row.updated_at = now
        row.version += 1
        db.commit()
        return str(row.state)


def reap_expired_leases(
    *,
    tenant_id: str,
    user_id: str,
    session_factory: SessionFactory = SessionLocal,
    limit: int = 100,
) -> tuple[str, ...]:
    """Recover one principal's abandoned claims without cross-tenant mutation."""

    if not 1 <= limit <= 1000:
        raise GoalStoreRefused("reaper_limit_invalid")
    now = _now()
    changed: list[str] = []
    with session_factory() as db:
        rows = db.scalars(
            select(AgentGoalRun)
            .where(
                AgentGoalRun.tenant_id == tenant_id,
                AgentGoalRun.user_id == user_id,
                AgentGoalRun.state == "running",
                AgentGoalRun.lease_expires_at <= now,
            )
            .order_by(AgentGoalRun.lease_expires_at)
            .limit(limit)
            .with_for_update(skip_locked=True)
        ).all()
        for row in rows:
            if row.cancel_requested_at is not None:
                row.state = "cancelled"
                row.terminal_at = now
            elif (
                now - _aware(row.created_at)
            ).total_seconds() > row.max_elapsed_seconds or now > _aware(row.delegation_expires_at):
                row.state = "expired"
                row.terminal_at = now
                row.failure_code = "lease_expired_after_deadline"
            elif row.attempts_started >= row.max_attempts:
                row.state = "failed"
                row.terminal_at = now
                row.failure_code = "lease_expired_attempts_exhausted"
            else:
                row.state = "blocked"
                row.blocked_reason_code = "lease_expired_retryable"
            row.lease_owner = None
            row.lease_token = None
            row.lease_expires_at = None
            row.heartbeat_at = None
            row.updated_at = now
            row.version += 1
            changed.append(str(row.id))
        db.commit()
    return tuple(changed)
