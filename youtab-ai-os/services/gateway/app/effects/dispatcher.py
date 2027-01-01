"""Dormant, fail-closed coordination for external-effect dispatch.

The coordinator deliberately ships without adapters or an authority source.
Callers must inject both.  A dispatch watermark is committed before any adapter
can be called; after that boundary every crash or persistence ambiguity is
recoverable only as ``unknown`` and is never an automatic retry.
"""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal, Protocol, cast

from app.db.database import SessionLocal
from app.effects.contracts import EffectReceipt, effect_receipt_digest
from app.effects.db_models import EffectAttemptRow, EffectIntentRow, EffectReceiptRow
from app.security.effect_kill_switch import (
    EffectKillSwitchRefused,
    require_effect_execution_enabled,
)
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from sqlalchemy import select
from sqlalchemy.orm import Session

Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
SessionFactory = Callable[[], Session]
AdapterKey = tuple[str, str, str, str, str]


class EffectDispatchRefusalError(RuntimeError):
    """A dispatch could not prove every required authority invariant."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


EffectDispatchRefused = EffectDispatchRefusalError


class _StrictContract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class FreshEffectAuthority(_StrictContract):
    """Exact, short-lived authority observation returned inside a DB transaction."""

    tenant_id: str = Field(min_length=3, max_length=64)
    principal_user_id: str = Field(min_length=3, max_length=64)
    actor_kind: Literal["user", "agent", "service"]
    actor_id: str = Field(min_length=3, max_length=128)
    delegation_lease_id: str = Field(min_length=3, max_length=128)
    delegation_epoch: str = Field(min_length=1, max_length=128)
    operation_key: str = Field(min_length=3, max_length=128)
    operation_version: str = Field(min_length=1, max_length=64)
    delegation_authority_epoch: str = Field(min_length=1, max_length=128)
    policy_epoch: str = Field(min_length=1, max_length=128)
    capability: str = Field(min_length=3, max_length=128)
    adapter_id: str = Field(min_length=3, max_length=128)
    adapter_version: str = Field(min_length=1, max_length=64)
    credential_scope_ref: str = Field(min_length=3, max_length=128)
    credential_version: str = Field(min_length=1, max_length=64)
    resource_version: str = Field(min_length=1, max_length=64)
    intent_digest: Digest
    checked_at: datetime
    expires_at: datetime
    source_id: str = Field(min_length=3, max_length=128)
    source_version: str = Field(min_length=1, max_length=64)


class AdapterDispatchObservation(_StrictContract):
    """Provider observation, never an independently verified success."""

    outcome: Literal["applied", "not_applied", "unknown"]
    observation_digest: Digest
    provider_operation_ref_digest: Digest | None = None
    provider_receipt_digest: Digest | None = None


class EffectDispatchResult(_StrictContract):
    intent_id: str
    attempt_id: str
    outcome: Literal["applied", "not_applied", "unknown"]
    receipt_id: str
    externalization_attempted: bool
    independently_verified: Literal[False] = False
    replayed: bool = False
    reason_code: str | None = None


@dataclass(frozen=True)
class EffectIntentView:
    id: str
    tenant_id: str
    principal_user_id: str
    actor_kind: str
    actor_id: str
    agent_id: str | None
    agent_goal_run_id: str | None
    delegation_lease_id: str
    delegation_epoch: str
    operation_key: str
    operation_version: str
    effect_kind: str
    schema_id: str
    schema_version: str
    resource_ref: str
    resource_version: str
    arguments_ref: str
    arguments_digest: str
    delegation_authority_epoch: str
    policy_epoch: str
    capability: str
    adapter_id: str
    adapter_version: str
    credential_scope_ref: str
    credential_version: str
    risk: str
    budget_microunits: int
    preconditions_ref: str
    preconditions_digest: str
    postconditions_ref: str
    postconditions_digest: str
    reversibility: str
    idempotency_key: str
    max_attempts: int
    intent_digest: str
    approval_required: bool
    approval_expires_at: datetime | None


class EffectAuthoritySource(Protocol):
    source_id: str
    source_version: str

    def read_fresh_authority(
        self, db: Session, *, intent: EffectIntentView, checked_at: datetime
    ) -> FreshEffectAuthority: ...


class EffectAdapter(Protocol):
    adapter_id: str
    adapter_version: str

    max_call_seconds: int

    def dispatch(
        self, intent: EffectIntentView, *, deadline: datetime
    ) -> AdapterDispatchObservation: ...


class EffectCallRunner(Protocol):
    """Trusted boundary responsible for enforcing adapter cancellation/deadline."""

    runner_id: str
    runner_version: str

    def require_ready(self, adapter: EffectAdapter) -> None: ...

    def invoke(
        self, adapter: EffectAdapter, intent: EffectIntentView, *, deadline: datetime
    ) -> AdapterDispatchObservation: ...


class RefusingAuthoritySource:
    """Production-safe default: absence of an authority implementation is denial."""

    source_id = "refusing-authority-source"
    source_version = "1.0"

    def read_fresh_authority(self, db, *, intent, checked_at):
        del db, intent, checked_at
        raise EffectDispatchRefused("fresh_effect_authority_source_unavailable")


class RefusingEffectCallRunner:
    """No in-process fallback: production needs an enforcing transport runner."""

    runner_id = "refusing-effect-call-runner"
    runner_version = "1.0"

    def require_ready(self, adapter: EffectAdapter) -> None:
        del adapter
        raise EffectDispatchRefused("effect_call_runner_unavailable")

    def invoke(self, adapter, intent, *, deadline):
        del adapter, intent, deadline
        raise EffectDispatchRefused("effect_call_runner_unavailable")


@dataclass(frozen=True)
class _DispatchClaim:
    attempt_id: str
    lease_token: str
    kill_switch_version: int


def _now() -> datetime:
    return datetime.now(UTC)


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _evidence_digest(*parts: str) -> str:
    body = "\x00".join(parts).encode("utf-8")
    return hashlib.sha256(b"youtab.effect.dispatch.evidence.v1\x00" + body).hexdigest()


def _intent_view(row: EffectIntentRow) -> EffectIntentView:
    return EffectIntentView(
        id=str(row.id),
        tenant_id=str(row.tenant_id),
        principal_user_id=str(row.principal_user_id),
        actor_kind=str(row.actor_kind),
        actor_id=str(row.actor_id),
        agent_id=str(row.agent_id) if row.agent_id is not None else None,
        agent_goal_run_id=(
            str(row.agent_goal_run_id) if row.agent_goal_run_id is not None else None
        ),
        delegation_lease_id=str(row.delegation_lease_id),
        delegation_epoch=str(row.delegation_epoch),
        operation_key=str(row.operation_key),
        operation_version=str(row.operation_version),
        effect_kind=str(row.effect_kind),
        schema_id=str(row.schema_id),
        schema_version=str(row.schema_version),
        resource_ref=str(row.resource_ref),
        resource_version=str(row.resource_version),
        arguments_ref=str(row.arguments_ref),
        arguments_digest=str(row.arguments_digest),
        delegation_authority_epoch=str(row.delegation_authority_epoch),
        policy_epoch=str(row.policy_epoch),
        capability=str(row.capability),
        adapter_id=str(row.adapter_id),
        adapter_version=str(row.adapter_version),
        credential_scope_ref=str(row.credential_scope_ref),
        credential_version=str(row.credential_version),
        risk=str(row.risk),
        budget_microunits=int(row.budget_microunits),
        preconditions_ref=str(row.preconditions_ref),
        preconditions_digest=str(row.preconditions_digest),
        postconditions_ref=str(row.postconditions_ref),
        postconditions_digest=str(row.postconditions_digest),
        reversibility=str(row.reversibility),
        idempotency_key=str(row.idempotency_key),
        max_attempts=int(row.max_attempts),
        intent_digest=str(row.intent_digest),
        approval_required=bool(row.approval_required),
        approval_expires_at=(
            _aware(cast(datetime, row.approval_expires_at))
            if row.approval_expires_at is not None
            else None
        ),
    )


def _require_authority_matches(
    intent: EffectIntentView,
    authority: FreshEffectAuthority,
    *,
    checked_at: datetime,
    required_until: datetime,
    source_id: str,
    source_version: str,
) -> None:
    expected = (
        intent.tenant_id,
        intent.principal_user_id,
        intent.actor_kind,
        intent.actor_id,
        intent.delegation_lease_id,
        intent.delegation_epoch,
        intent.operation_key,
        intent.operation_version,
        intent.delegation_authority_epoch,
        intent.policy_epoch,
        intent.capability,
        intent.adapter_id,
        intent.adapter_version,
        intent.credential_scope_ref,
        intent.credential_version,
        intent.resource_version,
        intent.intent_digest,
    )
    observed = (
        authority.tenant_id,
        authority.principal_user_id,
        authority.actor_kind,
        authority.actor_id,
        authority.delegation_lease_id,
        authority.delegation_epoch,
        authority.operation_key,
        authority.operation_version,
        authority.delegation_authority_epoch,
        authority.policy_epoch,
        authority.capability,
        authority.adapter_id,
        authority.adapter_version,
        authority.credential_scope_ref,
        authority.credential_version,
        authority.resource_version,
        authority.intent_digest,
    )
    if observed != expected:
        raise EffectDispatchRefused("fresh_effect_authority_mismatch")
    if (authority.source_id, authority.source_version) != (source_id, source_version):
        raise EffectDispatchRefused("fresh_effect_authority_source_mismatch")
    authority_checked = _aware(authority.checked_at)
    authority_expires = _aware(authority.expires_at)
    if (
        authority_checked > checked_at
        or checked_at - authority_checked > timedelta(seconds=5)
        or authority_expires <= required_until
    ):
        raise EffectDispatchRefused("fresh_effect_authority_expired_or_future")
    if intent.approval_required and (
        intent.approval_expires_at is None or intent.approval_expires_at <= required_until
    ):
        raise EffectDispatchRefused("bound_effect_approval_expired")


class EffectDispatcher:
    """Coordinates one non-retrying attempt for a pre-admitted durable intent."""

    def __init__(
        self,
        *,
        authority_source: EffectAuthoritySource | None = None,
        adapters: Mapping[AdapterKey, EffectAdapter] | None = None,
        call_runner: EffectCallRunner | None = None,
        session_factory: SessionFactory = SessionLocal,
    ) -> None:
        self._authority_source = authority_source or RefusingAuthoritySource()
        self._adapters = dict(adapters or {})
        self._call_runner = call_runner or RefusingEffectCallRunner()
        self._session_factory = session_factory

    def dispatch(
        self,
        *,
        tenant_id: str,
        intent_id: str,
        worker_id: str,
        lease_seconds: int = 60,
    ) -> EffectDispatchResult:
        if not (3 <= len(tenant_id) <= 64 and 3 <= len(intent_id) <= 64):
            raise EffectDispatchRefused("effect_dispatch_identity_invalid")
        if not 3 <= len(worker_id) <= 128 or not 5 <= lease_seconds <= 300:
            raise EffectDispatchRefused("effect_dispatch_lease_invalid")
        claim = self._claim_and_commit_watermark(
            tenant_id=tenant_id,
            intent_id=intent_id,
            worker_id=worker_id,
            lease_seconds=lease_seconds,
        )
        return self._invoke_after_second_gate(
            tenant_id=tenant_id,
            intent_id=intent_id,
            claim=claim,
        )

    def _adapter_for(self, intent: EffectIntentView) -> EffectAdapter:
        key = (
            intent.effect_kind,
            intent.schema_id,
            intent.schema_version,
            intent.adapter_id,
            intent.adapter_version,
        )
        adapter = self._adapters.get(key)
        if adapter is None:
            raise EffectDispatchRefused("effect_adapter_not_registered")
        if (
            adapter.adapter_id != intent.adapter_id
            or adapter.adapter_version != intent.adapter_version
        ):
            raise EffectDispatchRefused("effect_adapter_identity_mismatch")
        if not 1 <= adapter.max_call_seconds <= 30:
            raise EffectDispatchRefused("effect_adapter_deadline_invalid")
        return adapter

    def _locked_intent(self, db: Session, *, tenant_id: str, intent_id: str) -> EffectIntentRow:
        row = db.scalar(
            select(EffectIntentRow)
            .where(EffectIntentRow.id == intent_id, EffectIntentRow.tenant_id == tenant_id)
            .with_for_update()
        )
        if row is None:
            raise EffectDispatchRefused("effect_intent_not_found")
        return cast(EffectIntentRow, row)

    def _claim_and_commit_watermark(
        self,
        *,
        tenant_id: str,
        intent_id: str,
        worker_id: str,
        lease_seconds: int,
    ) -> _DispatchClaim:
        with self._session_factory() as db:
            row = self._locked_intent(db, tenant_id=tenant_id, intent_id=intent_id)
            intent = _intent_view(row)
            adapter = self._adapter_for(intent)
            self._call_runner.require_ready(adapter)
            existing = db.scalar(
                select(EffectAttemptRow)
                .where(
                    EffectAttemptRow.intent_id == intent_id,
                    EffectAttemptRow.tenant_id == tenant_id,
                    EffectAttemptRow.operation_kind == "forward",
                )
                .order_by(EffectAttemptRow.attempt_number.desc())
                .limit(1)
                .with_for_update()
            )
            if existing is not None:
                raise EffectDispatchRefused("effect_attempt_already_exists_no_blind_retry")
            if adapter.max_call_seconds >= lease_seconds:
                raise EffectDispatchRefused("effect_adapter_deadline_exceeds_lease")
            kill_switch = require_effect_execution_enabled(db)
            now = _now()
            authority = self._authority_source.read_fresh_authority(
                db, intent=intent, checked_at=now
            )
            _require_authority_matches(
                intent,
                authority,
                checked_at=now,
                required_until=now,
                source_id=self._authority_source.source_id,
                source_version=self._authority_source.source_version,
            )
            attempt_id = str(uuid.uuid4())
            lease_token = uuid.uuid4().hex
            # The row is inserted directly at the durable boundary.  If this
            # transaction is absent, no adapter call was possible; if present,
            # recovery must assume the outcome may be unknown.
            db.add(
                EffectAttemptRow(
                    id=attempt_id,
                    intent_id=intent_id,
                    tenant_id=tenant_id,
                    compensation_id=None,
                    operation_kind="forward",
                    attempt_number=1,
                    claim_version=1,
                    state="dispatching",
                    lease_owner=worker_id,
                    lease_token=lease_token,
                    lease_expires_at=now + timedelta(seconds=lease_seconds),
                    heartbeat_at=now,
                    kill_switch_version=kill_switch.version,
                    authority_checked_at=now,
                    dispatch_started_at=now,
                    terminal_receipt_id=None,
                    terminal_receipt_kind=None,
                    terminal_outcome=None,
                    started_at=now,
                    updated_at=now,
                    closed_at=None,
                )
            )
            db.commit()
            return _DispatchClaim(
                attempt_id=attempt_id,
                lease_token=lease_token,
                kill_switch_version=kill_switch.version,
            )

    def _invoke_after_second_gate(
        self, *, tenant_id: str, intent_id: str, claim: _DispatchClaim
    ) -> EffectDispatchResult:
        with self._session_factory() as db:
            row = self._locked_intent(db, tenant_id=tenant_id, intent_id=intent_id)
            intent = _intent_view(row)
            adapter = self._adapter_for(intent)
            self._call_runner.require_ready(adapter)
            attempt = db.scalar(
                select(EffectAttemptRow)
                .where(
                    EffectAttemptRow.id == claim.attempt_id,
                    EffectAttemptRow.intent_id == intent_id,
                    EffectAttemptRow.tenant_id == tenant_id,
                )
                .with_for_update()
            )
            if attempt is None:
                raise EffectDispatchRefused("effect_attempt_not_found_after_watermark")
            if attempt.state != "dispatching" or attempt.lease_token != claim.lease_token:
                raise EffectDispatchRefused("effect_dispatch_claim_stale")
            try:
                second_switch = require_effect_execution_enabled(db)
                checked_at = _now()
                deadline = checked_at + timedelta(seconds=adapter.max_call_seconds)
                if _aware(cast(datetime, attempt.lease_expires_at)) <= deadline:
                    raise EffectDispatchRefused("effect_dispatch_claim_stale")
                if second_switch.version != claim.kill_switch_version:
                    raise EffectDispatchRefused("kill_switch_version_changed_before_dispatch")
                authority = self._authority_source.read_fresh_authority(
                    db, intent=intent, checked_at=checked_at
                )
                _require_authority_matches(
                    intent,
                    authority,
                    checked_at=checked_at,
                    required_until=deadline,
                    source_id=self._authority_source.source_id,
                    source_version=self._authority_source.source_version,
                )
            except EffectKillSwitchRefused as exc:
                if exc.reason == "kill_switch_state_unavailable":
                    db.rollback()
                    raise
                return self._close_without_externalization(db, attempt, intent, reason=exc.reason)
            except EffectDispatchRefused as exc:
                return self._close_without_externalization(db, attempt, intent, reason=exc.reason)

            try:
                observation = self._call_runner.invoke(adapter, intent, deadline=deadline)
            except BaseException:  # signals remain non-success after best-effort unknown evidence
                try:
                    self._record_unknown(
                        db, attempt, intent, reason="adapter_raised_after_watermark"
                    )
                    db.commit()
                except BaseException:
                    db.rollback()
                raise

            finished_at = _now()
            if (
                finished_at > deadline
                or _aware(cast(datetime, attempt.lease_expires_at)) <= finished_at
            ):
                receipt_id = self._record_unknown(
                    db, attempt, intent, reason="adapter_returned_after_deadline"
                )
                db.commit()
                return EffectDispatchResult(
                    intent_id=intent.id,
                    attempt_id=str(attempt.id),
                    outcome="unknown",
                    receipt_id=receipt_id,
                    externalization_attempted=True,
                    reason_code="adapter_returned_after_deadline",
                )

            receipt_id = self._append_receipt(
                db,
                attempt=attempt,
                intent=intent,
                receipt_kind="dispatch_result",
                outcome=observation.outcome,
                evidence_digest=observation.observation_digest,
                provider_operation_ref_digest=observation.provider_operation_ref_digest,
                provider_receipt_digest=observation.provider_receipt_digest,
            )
            if observation.outcome == "unknown":
                attempt.state = "unknown"
            else:
                self._close_attempt(attempt, receipt_id=receipt_id, outcome=observation.outcome)
            attempt.updated_at = _now()
            db.commit()
            return EffectDispatchResult(
                intent_id=intent.id,
                attempt_id=str(attempt.id),
                outcome=observation.outcome,
                receipt_id=receipt_id,
                externalization_attempted=True,
            )

    def _append_receipt(
        self,
        db: Session,
        *,
        attempt: EffectAttemptRow,
        intent: EffectIntentView,
        receipt_kind: Literal["dispatch_result", "indeterminate_classification", "reconciliation"],
        outcome: Literal["applied", "not_applied", "unknown"],
        evidence_digest: str,
        provider_operation_ref_digest: str | None = None,
        provider_receipt_digest: str | None = None,
    ) -> str:
        receipt_id = str(uuid.uuid4())
        observed_at = _now()
        receipt = EffectReceipt(
            receipt_id=receipt_id,
            intent_id=intent.id,
            tenant_id=intent.tenant_id,
            principal_user_id=intent.principal_user_id,
            intent_digest=intent.intent_digest,
            attempt_number=int(attempt.attempt_number),
            receipt_number=1,
            receipt_kind=receipt_kind,
            outcome=outcome,
            adapter_id=intent.adapter_id,
            adapter_version=intent.adapter_version,
            provider_effect_ref_digest=provider_operation_ref_digest,
            provider_receipt_digest=provider_receipt_digest,
            observation_digest=evidence_digest,
            observed_at=observed_at,
        )
        db.add(
            EffectReceiptRow(
                id=receipt_id,
                attempt_id=str(attempt.id),
                intent_id=intent.id,
                tenant_id=intent.tenant_id,
                receipt_kind=receipt_kind,
                outcome=outcome,
                adapter_name=intent.adapter_id,
                adapter_version=intent.adapter_version,
                receipt_number=1,
                provider_operation_ref=None,
                provider_operation_ref_digest=provider_operation_ref_digest,
                provider_receipt_digest=provider_receipt_digest,
                observation_digest=evidence_digest,
                evidence_digest=effect_receipt_digest(receipt),
                verifier_name=None,
                verifier_version=None,
                verifier_policy_version=None,
                observed_at=observed_at,
                created_at=observed_at,
            )
        )
        db.flush()
        return receipt_id

    def _close_attempt(self, attempt: EffectAttemptRow, *, receipt_id: str, outcome: str) -> None:
        closed_at = _now()
        attempt.state = "closed"
        attempt.terminal_receipt_id = receipt_id
        attempt.terminal_receipt_kind = "dispatch_result"
        attempt.terminal_outcome = outcome
        attempt.closed_at = closed_at
        attempt.updated_at = closed_at

    def _close_without_externalization(
        self,
        db: Session,
        attempt: EffectAttemptRow,
        intent: EffectIntentView,
        *,
        reason: str,
    ) -> EffectDispatchResult:
        receipt_id = self._append_receipt(
            db,
            attempt=attempt,
            intent=intent,
            receipt_kind="dispatch_result",
            outcome="not_applied",
            evidence_digest=_evidence_digest(intent.intent_digest, reason, "not_applied"),
        )
        self._close_attempt(attempt, receipt_id=receipt_id, outcome="not_applied")
        db.commit()
        return EffectDispatchResult(
            intent_id=intent.id,
            attempt_id=str(attempt.id),
            outcome="not_applied",
            receipt_id=receipt_id,
            externalization_attempted=False,
            reason_code=reason,
        )

    def _record_unknown(
        self,
        db: Session,
        attempt: EffectAttemptRow,
        intent: EffectIntentView,
        *,
        reason: str,
    ) -> str:
        receipt_id = self._append_receipt(
            db,
            attempt=attempt,
            intent=intent,
            receipt_kind="indeterminate_classification",
            outcome="unknown",
            evidence_digest=_evidence_digest(intent.intent_digest, reason, "unknown"),
        )
        attempt.state = "unknown"
        attempt.updated_at = _now()
        return receipt_id

    def mark_expired_dispatches_unknown(self, *, tenant_id: str, limit: int = 100) -> int:
        """Classify expired watermarked attempts; this is not provider reconciliation."""

        if not 1 <= limit <= 1000:
            raise EffectDispatchRefused("effect_reconciliation_limit_invalid")
        now = _now()
        with self._session_factory() as db:
            attempts = list(
                db.scalars(
                    select(EffectAttemptRow)
                    .where(
                        EffectAttemptRow.tenant_id == tenant_id,
                        EffectAttemptRow.state == "dispatching",
                        EffectAttemptRow.lease_expires_at <= now,
                    )
                    .order_by(EffectAttemptRow.started_at)
                    .limit(limit)
                    .with_for_update(skip_locked=True)
                )
            )
            for attempt in attempts:
                row = db.scalar(
                    select(EffectIntentRow).where(
                        EffectIntentRow.id == str(attempt.intent_id),
                        EffectIntentRow.tenant_id == tenant_id,
                    )
                )
                if row is None:
                    raise EffectDispatchRefused("effect_intent_not_found")
                self._record_unknown(
                    db,
                    attempt,
                    _intent_view(row),
                    reason="dispatch_lease_expired_after_watermark",
                )
            db.commit()
            return len(attempts)


__all__ = [
    "AdapterDispatchObservation",
    "AdapterKey",
    "EffectAdapter",
    "EffectAuthoritySource",
    "EffectCallRunner",
    "EffectDispatchRefusalError",
    "EffectDispatchRefused",
    "EffectDispatchResult",
    "EffectDispatcher",
    "EffectIntentView",
    "FreshEffectAuthority",
    "RefusingAuthoritySource",
    "RefusingEffectCallRunner",
]
