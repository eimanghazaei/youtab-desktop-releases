"""Idempotency-Key handling for ``POST /v1/agents/run``.

Stripe-style: the client passes ``Idempotency-Key`` in the request
header; the server keeps a principal-bound ``(tenant_id, user_id, key)`` →
``run_id`` map. A retry
with the same key returns the original run instead of starting a new one.

Phase 2.2 stores the map in Postgres alongside ``agent_runs``. Redis
acceleration can come later if write volume warrants it. The TTL is a
soft hint — rows older than the TTL are eligible for the forgetting
sweep but not pruned synchronously.
"""

from __future__ import annotations

import json
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from hashlib import sha256
from typing import Any, cast

from app.db.database import Base, SessionLocal
from sqlalchemy import Column, DateTime, Index, String, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

DEFAULT_TTL = timedelta(hours=24)
_FINGERPRINT_ROW_DOMAIN = "agent-run-request-fingerprint-v1"
_FINGERPRINT_VALUE_PREFIX = "request-sha256:"
_RESERVATION_ROW_DOMAIN = "agent-run-reservation-authority-v1"
_RESERVATION_VALUE_PREFIX = "reservation-sha256:"
_PENDING_RUN_VALUE = "pending-runtime-effect"


class LookupStatus(StrEnum):
    """Truthful states for a principal/key/request lookup."""

    ABSENT = "absent"
    MATCH = "match"
    MISMATCH = "mismatch"
    UNKNOWN_LEGACY = "unknown_legacy"
    EXPIRED = "expired"
    RESERVED = "reserved"
    PENDING = "pending"
    INVALID_RESERVATION = "invalid_reservation"


@dataclass(frozen=True)
class RequestLookup:
    status: LookupStatus
    # Only MATCH carries a run id.  A mismatch must never disclose another
    # request's run identifier, even to the same authenticated principal.
    run_id: str | None = None
    # Returned exactly once to the caller that atomically acquired authority
    # to execute. Only its hash is stored; observers of PENDING never receive it.
    reservation_token: str | None = None


def request_digest(
    *,
    agent: str,
    task: str,
    session_id: str | None,
    attachments: Sequence[str] | None,
    engine: str | None,
    goal_mode: bool,
    deterministic: bool,
    skills: Sequence[str] | None,
    extra_effect_fields: Mapping[str, Any] | None = None,
) -> str:
    """Hash the canonical effect-relevant create-run request.

    The explicit fields prevent a retry key from authorizing a different
    execution. ``extra_effect_fields`` is the versioned extension seam for new
    effect-bearing inputs; callers must add such fields here before forwarding
    them to the runtime. Lists preserve order because attachment/skill ordering
    can alter the compiled task and therefore the effect.
    """
    payload = {
        "attachments": list(attachments) if attachments is not None else None,
        "deterministic": bool(deterministic),
        "engine": engine,
        "extra_effect_fields": dict(extra_effect_fields or {}),
        "goal_mode": bool(goal_mode),
        "session_id": session_id,
        "skills": list(skills) if skills is not None else None,
        "task": task,
        "agent": agent,
        "version": 1,
    }
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


def principal_key(*, tenant_id: str, user_id: str, key: str) -> str:
    """Return the opaque durable/engine key for one authenticated principal.

    The existing table cannot safely use the caller-provided key directly:
    users in one tenant may choose the same value.  A domain-separated digest
    binds replay at both the gateway and runtime boundaries without exposing
    either the user id or the original key in durable state.
    """
    material = f"agent-run-idempotency-v1\0{tenant_id}\0{user_id}\0{key}"
    return sha256(material.encode("utf-8")).hexdigest()


def _fingerprint_key(scoped_key: str) -> str:
    material = f"{_FINGERPRINT_ROW_DOMAIN}\0{scoped_key}"
    return sha256(material.encode("utf-8")).hexdigest()


def _reservation_key(scoped_key: str) -> str:
    material = f"{_RESERVATION_ROW_DOMAIN}\0{scoped_key}"
    return sha256(material.encode("utf-8")).hexdigest()


def _reservation_value(token: str) -> str:
    digest = sha256(token.encode("utf-8")).hexdigest()
    return f"{_RESERVATION_VALUE_PREFIX}{digest}"


def _is_expired(created_at: datetime) -> bool:
    # SQLite drops timezone information even for timezone=True; production
    # PostgreSQL returns aware values. Interpret legacy naive timestamps as UTC
    # so both backends enforce the same TTL contract.
    observed = created_at if created_at.tzinfo is not None else created_at.replace(tzinfo=UTC)
    return datetime.now(UTC) - observed > DEFAULT_TTL


def _lookup_request_in_session(
    db: Session, *, tenant_id: str, scoped_key: str, digest: str
) -> RequestLookup:
    row = db.get(AgentRunIdempotency, (tenant_id, scoped_key))
    if row is None:
        return RequestLookup(LookupStatus.ABSENT)
    if _is_expired(cast(datetime, row.created_at)):
        # The forgetting sweep owns deletion. Treat an unswept expired row as
        # unavailable for replay/new execution so a caller cannot execute and
        # then discover that the durable unique key still belongs to an older
        # run.
        return RequestLookup(LookupStatus.EXPIRED)
    fingerprint = db.get(
        AgentRunIdempotency,
        (tenant_id, _fingerprint_key(scoped_key)),
    )
    if fingerprint is None:
        # Pre-fingerprint rows cannot be safely replayed or overwritten: the
        # original request is unknowable, so callers must return an unknown
        # conflict rather than guess that parameters match.
        return RequestLookup(LookupStatus.UNKNOWN_LEGACY)
    expected = f"{_FINGERPRINT_VALUE_PREFIX}{digest}"
    if str(fingerprint.run_id) != expected:
        return RequestLookup(LookupStatus.MISMATCH)
    if str(row.run_id) == _PENDING_RUN_VALUE:
        reservation = db.get(
            AgentRunIdempotency,
            (tenant_id, _reservation_key(scoped_key)),
        )
        if reservation is None:
            return RequestLookup(LookupStatus.UNKNOWN_LEGACY)
        return RequestLookup(LookupStatus.PENDING)
    return RequestLookup(LookupStatus.MATCH, run_id=str(row.run_id))


def lookup_request(*, tenant_id: str, user_id: str, key: str, digest: str) -> RequestLookup:
    """Distinguish absent, exact replay, parameter mismatch, and legacy unknown."""
    if not key:
        return RequestLookup(LookupStatus.ABSENT)
    scoped_key = principal_key(tenant_id=tenant_id, user_id=user_id, key=key)
    with SessionLocal() as db:
        return _lookup_request_in_session(
            db, tenant_id=tenant_id, scoped_key=scoped_key, digest=digest
        )


def reserve_request(*, tenant_id: str, user_id: str, key: str, digest: str) -> RequestLookup:
    """Atomically reserve authority before invoking the runtime effect.

    Exactly one contender receives ``RESERVED`` plus an opaque token. A
    same-digest loser receives ``PENDING``; a different request receives
    ``MISMATCH``. Neither loser is authorized to call the runtime.
    """
    if not key:
        return RequestLookup(LookupStatus.ABSENT)
    scoped_key = principal_key(tenant_id=tenant_id, user_id=user_id, key=key)
    token = secrets.token_urlsafe(32)
    now = datetime.now(UTC)
    with SessionLocal() as db:
        existing = _lookup_request_in_session(
            db, tenant_id=tenant_id, scoped_key=scoped_key, digest=digest
        )
        if existing.status is not LookupStatus.ABSENT:
            return existing
        db.add_all(
            [
                AgentRunIdempotency(
                    tenant_id=tenant_id,
                    key=scoped_key,
                    run_id=_PENDING_RUN_VALUE,
                    created_at=now,
                ),
                AgentRunIdempotency(
                    tenant_id=tenant_id,
                    key=_fingerprint_key(scoped_key),
                    run_id=f"{_FINGERPRINT_VALUE_PREFIX}{digest}",
                    created_at=now,
                ),
                AgentRunIdempotency(
                    tenant_id=tenant_id,
                    key=_reservation_key(scoped_key),
                    run_id=_reservation_value(token),
                    created_at=now,
                ),
            ]
        )
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            return _lookup_request_in_session(
                db, tenant_id=tenant_id, scoped_key=scoped_key, digest=digest
            )
        return RequestLookup(LookupStatus.RESERVED, reservation_token=token)


def release_request(
    *, tenant_id: str, user_id: str, key: str, digest: str, reservation_token: str
) -> RequestLookup:
    """Release the owner's reservation only before any runtime call begins.

    A failed attachment extraction or engine selection has no runtime effect, so
    the same request may safely retry. The opaque token and row lock prevent a
    different caller from removing another request's pending authority.
    """
    if not key or not reservation_token:
        return RequestLookup(LookupStatus.INVALID_RESERVATION)
    scoped_key = principal_key(tenant_id=tenant_id, user_id=user_id, key=key)
    with SessionLocal() as db:
        row = db.execute(
            select(AgentRunIdempotency)
            .where(
                AgentRunIdempotency.tenant_id == tenant_id,
                AgentRunIdempotency.key == scoped_key,
            )
            .with_for_update()
        ).scalar_one_or_none()
        if row is None:
            return RequestLookup(LookupStatus.ABSENT)
        state = _lookup_request_in_session(
            db, tenant_id=tenant_id, scoped_key=scoped_key, digest=digest
        )
        if state.status is not LookupStatus.PENDING:
            return state
        reservation = db.get(AgentRunIdempotency, (tenant_id, _reservation_key(scoped_key)))
        if reservation is None or not secrets.compare_digest(
            str(reservation.run_id), _reservation_value(reservation_token)
        ):
            return RequestLookup(LookupStatus.INVALID_RESERVATION)
        fingerprint = db.get(AgentRunIdempotency, (tenant_id, _fingerprint_key(scoped_key)))
        assert fingerprint is not None
        db.delete(reservation)
        db.delete(fingerprint)
        db.delete(row)
        db.commit()
        return RequestLookup(LookupStatus.ABSENT)


def finalize_request(
    *,
    tenant_id: str,
    user_id: str,
    key: str,
    digest: str,
    reservation_token: str,
    run_id: str,
) -> RequestLookup:
    """Conditionally bind the runtime run to the reservation owner.

    This method does not execute or retry an effect. A crash after runtime
    acceptance remains durable ``PENDING`` for explicit reconciliation; an
    unauthenticated token, changed digest, or expired reservation fails closed.
    """
    if not key or not reservation_token:
        return RequestLookup(LookupStatus.INVALID_RESERVATION)
    if run_id == _PENDING_RUN_VALUE or run_id.startswith(
        (_FINGERPRINT_VALUE_PREFIX, _RESERVATION_VALUE_PREFIX)
    ):
        raise ValueError("run_id collides with reserved idempotency state")
    scoped_key = principal_key(tenant_id=tenant_id, user_id=user_id, key=key)
    with SessionLocal() as db:
        # PostgreSQL serializes finalizers on the authority row. SQLite ignores
        # FOR UPDATE but still exercises the same conditional state machine.
        row = db.execute(
            select(AgentRunIdempotency)
            .where(
                AgentRunIdempotency.tenant_id == tenant_id,
                AgentRunIdempotency.key == scoped_key,
            )
            .with_for_update()
        ).scalar_one_or_none()
        if row is None:
            return RequestLookup(LookupStatus.ABSENT)
        state = _lookup_request_in_session(
            db, tenant_id=tenant_id, scoped_key=scoped_key, digest=digest
        )
        if state.status in {
            LookupStatus.MISMATCH,
            LookupStatus.UNKNOWN_LEGACY,
            LookupStatus.EXPIRED,
        }:
            return state
        reservation = db.get(
            AgentRunIdempotency,
            (tenant_id, _reservation_key(scoped_key)),
        )
        if reservation is None or not secrets.compare_digest(
            str(reservation.run_id), _reservation_value(reservation_token)
        ):
            return RequestLookup(LookupStatus.INVALID_RESERVATION)
        if state.status is LookupStatus.MATCH:
            # Idempotent finalize is permitted only to the original token
            # holder and cannot substitute a different runtime run.
            if state.run_id != run_id:
                return RequestLookup(LookupStatus.INVALID_RESERVATION)
            return state
        if state.status is not LookupStatus.PENDING:
            return state
        row.run_id = cast(Any, run_id)
        db.commit()
        return RequestLookup(LookupStatus.MATCH, run_id=run_id)


class AgentRunIdempotency(Base):
    __tablename__ = "agent_run_idempotency"

    tenant_id = Column(String, primary_key=True)
    key = Column(String, primary_key=True)
    run_id = Column(String, nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), nullable=False)

    __table_args__ = (Index("ix_agent_run_idempotency_created", "created_at"),)
