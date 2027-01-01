"""Owner-scoped store for the Session <-> engine-run association.

All access is A01-scoped to ``(tenant_id, user_id)`` from the authenticated
session — never from the request body. Recording is idempotent per engine run
and never best-effort: after an engine run exists, an unconfirmed association
is surfaced as an explicit partial/unknown outcome instead of fake success.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from app.agents.session_models import AgentSession
from app.agents.session_run_models import AgentSessionRun
from app.db.database import SessionLocal
from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError, SQLAlchemyError


def _association_unknown(*, run_id: str, reason: str) -> HTTPException:
    """A real run exists, but its requested Session association is unproven."""

    return HTTPException(
        status_code=503,
        detail={
            "error": {
                "code": "session_run_association_unknown",
                "message": "run created; durable Session association is not confirmed",
                "effect_state": "partial_unknown",
                "run_id": run_id,
                "reason": reason,
            }
        },
    )


def session_is_owned(*, tenant_id: str, user_id: str, session_id: str) -> bool:
    """True iff ``session_id`` is a Session owned by this (tenant, user)."""
    with SessionLocal() as db:
        return (
            db.query(AgentSession)
            .filter(
                AgentSession.id == session_id,
                AgentSession.tenant_id == tenant_id,
                AgentSession.owner_user_id == user_id,
            )
            .first()
            is not None
        )


def link_run(*, tenant_id: str, user_id: str, session_id: str, run_id: str) -> None:
    """Durably bind one engine run to one owned Session, or fail truthfully.

    The engine effect precedes this gateway write.  Consequently every failure
    after entry is a partial/unknown outcome and must propagate to the caller;
    swallowing it would claim a Session association that durable state cannot
    prove.  A uniqueness race is reconciled by rereading authoritative state.
    """

    try:
        with SessionLocal() as db:
            exists = (
                db.query(AgentSessionRun)
                .filter(
                    AgentSessionRun.tenant_id == tenant_id,
                    AgentSessionRun.run_id == run_id,
                )
                .first()
            )
            if exists is not None:
                if exists.user_id == user_id and exists.session_id == session_id:
                    return
                raise _association_unknown(run_id=run_id, reason="conflicting_association")

            owned_session = (
                db.query(AgentSession.id)
                .filter(
                    AgentSession.id == session_id,
                    AgentSession.tenant_id == tenant_id,
                    AgentSession.owner_user_id == user_id,
                )
                .first()
            )
            if owned_session is None:
                raise _association_unknown(run_id=run_id, reason="session_missing_or_unowned")
            db.add(
                AgentSessionRun(
                    id="sr_" + uuid.uuid4().hex,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    session_id=session_id,
                    run_id=run_id,
                    created_at=datetime.now(UTC),
                )
            )
            db.commit()
    except HTTPException:
        raise
    except IntegrityError as exc:
        # A concurrent identical writer may have won. Reconcile against the
        # durable unique key; only the exact same authority binding is success.
        try:
            with SessionLocal() as db:
                durable = (
                    db.query(AgentSessionRun)
                    .filter(
                        AgentSessionRun.tenant_id == tenant_id,
                        AgentSessionRun.run_id == run_id,
                    )
                    .first()
                )
                if (
                    durable is not None
                    and durable.user_id == user_id
                    and durable.session_id == session_id
                ):
                    return
        except SQLAlchemyError:
            pass
        raise _association_unknown(run_id=run_id, reason="integrity_unreconciled") from exc
    except SQLAlchemyError as exc:
        raise _association_unknown(run_id=run_id, reason="persistence_unavailable") from exc


def run_ids_for_session(*, tenant_id: str, user_id: str, session_id: str) -> list[str]:
    """The engine run_ids linked to this Session, newest first. A01-scoped."""
    with SessionLocal() as db:
        rows = (
            db.query(AgentSessionRun)
            .filter(
                AgentSessionRun.tenant_id == tenant_id,
                AgentSessionRun.user_id == user_id,
                AgentSessionRun.session_id == session_id,
            )
            .order_by(AgentSessionRun.created_at.desc())
            .all()
        )
        return [r.run_id for r in rows]
