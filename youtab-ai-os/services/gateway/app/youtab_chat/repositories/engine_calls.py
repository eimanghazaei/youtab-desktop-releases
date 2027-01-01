"""``EngineCallRepository`` — the spend ledger for the chat path.

One row per provider invocation, written whatever the invocation did. This is
the repository that makes "which account spent what, on which engine" a query
instead of an investigation.

Why it is separate from :class:`~.messages.MessageRepository`
------------------------------------------------------------
The message repository is transactional with the conversation: it row-locks the
parent thread, allocates a sequence, and writes into the same stream every other
chat event shares. None of that applies here, and inheriting it would be
actively harmful:

* A ledger write must NEVER be able to fail a chat turn. If recording the cost
  of an answer could roll back the answer, the accounting would be the least
  reliable part of the system rather than the most. So this repository owns its
  own short session, commits alone, and swallows its own failures after logging
  them. A missing ledger row is a gap in a report; a failed turn is a broken
  product.
* A ledger write must survive thread deletion. The message tables cascade from
  the thread by design; this table deliberately has no such link.

Ordering is by ``created_at`` only. There is no sequence to allocate, so there
is no lock to take and no serialization point — ledger writes from concurrent
turns do not contend with each other or with the conversation.

OWASP:

* **A01.** ``tenant_id`` and ``actor_user_id`` are recorded as given by the
  authenticated caller; nothing here reads across tenants.
* **A09.** Counts, identifiers and an outcome enum. No prompt text, no answer
  text, no filenames, no credentials — so the row is safe to retain after a
  content-erasure request, which is precisely why it can be trusted as an audit
  trail.
"""

from __future__ import annotations

import contextlib
import logging
import uuid

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from ..orm import ENGINE_CALL_OUTCOMES, YoutabChatEngineCall

log = logging.getLogger(__name__)


class EngineCallRepository:
    """Append-only writer for ``youtab_chat_engine_call``."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def record(
        self,
        *,
        tenant_id: str,
        thread_id: str | None,
        actor_user_id: str | None,
        engine_provider: str,
        engine_model: str,
        branded_tier: str | None,
        outcome: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        reasoning_tokens: int = 0,
        cached_prompt_tokens: int = 0,
        tokens_reported: bool = False,
        http_status: int | None = None,
        failure_kind: str | None = None,
        reasoning_effort: str | None = None,
    ) -> YoutabChatEngineCall:
        """Insert one call record. Caller commits."""
        if outcome not in ENGINE_CALL_OUTCOMES:
            # Refused rather than coerced: an unknown bucket silently folded into
            # a known one would make every future cost report quietly wrong.
            raise ValueError(f"unknown engine-call outcome: {outcome!r}")

        row = YoutabChatEngineCall(
            id=uuid.uuid4().hex,
            tenant_id=tenant_id,
            thread_id=thread_id,
            actor_user_id=actor_user_id,
            engine_provider=engine_provider,
            engine_model=engine_model,
            branded_tier=branded_tier,
            outcome=outcome,
            http_status=http_status,
            failure_kind=failure_kind,
            prompt_tokens=max(0, int(prompt_tokens)),
            completion_tokens=max(0, int(completion_tokens)),
            reasoning_tokens=max(0, int(reasoning_tokens)),
            # Clamped rather than validated: the cache-subset CHECK constraint
            # would otherwise let one odd provider payload abort a ledger write,
            # and losing the row is worse than losing the cache-hit precision.
            cached_prompt_tokens=min(max(0, int(cached_prompt_tokens)), max(0, int(prompt_tokens))),
            tokens_reported=1 if tokens_reported else 0,
            reasoning_effort=reasoning_effort,
        )
        self._db.add(row)
        return row


def record_engine_call(session_factory, **fields) -> None:
    """Record one engine call in its own session. Never raises.

    The signature every caller on the request path should use. It opens a
    session, writes, commits and closes — and if any of that fails it logs and
    returns, because the alternative is a chat turn that dies because its
    bookkeeping did.

    The log line on failure is deliberately loud and structural: a silently
    absent ledger row is indistinguishable from a turn that never happened,
    which is the exact failure mode this whole table exists to end.
    """
    db = None
    try:
        db = session_factory()
        EngineCallRepository(db).record(**fields)
        db.commit()
    except (SQLAlchemyError, ValueError, TypeError):
        if db is not None:
            with contextlib.suppress(SQLAlchemyError):
                db.rollback()
        log.exception(
            "engine_call_ledger outcome=write_failed engine=%s model=%s call_outcome=%s",
            fields.get("engine_provider"),
            fields.get("engine_model"),
            fields.get("outcome"),
        )
    finally:
        if db is not None:
            with contextlib.suppress(SQLAlchemyError):
                db.close()


__all__ = ["EngineCallRepository", "record_engine_call"]
