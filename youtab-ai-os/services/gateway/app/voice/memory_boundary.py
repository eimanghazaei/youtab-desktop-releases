"""Server-resolved, independently revocable Voice-to-Memory authority.

Recording permission governs capture and retention of call media. Provider
authentication proves which call is speaking. Neither fact grants a durable
long-term Memory effect. Every Voice write resolves a separate current grant
from server-owned state, so revoking that grant takes effect on the next turn
without ending the call or reducing recall/reasoning capability.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Protocol

from app.db.database import SessionLocal
from app.memory.authority import (
    MemoryConsentBasis,
    MemoryOperation,
    MemoryPurpose,
    MemoryRetentionClass,
    MemoryWriteAuthority,
    personal_write_authority,
)
from sqlalchemy import text
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)

VOICE_MEMORY_AUTHORITY_NOT_ESTABLISHED = "long_term_memory_authority_not_established"
VOICE_MEMORY_GRANT_TABLE = "voice_memory_grants"


@dataclass(frozen=True, slots=True)
class VoiceMemoryGrant:
    """A current server record authorizing Voice long-term Memory writes."""

    grant_id: str
    tenant_id: str
    user_id: str
    grant_epoch: int
    expires_at: datetime | None = None


class VoiceMemoryGrantResolver(Protocol):
    """Resolve current grant state; implementations must fail closed."""

    def resolve_current(
        self, *, tenant_id: str, user_id: str, now: datetime
    ) -> VoiceMemoryGrant | None: ...


class DatabaseVoiceMemoryGrantResolver:
    """Resolve exactly one active grant from the dedicated server ledger.

    The table is queried through a narrow contract rather than coupling Voice
    to a call or recording row. Missing schema, DB failure, expired/revoked
    records, and ambiguous active records all deny the write.
    """

    def __init__(self, session_factory: Callable[[], Session] = SessionLocal) -> None:
        self._session_factory = session_factory

    def resolve_current(
        self, *, tenant_id: str, user_id: str, now: datetime
    ) -> VoiceMemoryGrant | None:
        if not tenant_id or not user_id or now.tzinfo is None or now.utcoffset() is None:
            return None
        try:
            with self._session_factory() as db:
                rows = list(
                    db.execute(
                        text(
                            "SELECT id, tenant_id, user_id, grant_epoch, expires_at "
                            f"FROM {VOICE_MEMORY_GRANT_TABLE} "
                            "WHERE tenant_id = :tenant_id AND user_id = :user_id "
                            "AND capability = 'long_term_memory' "
                            "AND revoked_at IS NULL "
                            "AND (expires_at IS NULL OR expires_at > :now) "
                            "ORDER BY grant_epoch DESC LIMIT 2"
                        ),
                        {"tenant_id": tenant_id, "user_id": user_id, "now": now},
                    ).mappings()
                )
        except Exception:
            # Authority infrastructure is fail-closed by contract. Keep this
            # broad because a broken session factory is just as unsafe as a
            # database-driver error; the Voice call itself continues.
            log.exception("Voice Memory grant resolution failed closed")
            return None

        # More than one active grant is an authority ambiguity, not a reason to
        # pick whichever row happens to sort first.
        if len(rows) != 1:
            return None
        row = rows[0]
        expires_at = row["expires_at"]
        if expires_at is not None:
            if expires_at.tzinfo is None or expires_at <= now:
                return None
        try:
            grant = VoiceMemoryGrant(
                grant_id=str(row["id"]),
                tenant_id=str(row["tenant_id"]),
                user_id=str(row["user_id"]),
                grant_epoch=int(row["grant_epoch"]),
                expires_at=expires_at,
            )
        except (KeyError, TypeError, ValueError):
            return None
        if (
            not grant.grant_id
            or grant.grant_epoch < 1
            or grant.tenant_id != tenant_id
            or grant.user_id != user_id
        ):
            return None
        return grant


@dataclass(frozen=True, slots=True)
class VoiceMemoryReport:
    """Auditable durable-Memory outcome for one Voice operation/session."""

    attempted: bool
    written: bool
    disposition: str
    reason: str | None

    def as_dict(self) -> dict[str, bool | str | None]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ResolvedVoiceMemoryBoundary:
    """One per-effect snapshot of the current independently resolved grant."""

    authority: MemoryWriteAuthority | None = None
    reason: str = VOICE_MEMORY_AUTHORITY_NOT_ESTABLISHED

    @property
    def durable_write_authorized(self) -> bool:
        return self.authority is not None

    def no_write_report(self) -> VoiceMemoryReport:
        return VoiceMemoryReport(False, False, "not_attempted", self.reason)

    def report_brain_outcome(self, brain: dict[str, object]) -> VoiceMemoryReport:
        written = brain.get("memory_written") is True
        disposition = str(brain.get("memory_disposition") or "unknown")
        if not self.durable_write_authorized:
            if written or disposition != "not_attempted":
                raise RuntimeError(
                    "Voice Brain reported a durable Memory effect without current authority"
                )
            return self.no_write_report()
        return VoiceMemoryReport(
            attempted=disposition != "not_attempted",
            written=written,
            disposition=disposition,
            reason=None if written else "governed_memory_write_not_persisted",
        )


@dataclass(frozen=True, slots=True)
class VoiceMemoryBoundary:
    """Exact principal plus a server-owned grant resolver, never a grant itself."""

    tenant_id: str | None = None
    user_id: str | None = None
    call_id: str | None = None
    resolver: VoiceMemoryGrantResolver | None = None

    def resolve_current(self) -> ResolvedVoiceMemoryBoundary:
        if not self.tenant_id or not self.user_id or not self.call_id or self.resolver is None:
            return ResolvedVoiceMemoryBoundary()
        now = datetime.now(UTC)
        grant = self.resolver.resolve_current(
            tenant_id=self.tenant_id,
            user_id=self.user_id,
            now=now,
        )
        if grant is None:
            return ResolvedVoiceMemoryBoundary()
        authority = personal_write_authority(
            tenant_id=self.tenant_id,
            user_id=self.user_id,
            agent_id=None,
            operation=MemoryOperation.WRITE,
            purpose=MemoryPurpose.CALL_CONTINUITY,
            # The call proves source binding, not permission to retain it.
            # Authority comes from the user's separate durable grant.
            consent_basis=MemoryConsentBasis.EXPLICIT_VOICE_MEMORY_GRANT,
            retention_class=MemoryRetentionClass.STANDARD,
            # Grant expiry ends future authority; it must not become a Memory
            # retention deadline or erase facts already written lawfully.
            retention_expires_at=None,
            source_surface="voice_stream",
            correlation_id=self.call_id,
            consent_epoch=grant.grant_epoch,
            grant_reference=f"voice-memory-grant:{grant.grant_id}:epoch:{grant.grant_epoch}",
        )
        return ResolvedVoiceMemoryBoundary(authority=authority, reason="current_voice_memory_grant")

    def no_write_report(self) -> VoiceMemoryReport:
        return ResolvedVoiceMemoryBoundary().no_write_report()


_DATABASE_RESOLVER = DatabaseVoiceMemoryGrantResolver()


def current_voice_memory_boundary() -> VoiceMemoryBoundary:
    """Fail-closed default for code that has not authenticated a call row."""

    return VoiceMemoryBoundary()


def bound_voice_memory_boundary(
    *,
    tenant_id: str,
    user_id: str | None,
    call_id: str,
    resolver: VoiceMemoryGrantResolver = _DATABASE_RESOLVER,
) -> VoiceMemoryBoundary:
    """Bind a verified call to a resolver without manufacturing authority."""

    if not tenant_id or not call_id or not user_id:
        return current_voice_memory_boundary()
    return VoiceMemoryBoundary(
        tenant_id=tenant_id,
        user_id=user_id,
        call_id=call_id,
        resolver=resolver,
    )


__all__ = [
    "VOICE_MEMORY_AUTHORITY_NOT_ESTABLISHED",
    "DatabaseVoiceMemoryGrantResolver",
    "ResolvedVoiceMemoryBoundary",
    "VoiceMemoryBoundary",
    "VoiceMemoryGrant",
    "VoiceMemoryGrantResolver",
    "VoiceMemoryReport",
    "bound_voice_memory_boundary",
    "current_voice_memory_boundary",
]
