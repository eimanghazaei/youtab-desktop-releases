"""The principal scope every claim row, job, event and projection is bound to.

Isolation is not optional metadata: every canonical row carries the full scope,
every query filters on it, and PostgreSQL RLS enforces it independently at the
database (migration 0117). ``ClaimScope`` is the one shape that carries those
fields through the write hook, the worker and the projection path so a scope
field can never be silently dropped on the way to a row.

``memory_domain`` is the ADR-0068 logical Memory domain. The live ``MemoryBus``
runs one Simorgh brain with ``agent_id = None`` (ADR-0044), so the domain
defaults to the Agent id when present and to the reserved Simorgh domain
otherwise; it is a distinct column so a future per-Agent domain needs no schema
change (design companion, "Domains, federation and sharing").
"""

from __future__ import annotations

from dataclasses import dataclass

#: The logical Memory domain for the single Simorgh brain when no Agent is bound.
SIMORGH_DOMAIN = "simorgh"


@dataclass(frozen=True, slots=True)
class ClaimScope:
    tenant_id: str
    user_id: str | None = None
    workspace_id: str | None = None
    agent_id: str | None = None
    memory_domain: str | None = None

    def __post_init__(self) -> None:
        if not self.tenant_id:
            # Fail closed: a scope without a tenant can never be RLS-safe.
            raise ValueError("ClaimScope requires a non-empty tenant_id")
        if self.memory_domain is None:
            object.__setattr__(self, "memory_domain", self.agent_id or SIMORGH_DOMAIN)

    def as_row_columns(self) -> dict[str, str | None]:
        """The scope columns to stamp onto any canonical claim row."""

        return {
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "workspace_id": self.workspace_id,
            "agent_id": self.agent_id,
            "memory_domain": self.memory_domain,
        }

    def identity_tuple(self) -> tuple[str, str, str, str, str]:
        """Scope as an ordered tuple for fingerprint/idempotency hashing.

        Empty strings stand in for ``None`` so the hash is stable and a missing
        optional field can never be confused with the literal string ``"None"``.
        """

        return (
            self.tenant_id,
            self.user_id or "",
            self.workspace_id or "",
            self.agent_id or "",
            self.memory_domain or "",
        )
