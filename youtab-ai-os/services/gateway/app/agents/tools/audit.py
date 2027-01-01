"""ADR-0047 — append-only tool-attempt audit.

"Every attempt — permitted or denied — is written to an append-only
audit keyed by scope, capability, and idempotency key, with secrets and
raw arguments excluded from logs and events."

The sink is a Protocol so the executor is storage-agnostic: the
in-memory sink here backs the unit proofs and the executor default,
while a Postgres-backed sink (durable across process death, ADR-0047
ND-06) is the integration-time upgrade. The record shape is the
contract both must honour, and it carries **no** ``arguments`` field by
construction — a raw argument can never be audited by accident.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.agents.tools.models import ToolOutcome
from pydantic import BaseModel, ConfigDict, Field

__all__ = ["AuditRecord", "AuditSink", "InMemoryAuditSink", "record_from_outcome"]


class AuditRecord(BaseModel):
    """One append-only audit row. No raw arguments, no secrets."""

    model_config = ConfigDict(frozen=True)

    attempt_id: str
    scope_key: str
    tool_name: str
    capability: str
    status: str
    refusal_reason: str | None = None
    idempotency_key: str | None = None
    deduplicated: bool = False
    sandbox_profile: str = "none"
    egress_permitted: bool = False
    executed: bool = False
    occurred_at: str | None = None
    request_id: str | None = Field(default=None, max_length=64)


@runtime_checkable
class AuditSink(Protocol):
    """Append-only sink for :class:`AuditRecord`."""

    def append(self, record: AuditRecord) -> None:  # pragma: no cover - protocol
        ...


class InMemoryAuditSink:
    """Append-only in-process sink used by the executor default + tests.

    Exposes ``records`` for assertions. There is deliberately no delete
    or mutate method — the audit is append-only.
    """

    def __init__(self) -> None:
        self._records: list[AuditRecord] = []

    def append(self, record: AuditRecord) -> None:
        self._records.append(record)

    @property
    def records(self) -> tuple[AuditRecord, ...]:
        return tuple(self._records)

    def for_key(self, idempotency_key: str) -> tuple[AuditRecord, ...]:
        return tuple(r for r in self._records if r.idempotency_key == idempotency_key)


def record_from_outcome(outcome: ToolOutcome, *, request_id: str | None = None) -> AuditRecord:
    """Project a :class:`ToolOutcome` onto an :class:`AuditRecord`.

    Reads only the non-sensitive :class:`~app.agents.tools.models.ToolProvenance`
    — never the outcome's ``result`` or the call's ``arguments`` — so
    the audit cannot leak tool data.
    """
    prov = outcome.provenance
    return AuditRecord(
        attempt_id=prov.attempt_id,
        scope_key=prov.scope_key,
        tool_name=prov.tool_name,
        capability=prov.capability,
        status=outcome.status.value,
        refusal_reason=(outcome.refusal_reason.value if outcome.refusal_reason else None),
        idempotency_key=prov.idempotency_key,
        deduplicated=prov.deduplicated,
        sandbox_profile=prov.sandbox_profile,
        egress_permitted=prov.egress_permitted,
        executed=outcome.executed,
        occurred_at=prov.finished_at or prov.started_at,
        request_id=request_id,
    )
