"""Truthful disposition for durable-memory removal.

Why this module exists
----------------------
``MemoryStore.soft_forget`` used to write one ``memory_audit`` row with
``action="forget"`` and mutate nothing else, deferring the actual removal to a
weekly ``forgetting_sweep``. That sweep is a stub with no caller, and the
workflow engine it defers to (ADR-0023's orchestrator) does not exist. So the
audit row was an affirmative attestation that erasure had happened, written
over a memory that stayed fully recallable through every read path.

A false attestation is worse than having no erasure path at all. With no path,
the gap is visible: nothing claims the memory is gone. With a false one, the
audit trail — the very record a data-subject erasure request would be answered
with — asserts the opposite of the truth, and hides the gap it should reveal.
ADR-0038 CP-01 states the boundary directly: "A missing dependency or
incomplete write must never be reported as clean success."

The shape follows the chat-erasure tombstone already in this repository
(migration ``0044_chat_lifecycle_runtime``, exercised by
``tests/youtab_chat/test_lifecycle_runtime.py``):

* a lifecycle-state discriminator column,
* the ``deleted_at`` / ``tombstone_id`` / ``content_erased_at`` triple
  (spelled ``forgotten_at`` here, since a memory is forgotten rather than
  deleted),
* a table CHECK constraint that makes a half-written tombstone structurally
  impossible,
* a deterministic ``tombstone_id`` derived from the authorization, so a
  repeated request is idempotent rather than duplicative,
* content actually destroyed, leaving an ordered shell plus the tombstone —
  not a row merely hidden behind a flag.

Two dispositions, deliberately distinct
---------------------------------------
``forgetting-as-decay`` remains a distinct lifecycle disposition, but a score,
age, or maintenance scan is not authority to apply it. It is *not* a legitimate
answer to an erasure request. The two outcomes remain separately named:

* :meth:`app.memory.store.MemoryStore.soft_forget` — the legacy decay primitive.
  Automated compaction does not call it; a future caller must first supply an
  explicit authorized lifecycle contract. It sets state ``archived``: excluded
  from every retrieval path, content retained, audit action ``"archive"``.
* :meth:`app.memory.store.MemoryStore.erase` — the erasure path used by
  ``MemoryBus.forget``. Sets state ``forgotten``, destroys content and every
  content-bearing child row, and reports a typed
  :class:`ForgetDisposition`.

Neither one may report success it did not achieve.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from enum import Enum
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.sql.elements import ColumnElement

# ---------------------------------------------------------------------------
# Lifecycle states.
# ---------------------------------------------------------------------------

#: Row participates in every read path. The default for every new memory.
STATE_ACTIVE = "active"

#: Decay applied. Excluded from retrieval; content retained. NOT erasure.
STATE_ARCHIVED = "archived"

#: Erasure applied. Excluded from every read path; content destroyed.
STATE_FORGOTTEN = "forgotten"

#: The full CHECK-constrained domain, in migration/model order.
LIFECYCLE_STATES: tuple[str, ...] = (STATE_ACTIVE, STATE_ARCHIVED, STATE_FORGOTTEN)


class ForgetDisposition(str, Enum):
    """What actually happened — never what was intended.

    ``FORGOTTEN`` is the only value that may be read as erasure success.
    """

    #: Content destroyed; every enumerated read path proven to exclude.
    FORGOTTEN = "forgotten"

    #: Row tombstoned and content destroyed, but at least one path that could
    #: still surface derived content was not closed. Not success.
    PARTIALLY_FORGOTTEN = "partially_forgotten"

    #: Nothing was removed — the row was absent, or belonged to another
    #: tenant, or its kind has no tombstone substrate. Not success.
    NOT_FORGOTTEN = "not_forgotten"

    #: Explicit decay disposition. Excluded from retrieval, content retained.
    #: Automated low-signal compaction is not authority to apply it.
    ARCHIVED = "archived"


#: Audit ``action`` values, one per disposition. The old code wrote
#: ``"forget"`` unconditionally; these make the row carry the truth.
AUDIT_ACTION_BY_DISPOSITION: dict[ForgetDisposition, str] = {
    ForgetDisposition.FORGOTTEN: "forget",
    ForgetDisposition.PARTIALLY_FORGOTTEN: "forget_partial",
    ForgetDisposition.NOT_FORGOTTEN: "forget_failed",
    ForgetDisposition.ARCHIVED: "archive",
}


class ForgetOutcome(BaseModel):
    """The typed result of an erasure or decay attempt.

    ``succeeded`` is deliberately a derived property rather than a stored
    field: there is no way to construct an outcome that claims success while
    carrying a non-success disposition.
    """

    model_config = ConfigDict(frozen=True)

    disposition: ForgetDisposition
    reason: str

    #: Deterministic tombstone id; ``None`` unless content was erased.
    tombstone_id: str | None = None
    #: When content was destroyed; ``None`` unless content was erased.
    content_erased_at: datetime | None = None

    #: Read paths this call proved exclude the row, by stable name.
    paths_excluded: tuple[str, ...] = Field(default_factory=tuple)
    #: Read paths that could still surface the content, by stable name.
    #: Non-empty forces a non-success disposition at the call site.
    paths_unexcluded: tuple[str, ...] = Field(default_factory=tuple)

    #: Free-form evidence for the audit row (citing reflection ids, counts of
    #: child rows destroyed, the cause of a failure).
    details: dict[str, Any] = Field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        """True only for a complete erasure."""
        return self.disposition is ForgetDisposition.FORGOTTEN

    @property
    def audit_action(self) -> str:
        """The ``memory_audit.action`` value carrying this disposition."""
        return AUDIT_ACTION_BY_DISPOSITION[self.disposition]

    def audit_details(self) -> dict[str, Any]:
        """The ``memory_audit.details`` payload for this outcome.

        Always carries ``disposition`` explicitly, so a reader of the audit
        trail never has to infer the outcome from the action string alone.
        """
        payload: dict[str, Any] = {
            "reason": self.reason,
            "disposition": self.disposition.value,
            "content_erased": self.content_erased_at is not None,
            "paths_excluded": list(self.paths_excluded),
            "paths_unexcluded": list(self.paths_unexcluded),
        }
        if self.tombstone_id is not None:
            payload["tombstone_id"] = self.tombstone_id
        payload.update(self.details)
        return payload


# ---------------------------------------------------------------------------
# Tombstone identity.
# ---------------------------------------------------------------------------


def tombstone_id_for(*, tenant_id: str, memory_id: str, authorization: str) -> str:
    """Return the deterministic tombstone id for one erasure authorization.

    Same derivation as the chat tombstone in
    ``app/youtab_chat/repositories/lifecycle.py`` — ``sha256`` over the
    ``tenant:subject:authorization`` triple, truncated to 32 hex chars so it
    fits the 64-char column. Determinism is what makes a repeated erasure
    request idempotent instead of minting a second tombstone over an already
    erased row.
    """
    digest = hashlib.sha256(f"{tenant_id}:{memory_id}:{authorization}".encode())
    return digest.hexdigest()[:32]


# ---------------------------------------------------------------------------
# SQL predicates — the exclusion half of the invariant.
# ---------------------------------------------------------------------------


def recallable(model: Any) -> ColumnElement[bool]:
    """Predicate selecting rows that may be *retrieved*.

    Excludes both ``archived`` (decayed out of retrieval) and ``forgotten``
    (erased). Use on candidate pools, vector/RAG scoring inputs, and the
    compaction scan.

    Written as ``state == 'active'`` rather than ``state NOT IN (...)`` on
    purpose: a future fourth state is excluded from retrieval by default,
    which fails closed. A ``NOT IN`` list would silently admit it.
    """
    return cast("ColumnElement[bool]", model.memory_lifecycle_state == STATE_ACTIVE)


def not_forgotten(model: Any) -> ColumnElement[bool]:
    """Predicate selecting rows whose content has not been erased.

    Admits ``archived`` rows — a decayed memory still exists and legitimately
    appears in introspection, counts, and lineage score lookups. Excludes only
    ``forgotten`` rows, whose content is gone.
    """
    return cast("ColumnElement[bool]", model.memory_lifecycle_state != STATE_FORGOTTEN)


__all__ = [
    "AUDIT_ACTION_BY_DISPOSITION",
    "ForgetDisposition",
    "ForgetOutcome",
    "LIFECYCLE_STATES",
    "STATE_ACTIVE",
    "STATE_ARCHIVED",
    "STATE_FORGOTTEN",
    "not_forgotten",
    "recallable",
    "tombstone_id_for",
]
