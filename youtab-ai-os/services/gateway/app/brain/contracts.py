"""Versioned contracts crossing the Simorgh Brain boundary (ADR-0038).

Five shapes and one outcome enum. Everything that enters or leaves the Brain
is one of these; nothing else crosses the boundary.

The invariant that makes every later checkpoint possible is stated here rather
than in prose: ``BrainIdentity`` cannot be constructed with an engine or tier
binding, and ``MemoryNamespace`` cannot be derived from one. Identity and
memory continuity therefore survive Engine replacement by construction, not by
convention. :mod:`app.brain.engine_gateway` is the only module allowed to hold
an engine identity, and it holds it beside the context, never inside it.

``BrainOutcome`` is closed on purpose. A turn that could not be completed is
``DEGRADED``, ``FAILED`` or ``REFUSED`` with a named reason — never a
``COMPLETED`` turn carrying a weaker answer. ADR-0038 §2.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any, Literal

from app.office.scope import WorkspaceScope
from app.youtab_chat.schemas import ChatMessageOut
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

BRAIN_SCHEMA_VERSION: Literal["1.0"] = "1.0"

#: The Brain's own name. One definition, imported everywhere else.
BRAIN_NAME: Literal["Simorgh"] = "Simorgh"


class BrainOutcome(str, Enum):  # noqa: UP042 - preserve existing str(Enum) consumers
    """The closed set of terminal states for one cognitive turn.

    ``DEGRADED`` exists so a turn that produced an answer under reduced
    capability is distinguishable from one that did not. Collapsing it into
    ``COMPLETED`` is the silent-degradation failure ADR-0038 forbids.
    """

    COMPLETED = "completed"
    DEGRADED = "degraded"
    FAILED = "failed"
    REFUSED = "refused"

    @property
    def is_terminal_success(self) -> bool:
        return self is BrainOutcome.COMPLETED


class DegradationReason(str, Enum):  # noqa: UP042 - preserve existing str(Enum) consumers
    """Why a turn was degraded. Named, enumerated, and carried in the trace.

    A reason that is not on this list is a bug, not a new degradation: adding
    one is a deliberate contract change so a new silent path cannot appear by
    omission.
    """

    MEMORY_RECALL_UNAVAILABLE = "memory_recall_unavailable"
    """Durable recall could not run. The turn answered with less context."""

    MEMORY_RECALL_PARTIAL = "memory_recall_partial"
    """Recall ran, but some stored rows could not be admitted to the context.

    Distinct from ``MEMORY_RECALL_UNAVAILABLE``: retrieval worked and returned
    usable memories, and separately one or more rows were rejected as
    unrepresentable — over-length, or otherwise failing the ``RecalledMemory``
    contract. Reporting that as an outage would send an operator to look at a
    healthy store; reporting it as full success would hide that the Engine saw
    less than the user's memory actually holds.
    """

    MEMORY_WRITE_UNAVAILABLE = "memory_write_unavailable"
    """The turn's memory could not be written. Continuity is missing a turn.

    Reserved for an actual storage fault. A write that selective-memory policy
    deliberately declined is *not* this: nothing failed, and pointing an
    operator at the store would waste the call-out. That case is
    :attr:`MemoryWriteDisposition.SKIPPED_BY_POLICY`, which is not a
    degradation at all.
    """

    MEMORY_WRITE_PARTIAL = "memory_write_partial"
    """Part of the turn persisted and part did not.

    Half an exchange is a real continuity loss — the question without the
    answer cannot support continuity, the answer without the question cannot
    support provenance — so it degrades the turn even though no exception was
    raised.
    """

    JOURNAL_PERSISTENCE_UNAVAILABLE = "journal_persistence_unavailable"
    """The Brain's own run journal or trace could not be persisted.

    Distinct from the two above on purpose. Reporting a journal outage as
    ``MEMORY_WRITE_UNAVAILABLE`` — which is what the first cut did — is
    factually wrong whenever memory succeeded and only the journal failed, and
    it sends an operator to the wrong subsystem. Memory is what the user's next
    turn reads; the journal is what an audit reads. They fail independently and
    they are repaired differently.
    """

    ENGINE_SUBSTITUTED = "engine_substituted"
    CONTEXT_TRUNCATED = "context_truncated"
    IDENTITY_REPAIR_APPLIED = "identity_repair_applied"


class MemoryWriteDisposition(str, Enum):  # noqa: UP042 - preserve existing str(Enum) consumers
    """What actually happened to this turn's durable memory write.

    A boolean could not carry this. ``memory_written=True`` was previously set
    whenever no exception escaped, which made it true for writes the
    importance gate had silently dropped — and because that flag lands in the
    immutable ``brain_run`` row, the lie was permanent and uncorrectable.

    Every value below is a fact about storage, reported by the store itself
    rather than inferred from control flow.
    """

    PERSISTED = "persisted"
    """Every intended memory for this turn is durably stored."""

    SKIPPED_BY_POLICY = "skipped_by_policy"
    """Selective-memory policy declined the write. Nothing failed.

    Simorgh forgets trivia on purpose; a brain that stored every "ok, thanks"
    with equal weight would recall worse, not better. The honest record is
    that no memory was written and that this was a decision, not an outage.
    """

    PARTIAL = "partial"
    """Some of the intended memory persisted and some did not."""

    UNAVAILABLE = "unavailable"
    """A storage fault prevented the write. This is the outage case."""

    NOT_ATTEMPTED = "not_attempted"
    """No write was attempted — the turn had nothing durable to record."""

    @property
    def is_fully_persisted(self) -> bool:
        """The single authority for ``memory_written``.

        Callers must not re-derive this. ``memory_written`` is true for
        exactly one disposition, and routing every caller through this
        property is what keeps the immutable row and the store's receipt from
        drifting apart.
        """

        return self is MemoryWriteDisposition.PERSISTED


class FailureKind(str, Enum):  # noqa: UP042 - preserve existing str(Enum) consumers
    """Failure taxonomy. Mirrors the executor vocabulary without importing it,
    so an executor-layer change cannot silently redefine a Brain outcome."""

    ENGINE_UNREACHABLE = "engine_unreachable"
    ENGINE_REJECTED = "engine_rejected"
    ENGINE_EMPTY_RESPONSE = "engine_empty_response"
    ENGINE_NOT_EXECUTABLE = "engine_not_executable"
    TOOL_PROPOSAL_UNVERIFIED = "tool_proposal_unverified"
    CONTEXT_ASSEMBLY_FAILED = "context_assembly_failed"
    PERSISTENCE_FAILED = "persistence_failed"
    INTERNAL_ERROR = "internal_error"

    REQUEST_REJECTED = "request_rejected"
    """A client-side reason: unknown thread, ownership conflict, closed thread.

    Distinct from an engine or platform fault so an operator reading the run
    journal can separate "we broke" from "the request could not be served".
    """

    CLIENT_DISCONNECTED = "client_disconnected"
    """The caller went away mid-turn — a closed browser, a cancelled request.

    The turn did not complete, so it is not ``COMPLETED``; nothing failed on
    our side, so the failure kind says who left.
    """


def _utcnow() -> datetime:
    return datetime.now(UTC)


class BrainIdentity(BaseModel):
    """Who is thinking. Engine-independent by construction.

    ``bound_to_engine`` and ``bound_to_tier`` are typed ``None`` and validated
    ``None``. They are present rather than absent so a caller or a test can
    assert the invariant instead of inferring it from a missing field — the
    same reasoning that put them in the original ``brain_identity()`` payload,
    now enforced rather than documented.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = Field(default=BRAIN_SCHEMA_VERSION)
    brain_name: Literal["Simorgh"] = Field(default=BRAIN_NAME)
    identity_revision: int = Field(default=1, ge=1)
    bound_to_engine: None = Field(default=None)
    bound_to_tier: None = Field(default=None)

    @model_validator(mode="after")
    def _identity_is_never_engine_bound(self) -> BrainIdentity:
        # Belt and braces: `None`-typed fields already reject a value, but an
        # explicit check gives a readable error at the exact boundary a future
        # author would be tempted to cross.
        if self.bound_to_engine is not None or self.bound_to_tier is not None:
            raise ValueError("Brain identity must never be bound to an engine or tier")
        return self


class Principal(BaseModel):
    """The accountable identities for a turn.

    ``surface`` distinguishes chat from voice from agent-delegated work. It is
    recorded on every memory the turn writes, so provenance can say where a
    fact came from. It deliberately does not narrow retrieval: see
    :mod:`app.brain.memory_link` for why one brain recalls across surfaces.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str = Field(..., min_length=1, max_length=64)
    user_id: str = Field(..., min_length=1, max_length=64)
    surface: str = Field(..., min_length=1, max_length=32)
    session_id: str | None = Field(default=None, max_length=64)
    customer_key_id: str | None = Field(default=None, max_length=64)


class MemoryNamespace(BaseModel):
    """Where this turn's durable memory lives.

    Derived from the principal alone. The absence of an engine parameter is
    the mechanism by which continuity survives Engine replacement, and
    :func:`for_principal` is the only constructor, so a caller cannot mix one
    in through a keyword argument.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str = Field(..., min_length=1, max_length=64)
    user_id: str = Field(..., min_length=1, max_length=64)
    surface: str = Field(..., min_length=1, max_length=32)
    workspace: WorkspaceScope | None = None
    workspace_required: bool = False

    @classmethod
    def for_principal(
        cls,
        principal: Principal,
        *,
        workspace: WorkspaceScope | None = None,
        workspace_required: bool = False,
    ) -> MemoryNamespace:
        return cls(
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            surface=principal.surface,
            workspace=workspace,
            workspace_required=workspace_required,
        )

    @property
    def key(self) -> str:
        return f"{self.tenant_id}/{self.user_id}/{self.surface}"


class BrainRequest(BaseModel):
    """One turn presented to the Brain."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = Field(default=BRAIN_SCHEMA_VERSION)
    request_id: str = Field(..., min_length=1, max_length=64)
    principal: Principal
    utterance: str = Field(..., max_length=200_000)
    thread_id: str | None = Field(default=None, max_length=64)
    objective_id: str | None = Field(default=None, max_length=64)
    """Set from CP-04 onward; ``None`` means a single-turn request."""
    language: str | None = Field(default=None, max_length=32)
    requested_tier: str | None = Field(default=None, max_length=64)
    has_attachments: bool = False
    memory_workspace: WorkspaceScope | None = None
    memory_workspace_required: bool = False
    native_history: tuple[ChatMessageOut, ...] = ()
    occurred_at: datetime = Field(default_factory=_utcnow)


class RecalledMemory(BaseModel):
    """One memory the Brain retrieved and is putting in front of the Engine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    memory_id: str = Field(..., min_length=1, max_length=64)
    kind: str = Field(..., min_length=1, max_length=32)
    # Durable Memory may legitimately exceed one model prompt. Prompt-window
    # bounds belong to the projection/continuation layer, not this lossless
    # Brain contract; otherwise a large row becomes permanently unreachable.
    content: str
    score: float
    importance: float = 0.0


class BrainContext(BaseModel):
    """What Simorgh assembled for this turn.

    This is the Brain's own view. It deliberately does not carry a model
    identity: the engine is chosen beside the context, not inside it, so the
    same context is provably usable against any Engine — which is what the
    engine-replacement tests assert.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = Field(default=BRAIN_SCHEMA_VERSION)
    identity: BrainIdentity = Field(default_factory=BrainIdentity)
    namespace: MemoryNamespace
    directives: tuple[str, ...] = Field(default=())
    recalled: tuple[RecalledMemory, ...] = Field(default=())
    history_message_count: int = Field(default=0, ge=0)
    language: str | None = Field(default=None, max_length=32)
    degradations: tuple[DegradationReason, ...] = Field(default=())

    @field_validator("directives")
    @classmethod
    def _directives_are_non_empty(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not d.strip() for d in value):
            raise ValueError("a directive must not be blank")
        return value

    @property
    def recall_count(self) -> int:
        return len(self.recalled)


class BrainDecision(BaseModel):
    """Which Engine will serve this turn, and under which policy.

    ``engine_ref`` is an opaque display/provenance string. The Brain records
    it; it never derives behaviour from parsing it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = Field(default=BRAIN_SCHEMA_VERSION)
    engine_ref: str = Field(..., min_length=1, max_length=128)
    sovereignty_class: str = Field(..., min_length=1, max_length=32)
    selection_reason: str = Field(..., min_length=1, max_length=128)
    substituted: bool = False
    """True when the served Engine is not the one first selected."""


class ArithmeticTaskProof(BaseModel):
    """Server-minted proof for the complete, independently checked calculation."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    status: Literal["verified"] = "verified"
    capability: Literal["arithmetic.exact", "finance.irr"] = "arithmetic.exact"
    verifier: Literal["fraction_recomputation", "irr_bracket_recomputation"] = "fraction_recomputation"
    brain_run_id: str
    tenant_id: str
    user_id: str
    session_id: str | None = None
    workspace_id: str | None = None
    request_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    response_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    mode: Literal["code_only", "model_translated"] = "code_only"
    translated_program: str | None = Field(default=None, max_length=320)

    @model_validator(mode="after")
    def numeric_method_matches_capability(self):
        root = self.capability == "finance.irr"
        if root != (self.verifier == "irr_bracket_recomputation"):
            raise ValueError("numeric_proof_method_mismatch")
        if root and (self.mode != "code_only" or self.translated_program is not None):
            raise ValueError("irr_proof_requires_admitted_source")
        return self


class PersonalFileTaskProof(BaseModel):
    """Proof of a local attachment only. Does not confer a managed read or workspace grant."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    status: Literal["verified"] = "verified"
    mode: Literal["personal_file"] = "personal_file"
    capability: Literal["dataset.scalar", "dataset.row_count", "dataset.chart",
                        "dataset.customer_profit", "dataset.vat", "dataset.overdue", "dataset.invoice_match",
                        "dataset.analysis", "dataset.duplicates", "dataset.shipment_gap", "dataset.inflation", "dataset.efficiency"]
    verifier: Literal["local_table_readback"] = "local_table_readback"
    brain_run_id: str
    tenant_id: Literal["local-desktop"]
    user_id: str
    session_id: None = None
    workspace_id: None = None
    translated_program: None = None
    request_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    response_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    query_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class BusinessReadTaskProof(BaseModel):
    """Server-minted evidence binding one exact read to one Brain response."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    status: Literal["verified"] = "verified"
    capability: Literal["business.read"] = "business.read"
    verifier: Literal["independent_readback"] = "independent_readback"
    brain_run_id: str
    tenant_id: str
    user_id: str
    thread_id: str | None
    account_session_id: str | None = None
    customer_key_id: str | None = None
    workspace_id: str
    source_id: str
    source_version: str
    readback_source_id: str
    readback_source_version: str
    operation_id: str
    entity_id: str | None
    request_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    response_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    primary_receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    readback_receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    retrieval_receipt_sha256: str | None = Field(default=None,pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def exactly_one_customer_authority(self):
        if bool(self.account_session_id) == bool(self.customer_key_id):
            raise ValueError("business_read_authority_required")
        return self


class BrainResult(BaseModel):
    """The outcome of one turn, with its provenance.

    A non-``COMPLETED`` outcome must carry an explanation: ``DEGRADED``
    requires at least one reason, ``FAILED`` and ``REFUSED`` require a failure
    kind. The validator is the mechanism that stops a silent weak answer, so
    it is enforced here rather than at the call site.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = Field(default=BRAIN_SCHEMA_VERSION)
    brain_run_id: str = Field(..., min_length=1, max_length=64)
    outcome: BrainOutcome
    content: str = Field(default="", max_length=200_000)
    identity: BrainIdentity = Field(default_factory=BrainIdentity)
    decision: BrainDecision | None = Field(default=None)
    degradations: tuple[DegradationReason, ...] = Field(default=())
    failure_kind: FailureKind | None = Field(default=None)
    failure_detail: str | None = Field(default=None, max_length=512)
    recall_count: int = Field(default=0, ge=0)
    memory_written: bool = False
    memory_disposition: MemoryWriteDisposition = MemoryWriteDisposition.NOT_ATTEMPTED
    elapsed_ms: float = Field(default=0.0, ge=0.0)
    _task_proof: ArithmeticTaskProof | BusinessReadTaskProof | PersonalFileTaskProof | None = PrivateAttr(default=None)

    @property
    def task_proof(self) -> ArithmeticTaskProof | BusinessReadTaskProof | PersonalFileTaskProof | None:
        return self._task_proof if self.outcome is BrainOutcome.COMPLETED else None

    @model_validator(mode="after")
    def _memory_written_must_match_the_disposition(self) -> BrainResult:
        """``memory_written`` is derived, never asserted independently.

        This is the structural half of the fix. Making the contradiction
        unconstructable means a future caller cannot reintroduce the defect by
        setting the flag from control flow again: the object simply will not
        build, at the point of construction, before anything reaches the
        immutable row.
        """

        if self.memory_written != self.memory_disposition.is_fully_persisted:
            raise ValueError(
                "memory_written must equal memory_disposition.is_fully_persisted; "
                f"got memory_written={self.memory_written} with "
                f"memory_disposition={self.memory_disposition.value}"
            )
        return self

    @model_validator(mode="after")
    def _non_success_must_explain_itself(self) -> BrainResult:
        if self.outcome is BrainOutcome.DEGRADED and not self.degradations:
            raise ValueError("a degraded result must name at least one degradation reason")
        if (
            self.outcome in (BrainOutcome.FAILED, BrainOutcome.REFUSED)
            and self.failure_kind is None
        ):
            raise ValueError(f"a {self.outcome.value} result must carry a failure_kind")
        if self.outcome is BrainOutcome.COMPLETED and self.degradations:
            raise ValueError(
                "a completed result must not carry degradations; use BrainOutcome.DEGRADED"
            )
        return self


class BrainTraceEvent(BaseModel):
    """One ordered step inside a turn.

    Written through as it happens. A turn killed mid-flight leaves the steps
    it reached, which is the property that makes CP-04 recovery possible.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = Field(default=BRAIN_SCHEMA_VERSION)
    step_index: int = Field(..., ge=0)
    step: str = Field(..., min_length=1, max_length=64)
    detail: dict[str, Any] = Field(default_factory=dict)
    occurred_at: datetime = Field(default_factory=_utcnow)


class BrainTrace(BaseModel):
    """The ordered record of one turn."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = Field(default=BRAIN_SCHEMA_VERSION)
    brain_run_id: str = Field(..., min_length=1, max_length=64)
    events: tuple[BrainTraceEvent, ...] = Field(default=())

    def steps(self) -> tuple[str, ...]:
        return tuple(e.step for e in self.events)


__all__ = [
    "BRAIN_NAME",
    "BRAIN_SCHEMA_VERSION",
    "BrainContext",
    "BrainDecision",
    "BrainIdentity",
    "BrainOutcome",
    "BrainRequest",
    "BrainResult",
    "BrainTrace",
    "BrainTraceEvent",
    "DegradationReason",
    "FailureKind",
    "MemoryNamespace",
    "MemoryWriteDisposition",
    "Principal",
    "RecalledMemory",
]
