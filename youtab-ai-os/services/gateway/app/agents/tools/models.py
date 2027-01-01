"""ADR-0047 — capability shapes for the production Tool Executor.

``app/agents/tools/**`` owns the Tool ACL, deny rules, capability
binding, and the per-tool adapters over the *existing* dormant tool
registry (:class:`app.db.cognitive_agent_models.AgentToolRegistryRow`
+ :class:`app.cognitive.agents.models.ToolRegistration`). This module
declares the value shapes the executor
(:mod:`app.cognitive.agents.executor`) crosses with; the executor owns
the injection boundary, sandbox, and egress *control flow*, while these
shapes carry the descriptors, the typed outcome, and the provenance.

Design obligations (ADR-0047 Decision):

* A tool runs only when an authenticated, scope-checked capability
  grant permits it; a versioned deny rule always wins over a grant, and
  absence of a grant is denial.
* Untrusted content is separated from instruction: an invocation whose
  :class:`InvocationOrigin` is fenced/untrusted is refused before the
  tool is reachable.
* Every attempt — permitted or denied — yields a typed
  :class:`ToolOutcome`; a denied tool returns a typed refusal, never a
  fabricated success (``executed is False`` and ``result is None`` on
  every non-OK outcome).
* Provenance excludes secrets and raw arguments from anything durable.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

# The canonical tool taxonomy already exists — bind to it, do not
# re-declare it. These enums mirror migration 0027 + the dormant
# registry seeds and are kept in three-way lockstep by
# ``tests/cognitive/test_agent_schema.py``.
from app.cognitive.agents.models import ToolCategory, ToolRiskClass
from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "EgressPolicy",
    "InvocationOrigin",
    "RefusalReason",
    "RetryClass",
    "SandboxProfile",
    "ToolCall",
    "ToolCapability",
    "ToolDescriptor",
    "ToolOutcome",
    "ToolOutcomeStatus",
    "ToolProvenance",
]


class InvocationOrigin(str, Enum):
    """Where a tool invocation came from — the injection boundary's input.

    ADR-0047: "the prompt-injection boundary rejects tool invocations
    that originate from fenced content rather than from the authorized
    plan." Only :attr:`AUTHORIZED_PLAN` may reach a handler;
    :attr:`FENCED_UNTRUSTED` is a deterministic refusal.
    """

    AUTHORIZED_PLAN = "authorized_plan"
    FENCED_UNTRUSTED = "fenced_untrusted"


class ToolOutcomeStatus(str, Enum):
    """The typed terminal state of one execution attempt.

    Exactly one status per attempt. Only :attr:`OK` carries a result and
    sets ``executed=True``; every other status is a visible non-effect.
    """

    OK = "ok"
    DENIED = "denied"
    """ACL denial — allow ∧ ¬deny failed. See :class:`RefusalReason`."""
    INHERIT_UNCONFIGURED = "inherit_unconfigured"
    """The principal's ACL is ``None`` (NULL / unconfigured). Distinct
    from :attr:`DENIED`: a NULL ACL is *inherit*, never *deny-all*."""
    INJECTION_REFUSED = "injection_refused"
    EGRESS_REFUSED = "egress_refused"
    SANDBOX_VIOLATION = "sandbox_violation"
    UNKNOWN_TOOL = "unknown_tool"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    HANDLER_ERROR = "handler_error"


# Statuses on which the handler must NOT have run and no result may be
# fabricated. Used by the executor and pinned by the test-suite so a
# refactor cannot let a refusal carry a payload.
NON_EXECUTED_STATUSES: frozenset[ToolOutcomeStatus] = frozenset(
    s for s in ToolOutcomeStatus if s is not ToolOutcomeStatus.OK
)


class RefusalReason(str, Enum):
    """The precise, truthful reason a refusal fired.

    ADR-0047 ND-08 requires every denial class to be "a distinct
    truthful refusal". The reason is orthogonal to the status so a
    reviewer can tell ``deny-rule`` from ``absent-grant`` without
    guessing.
    """

    ACL_DENY_RULE = "acl_deny_rule"
    """An explicit deny rule matched — it beats any allow (ADR-0047)."""
    ACL_ABSENT_GRANT = "acl_absent_grant"
    """No grant for the tool — absence of a grant is denial."""
    PROMPT_INJECTION = "prompt_injection"
    UNLISTED_EGRESS = "unlisted_egress"
    EGRESS_BOUNDARY_UNAVAILABLE = "egress_boundary_unavailable"
    SANDBOX_DENIED = "sandbox_denied"
    UNKNOWN_TOOL = "unknown_tool"
    IDEMPOTENCY_MISMATCH = "idempotency_mismatch"
    INVALID_ARGUMENTS = "invalid_arguments"


class RetryClass(str, Enum):
    """How a caller should treat a failed attempt."""

    NONE = "none"
    """Terminal success or a policy refusal — retrying changes nothing."""
    RETRYABLE = "retryable"
    """Transient (timeout, transient handler fault) — a retry may help."""
    TERMINAL = "terminal"
    """Deterministic handler fault — a retry will fail identically."""


class SandboxProfile(BaseModel):
    """Least-privilege filesystem/process scope for a tool run.

    The executor *selects and records* the profile deterministically
    from the descriptor and the caller's ACL; OS-level enforcement is
    the integration-time upgrade named in ADR-0047 ND-07. ``required``
    reflects ``ToolACL.sandbox_required`` or the tool's own default.
    """

    model_config = ConfigDict(frozen=True)

    name: str = Field(..., min_length=1, max_length=64)
    required: bool = True
    filesystem_scope: str = Field(default="none", max_length=64)
    """``none``, ``readonly_workspace``, ``scratch``, or ``owned_upload_storage``.

    The last is enforced by the fixed export worker's directory capability;
    selecting metadata alone does not sandbox arbitrary handler code.
    """
    network_isolated: bool = True
    """When True the sandbox denies all sockets unless egress permits."""


# Canonical least-privilege profile for read-only, no-egress tools.
RESTRICTED_READONLY = SandboxProfile(
    name="restricted_readonly",
    required=True,
    filesystem_scope="none",
    network_isolated=True,
)


class EgressPolicy(BaseModel):
    """Per-capability network egress allow-list.

    ADR-0047: "network destinations are allow-listed per capability, and
    an unlisted destination is refused rather than dialed." A tool that
    needs no network sets ``requires_network=False`` and is never dialed.
    """

    model_config = ConfigDict(frozen=True)

    requires_network: bool = False
    allowed_destinations: frozenset[str] = Field(default_factory=frozenset)
    """Host (or ``host:port``) allow-list. Empty ⇒ nothing dialable."""

    def permits(self, destination: str) -> bool:
        """True iff ``destination`` is explicitly allow-listed."""
        return destination in self.allowed_destinations


class ToolCapability(BaseModel):
    """The capability a tool is bound to.

    Capability binding is the unit the ACL grants/denies. The name is
    the string that appears in ``ToolACL.allowed_tools`` /
    ``denied_tools`` — for the canonical seeds this equals the tool
    name (e.g. ``rag.search``), but the indirection lets one capability
    fan out to several adapters later without weakening a control.
    """

    model_config = ConfigDict(frozen=True)

    name: str = Field(..., min_length=1, max_length=64)
    auth_required: bool = True
    """Whether an authenticated principal is required. All real
    capabilities require auth; ``False`` is reserved for fixture tools."""


class ToolDescriptor(BaseModel):
    """Static, versioned metadata bound to one handler.

    Owns the capability binding, sandbox selection, egress policy,
    timeout, idempotency intent, and retry classification for a tool.
    ADR-0047 ND-10: descriptors are versioned and extend additively;
    ``schema_major`` gates compatibility.
    """

    model_config = ConfigDict(frozen=True)

    tool_name: str = Field(..., min_length=1, max_length=64)
    capability: ToolCapability
    category: ToolCategory
    risk_class: ToolRiskClass = ToolRiskClass.LOW
    sandbox: SandboxProfile = RESTRICTED_READONLY
    egress: EgressPolicy = Field(default_factory=EgressPolicy)
    timeout_s: float = Field(default=10.0, gt=0.0, le=300.0)
    idempotent: bool = True
    """Whether repeating the effect is safe. Idempotency-key dedup only
    guards effects; a read-only tool is idempotent by nature."""
    accepts_idempotency_key: bool = True
    """False for mutable read sources: cached results could outlive revocation."""
    default_retry_on_error: RetryClass = RetryClass.TERMINAL
    schema_major: int = Field(default=1, ge=1)
    description: str = Field(default="", max_length=2048)


class ToolCall(BaseModel):
    """One request to run a tool.

    ``arguments`` are the handler input; they are validated against the
    handler's input model and are NEVER copied into provenance or audit.
    ``origin`` feeds the injection boundary. ``idempotency_key`` dedups
    a retried effect. ``principal_role_id`` selects the contract-backed
    ACL path (via :func:`enforce_tool_acl_async`); an explicit
    ``ToolACL`` passed to the executor selects the inherited-capability
    path.
    """

    model_config = ConfigDict(frozen=True)

    tool_name: str = Field(..., min_length=1, max_length=64)
    arguments: dict[str, Any] = Field(default_factory=dict)
    origin: InvocationOrigin = InvocationOrigin.AUTHORIZED_PLAN
    idempotency_key: str | None = Field(default=None, max_length=128)
    principal_role_id: str | None = Field(default=None, max_length=64)
    request_id: str | None = Field(default=None, max_length=64)


class ToolProvenance(BaseModel):
    """Non-sensitive record of how an attempt resolved.

    Deliberately excludes ``arguments`` and any secret. Carries the
    capability, the sandbox profile name, the egress decision, the
    idempotency key, the engine/provider tag (Engine-neutral), and the
    wall-clock window — enough to review a run without leaking its data.
    """

    model_config = ConfigDict(frozen=True)

    tool_name: str
    capability: str
    status: ToolOutcomeStatus
    sandbox_profile: str
    egress_permitted: bool
    scope_key: str
    """Canonical tenant/user/agent/workspace ID tuple; never raw tool arguments."""
    idempotency_key: str | None = None
    deduplicated: bool = False
    engine_tag: str = "engine_neutral"
    attempt_id: str = ""
    started_at: str | None = None
    finished_at: str | None = None
    schema_major: int = 1


class ToolOutcome(BaseModel):
    """The typed result of exactly one execution attempt.

    Invariant (pinned by tests): ``status is OK`` ⇔ ``executed is True``
    ⇔ ``result is not None``. Every refusal/failure carries
    ``executed=False`` and ``result=None`` — no fabricated success.
    """

    model_config = ConfigDict(frozen=True)

    status: ToolOutcomeStatus
    executed: bool = False
    result: dict[str, Any] | None = None
    refusal_reason: RefusalReason | None = None
    retry_class: RetryClass = RetryClass.NONE
    error_message: str | None = Field(default=None, max_length=512)
    provenance: ToolProvenance

    @model_validator(mode="after")
    def _truthful_execution_shape(self) -> ToolOutcome:
        """Make fabricated tool success unrepresentable at the type boundary."""

        if self.provenance.status is not self.status:
            raise ValueError("tool_outcome_provenance_status_mismatch")
        if self.status is ToolOutcomeStatus.OK:
            if not self.executed or self.result is None:
                raise ValueError("tool_ok_requires_executed_result")
            if self.refusal_reason is not None or self.error_message is not None:
                raise ValueError("tool_ok_cannot_carry_refusal_or_error")
        elif self.executed or self.result is not None:
            raise ValueError("non_ok_tool_outcome_cannot_claim_execution_result")
        return self

    @property
    def ok(self) -> bool:
        return self.status is ToolOutcomeStatus.OK
