"""ADR-0047 — the production Tool Executor.

Governed path: ``services/gateway/app/cognitive/agents/executor.py``.
Owns the executor, the prompt-injection boundary, sandbox-profile
selection, and egress admission. OS sandbox and network enforcement require
an external boundary; the production default refuses network tools. The Tool
ACL decision, deny rules, capability binding, and per-tool adapters live under
``app/agents/tools/**`` (bound, not rebuilt).

Given a :class:`~app.agents.tools.models.ToolCall`, the caller's
:class:`~app.cognitive.agents.models.ToolACL` (or a contract-backed
principal via ``principal_role_id``), and a
:class:`~app.cognitive.protocols.tenant_scope.TenantScope`, the executor:

1. resolves the handler descriptor (unknown tool ⇒ typed refusal);
2. rejects any invocation whose origin is fenced/untrusted **before**
   the tool is reachable (the injection boundary);
3. returns the first recorded outcome for a repeated idempotency key
   (no second effect);
4. enforces ``allow ∧ ¬deny`` — a deny rule beats a grant, absence of a
   grant is denial, and a ``None`` ACL is *inherit*, never deny-all —
   using the existing
   :func:`app.cognitive.agents.adapter.enforce_tool_acl_async` for
   contract-backed principals and the pure
   :func:`app.agents.tools.acl.decide` for inherited capability;
5. refuses network tools without one server-bound destination and an injected
   network boundary; the boundary must enforce the actual socket destination;
6. selects a least-privilege sandbox profile;
7. runs the handler under a timeout (a hang becomes a typed
   ``TIMEOUT``, never an unbounded wait);
8. records append-only audit + result provenance (no secrets, no raw
   arguments), and classifies every failure into a typed outcome.

A denied, injected, egress-refused, timed-out, or errored attempt
carries ``executed=False`` and ``result=None`` — never a fabricated
success.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any

from app.agents.tools.acl import decide
from app.agents.tools.audit import (
    AuditSink,
    InMemoryAuditSink,
    record_from_outcome,
)
from app.agents.tools.base import ToolExecContext, ToolHandler
from app.agents.tools.idempotency import (
    IdempotencyStore,
    IdempotentResult,
    InMemoryIdempotencyStore,
    idempotency_scope_key,
)
from app.agents.tools.models import (
    InvocationOrigin,
    RefusalReason,
    RetryClass,
    SandboxProfile,
    ToolCall,
    ToolDescriptor,
    ToolOutcome,
    ToolOutcomeStatus,
    ToolProvenance,
)
from app.agents.tools.registry import ToolHandlerRegistry, default_registry
from app.cognitive.agents.adapter import (
    enforce_tool_acl_async,
    resolve_role_acl_async,
)
from app.cognitive.agents.models import AgentRoleRef, ToolACL
from app.cognitive.protocols.tenant_scope import TenantScope

log = logging.getLogger(__name__)

__all__ = ["AclOutcome", "ToolExecutor"]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _scope_key(scope: TenantScope) -> str:
    """Non-sensitive audit key. Ids only — never raw identity/secrets."""
    return json.dumps([
        scope.tenant_id, scope.user_id, scope.agent_id,
        scope.workspace.workspace_id if scope.workspace else None,
    ], separators=(",", ":"), ensure_ascii=False)


def _request_digest(call: ToolCall, scope: TenantScope, descriptor: ToolDescriptor) -> str:
    workspace = scope.workspace
    payload = (
        call.tool_name, call.arguments, call.principal_role_id, descriptor.schema_major,
        None if workspace is None else (
            workspace.membership_id, workspace.membership_generation,
            workspace.authorization_version, workspace.workspace_epoch,
        ),
    )
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class AclOutcome:
    """Internal result of the ACL gate."""

    __slots__ = ("status", "reason", "effective_acl")

    def __init__(
        self,
        status: ToolOutcomeStatus,
        reason: RefusalReason | None,
        effective_acl: ToolACL | None,
    ) -> None:
        self.status = status
        self.reason = reason
        self.effective_acl = effective_acl

    @property
    def allowed(self) -> bool:
        return self.status is ToolOutcomeStatus.OK


class ToolExecutor:
    """Runs one tool call under capability, egress admission, and audit.

    Stateless per call; the injected registry/audit/idempotency are the
    only collaborators, so a test constructs an executor with in-memory
    sinks and a fake-port registry and exercises every branch offline.
    Network descriptors fail closed unless a trusted caller injects a
    boundary that constrains the actual transport destination.
    """

    def __init__(
        self,
        *,
        registry: ToolHandlerRegistry | None = None,
        audit_sink: AuditSink | None = None,
        idempotency_store: IdempotencyStore | None = None,
        network_boundary: Callable[[ToolExecContext, ToolHandler], Awaitable[dict[str, Any]]] | None = None,
    ) -> None:
        self._registry = registry or default_registry()
        self._audit: AuditSink = audit_sink or InMemoryAuditSink()
        self._idem: IdempotencyStore = idempotency_store or InMemoryIdempotencyStore()
        self._network_boundary = network_boundary

    @property
    def audit(self) -> AuditSink:
        return self._audit

    # -- public API ---------------------------------------------------------

    async def execute(
        self,
        call: ToolCall,
        *,
        scope: TenantScope,
        acl: ToolACL | None = None,
    ) -> ToolOutcome:
        """Execute ``call`` and return exactly one typed :class:`ToolOutcome`.

        Path selection: a ``call.principal_role_id`` routes through the
        contract-backed gate (``enforce_tool_acl_async`` +
        ``resolve_role_acl_async``); otherwise the explicit ``acl``
        argument (an inherited capability envelope) decides. Every
        terminal outcome is audited before it is returned.
        """
        started = _now_iso()
        attempt_id = uuid.uuid4().hex
        scope_key = _scope_key(scope)

        reg_tool = self._registry.get(call.tool_name)
        if reg_tool is None:
            return self._audited(
                self._refusal(
                    call,
                    scope_key,
                    attempt_id,
                    started,
                    ToolOutcomeStatus.UNKNOWN_TOOL,
                    RefusalReason.UNKNOWN_TOOL,
                    descriptor=None,
                ),
                call,
            )
        descriptor = reg_tool.descriptor

        # (2) Injection boundary — before the tool is reachable.
        if call.origin is not InvocationOrigin.AUTHORIZED_PLAN:
            return self._audited(
                self._refusal(
                    call,
                    scope_key,
                    attempt_id,
                    started,
                    ToolOutcomeStatus.INJECTION_REFUSED,
                    RefusalReason.PROMPT_INJECTION,
                    descriptor=descriptor,
                ),
                call,
            )

        # Current ACL and egress are checked even for a repeated key.
        acl_outcome = await self._acl_gate(call, acl, scope, descriptor)
        if not acl_outcome.allowed:
            return self._audited(
                self._refusal(
                    call,
                    scope_key,
                    attempt_id,
                    started,
                    acl_outcome.status,
                    acl_outcome.reason,
                    descriptor=descriptor,
                ),
                call,
            )
        effective_acl = acl_outcome.effective_acl

        # The allowlist alone cannot constrain a handler's actual socket.
        egress_ok, egress_permitted, egress_reason = self._egress_decision(descriptor, effective_acl, call)
        if not egress_ok:
            return self._audited(
                self._refusal(
                    call,
                    scope_key,
                    attempt_id,
                    started,
                    ToolOutcomeStatus.EGRESS_REFUSED,
                    egress_reason,
                    descriptor=descriptor,
                    egress_permitted=False,
                ),
                call,
            )

        if call.idempotency_key and not descriptor.accepts_idempotency_key:
            return self._audited(
                self._refusal(
                    call, scope_key, attempt_id, started,
                    ToolOutcomeStatus.DENIED, RefusalReason.INVALID_ARGUMENTS,
                    descriptor=descriptor,
                ), call,
            )

        composite: str | None = None
        request_digest: str | None = None
        if call.idempotency_key:
            try:
                request_digest = _request_digest(call, scope, descriptor)
            except (TypeError, ValueError):
                return self._audited(self._refusal(
                    call, scope_key, attempt_id, started, ToolOutcomeStatus.DENIED,
                    RefusalReason.INVALID_ARGUMENTS, descriptor=descriptor,
                ), call)
            composite = idempotency_scope_key(scope_key, call.idempotency_key)
            prior = self._idem.get(composite)
            if prior is not None:
                if prior.request_digest != request_digest:
                    return self._audited(self._refusal(
                        call, scope_key, attempt_id, started, ToolOutcomeStatus.DENIED,
                        RefusalReason.IDEMPOTENCY_MISMATCH, descriptor=descriptor,
                    ), call)
                replay = prior.outcome.model_copy(update={
                    "provenance": prior.outcome.provenance.model_copy(update={"deduplicated": True})
                })
                return self._audited(replay, call)

        # (6) Sandbox selection — least-privilege.
        sandbox = self._select_sandbox(descriptor, effective_acl)

        # (7) Run the handler under a timeout.
        ctx = ToolExecContext(
            scope=scope,
            arguments=dict(call.arguments),
            descriptor=descriptor,
            deadline_s=descriptor.timeout_s,
        )
        try:
            operation = (
                self._network_boundary(ctx, reg_tool.handler)
                if descriptor.egress.requires_network
                else reg_tool.handler(ctx)
            )
            result = await asyncio.wait_for(operation, timeout=descriptor.timeout_s)
        except asyncio.TimeoutError:
            return self._audited(
                self._failure(
                    call,
                    scope_key,
                    attempt_id,
                    started,
                    descriptor,
                    sandbox,
                    egress_permitted,
                    ToolOutcomeStatus.TIMEOUT,
                    RetryClass.RETRYABLE,
                    error_message=f"tool timed out after {descriptor.timeout_s}s",
                ),
                call,
            )
        except asyncio.CancelledError:
            # Cooperative cancellation: record the attempt, then propagate.
            self._audited(
                self._failure(
                    call,
                    scope_key,
                    attempt_id,
                    started,
                    descriptor,
                    sandbox,
                    egress_permitted,
                    ToolOutcomeStatus.CANCELLED,
                    RetryClass.RETRYABLE,
                    error_message="cancelled",
                ),
                call,
            )
            raise
        except Exception as exc:  # noqa: BLE001 - classified, never fabricated
            log.warning(
                "tool handler failed tool=%s attempt=%s: %s",
                call.tool_name,
                attempt_id,
                exc.__class__.__name__,
            )
            return self._audited(
                self._failure(
                    call,
                    scope_key,
                    attempt_id,
                    started,
                    descriptor,
                    sandbox,
                    egress_permitted,
                    ToolOutcomeStatus.HANDLER_ERROR,
                    descriptor.default_retry_on_error,
                    error_message=f"{exc.__class__.__name__}",
                ),
                call,
            )

        outcome = ToolOutcome(
            status=ToolOutcomeStatus.OK,
            executed=True,
            result=result,
            retry_class=RetryClass.NONE,
            provenance=self._provenance(
                call,
                scope_key,
                attempt_id,
                started,
                descriptor,
                ToolOutcomeStatus.OK,
                sandbox_profile=sandbox.name,
                egress_permitted=egress_permitted,
            ),
        )
        # (9) Record the effect so a retry with the same key dedups.
        if composite is not None:
            self._idem.put(composite, IdempotentResult(request_digest, outcome))
        return self._audited(outcome, call)

    # -- ACL gate -----------------------------------------------------------

    async def _acl_gate(
        self,
        call: ToolCall,
        acl: ToolACL | None,
        scope: TenantScope,
        descriptor: ToolDescriptor,
    ) -> AclOutcome:
        """Decide allow ∧ ¬deny for this call.

        Contract-backed principal (``principal_role_id`` set): the
        existing :func:`enforce_tool_acl_async` structural gate is
        authoritative for deny; :func:`resolve_role_acl_async` supplies
        the ACL used for the precise reason and for sandbox/egress. A
        ``None`` resolved ACL is *inherit*, not deny-all.

        Inherited-capability principal (explicit ``acl``): the pure
        :func:`decide` predicate applies; ``acl is None`` is inherit.
        """
        if call.principal_role_id:
            role_ref = AgentRoleRef(role_id=call.principal_role_id, tenant_id=scope.tenant_id)
            marker = await enforce_tool_acl_async(
                role_id=call.principal_role_id,
                tool_id=call.tool_name,
                scope=scope,
            )
            resolved = await resolve_role_acl_async(role_ref=role_ref, scope=scope)
            if marker is not None:
                # Structural deny wins. Name the precise reason when the
                # resolved ACL lets us distinguish deny-rule from absence.
                reason = RefusalReason.ACL_ABSENT_GRANT
                if resolved is not None:
                    reason = decide(resolved, call.tool_name).reason or reason
                return AclOutcome(ToolOutcomeStatus.DENIED, reason, resolved)
            if resolved is None:
                # Dormant / role absent — unconfigured, inherit, NOT deny.
                return AclOutcome(ToolOutcomeStatus.INHERIT_UNCONFIGURED, None, None)
            decision = decide(resolved, call.tool_name)
            if decision.allowed:
                return AclOutcome(ToolOutcomeStatus.OK, None, resolved)
            return AclOutcome(ToolOutcomeStatus.DENIED, decision.reason, resolved)

        # Inherited-capability path.
        if acl is None:
            # NULL / unconfigured ACL is inherit — never deny-all.
            return AclOutcome(ToolOutcomeStatus.INHERIT_UNCONFIGURED, None, None)
        decision = decide(acl, call.tool_name)
        if decision.allowed:
            return AclOutcome(ToolOutcomeStatus.OK, None, acl)
        return AclOutcome(ToolOutcomeStatus.DENIED, decision.reason, acl)

    # -- egress + sandbox ---------------------------------------------------

    def _egress_decision(
        self,
        descriptor: ToolDescriptor,
        acl: ToolACL | None,
        call: ToolCall,
    ) -> tuple[bool, bool, RefusalReason | None]:
        """Return ``(proceed, network_permitted, refusal_reason)``.

        A tool that needs no network proceeds with nothing dialed. A
        network tool proceeds only when ACL, one server-bound destination and
        a trusted injected network boundary all exist. The call cannot select
        a destination. The boundary must enforce the actual socket target.
        """
        policy = descriptor.egress
        if not policy.requires_network:
            return True, False, None
        if acl is None or not acl.network_egress_allowed:
            return False, False, RefusalReason.UNLISTED_EGRESS
        if (
            "destination" in call.arguments
            or len(policy.allowed_destinations) != 1
            or not next(iter(policy.allowed_destinations)).strip()
        ):
            return False, False, RefusalReason.UNLISTED_EGRESS
        if self._network_boundary is None:
            return False, False, RefusalReason.EGRESS_BOUNDARY_UNAVAILABLE
        return True, True, None

    def _select_sandbox(self, descriptor: ToolDescriptor, acl: ToolACL | None) -> SandboxProfile:
        """Least-privilege: the sandbox is required if the descriptor or
        the ACL requires it. Never de-escalated to hit a latency target
        (ADR-0047 ND-11)."""
        acl_requires = True if acl is None else acl.sandbox_required
        required = descriptor.sandbox.required or acl_requires
        if required == descriptor.sandbox.required:
            return descriptor.sandbox
        return descriptor.sandbox.model_copy(update={"required": required})

    # -- outcome builders ---------------------------------------------------

    def _provenance(
        self,
        call: ToolCall,
        scope_key: str,
        attempt_id: str,
        started: str,
        descriptor: ToolDescriptor | None,
        status: ToolOutcomeStatus,
        *,
        sandbox_profile: str = "none",
        egress_permitted: bool = False,
    ) -> ToolProvenance:
        return ToolProvenance(
            tool_name=call.tool_name,
            capability=(descriptor.capability.name if descriptor is not None else call.tool_name),
            status=status,
            sandbox_profile=sandbox_profile,
            egress_permitted=egress_permitted,
            scope_key=scope_key,
            idempotency_key=call.idempotency_key,
            deduplicated=False,
            attempt_id=attempt_id,
            started_at=started,
            finished_at=_now_iso(),
            schema_major=descriptor.schema_major if descriptor is not None else 1,
        )

    def _refusal(
        self,
        call: ToolCall,
        scope_key: str,
        attempt_id: str,
        started: str,
        status: ToolOutcomeStatus,
        reason: RefusalReason | None,
        *,
        descriptor: ToolDescriptor | None,
        egress_permitted: bool = False,
    ) -> ToolOutcome:
        """A refusal: no handler ran, no result, no fabricated success."""
        return ToolOutcome(
            status=status,
            executed=False,
            result=None,
            refusal_reason=reason,
            retry_class=RetryClass.NONE,
            provenance=self._provenance(
                call,
                scope_key,
                attempt_id,
                started,
                descriptor,
                status,
                sandbox_profile="none",
                egress_permitted=egress_permitted,
            ),
        )

    def _failure(
        self,
        call: ToolCall,
        scope_key: str,
        attempt_id: str,
        started: str,
        descriptor: ToolDescriptor,
        sandbox: SandboxProfile,
        egress_permitted: bool,
        status: ToolOutcomeStatus,
        retry_class: RetryClass,
        *,
        error_message: str,
    ) -> ToolOutcome:
        """A typed handler failure: attempted, but no result fabricated."""
        return ToolOutcome(
            status=status,
            executed=False,
            result=None,
            refusal_reason=None,
            retry_class=retry_class,
            error_message=error_message,
            provenance=self._provenance(
                call,
                scope_key,
                attempt_id,
                started,
                descriptor,
                status,
                sandbox_profile=sandbox.name,
                egress_permitted=egress_permitted,
            ),
        )

    def _audited(self, outcome: ToolOutcome, call: ToolCall) -> ToolOutcome:
        """Append the attempt to the audit and return the outcome."""
        self._audit.append(record_from_outcome(outcome, request_id=call.request_id))
        return outcome
