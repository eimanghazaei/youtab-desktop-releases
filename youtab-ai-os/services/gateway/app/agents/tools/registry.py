"""ADR-0047 — the production handler registry.

Binds ``tool_name → (descriptor, handler)`` and owns the capability
binding + versioning for the executor. This is the *handler* registry
that promotes the dormant catalog
(:class:`app.db.cognitive_agent_models.AgentToolRegistryRow`) into
runnable capability: the catalog names tools and risk classes; this
registry attaches the real callable, the sandbox/egress policy, and the
input/output schemas the executor enforces.

ND-10 (versioned tool registry): descriptors carry ``schema_major``.
Registering a descriptor whose major exceeds
:data:`SUPPORTED_SCHEMA_MAJOR` fails explicitly with
:class:`IncompatibleToolMajorError` — compatible tools keep working while an
unsupported major is rejected rather than silently accepted.
"""

from __future__ import annotations

import json
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from hashlib import sha256
from urllib.parse import urlsplit

from app.agents.tools.base import ToolHandler
from app.agents.tools.handlers.rag_search import handle_rag_search, registered_document_query
from app.agents.tools.models import (
    RESTRICTED_READONLY,
    EgressPolicy,
    RetryClass,
    ToolCapability,
    ToolDescriptor,
)
from app.cognitive.agents.models import ToolCategory, ToolRiskClass
from app.cognitive.agents.tool_registry import (
    ReadSourceBinding,
    ReadSourceRefused,
    get_read_source_in_session,
)
from app.cognitive.protocols.tenant_scope import TenantScope
from sqlalchemy.orm import Session

__all__ = [
    "IncompatibleToolMajorError",
    "IncompatibleToolMajor",
    "RegisteredTool",
    "SUPPORTED_SCHEMA_MAJOR",
    "ToolHandlerRegistry",
    "build_default_registry",
    "default_registry",
    "register_read_source",
]

SUPPORTED_SCHEMA_MAJOR: int = 1
"""The highest descriptor major this executor build understands."""


class IncompatibleToolMajorError(ValueError):
    """Raised when a descriptor's ``schema_major`` is unsupported."""


@dataclass(frozen=True)
class RegisteredTool:
    descriptor: ToolDescriptor
    handler: ToolHandler


class ToolHandlerRegistry:
    """A name → handler map with versioned, capability-bound descriptors."""

    def __init__(self) -> None:
        self._by_name: dict[str, RegisteredTool] = {}

    def register(self, descriptor: ToolDescriptor, handler: ToolHandler) -> None:
        """Bind a handler to a descriptor.

        Rejects an unsupported major explicitly (ND-10) and refuses a
        duplicate registration so a later import cannot silently shadow
        a control-bearing descriptor.
        """
        if descriptor.schema_major > SUPPORTED_SCHEMA_MAJOR:
            raise IncompatibleToolMajorError(
                f"tool {descriptor.tool_name!r} declares schema_major="
                f"{descriptor.schema_major}, but this executor supports "
                f"<= {SUPPORTED_SCHEMA_MAJOR}"
            )
        if descriptor.tool_name in self._by_name:
            raise ValueError(f"tool already registered: {descriptor.tool_name!r}")
        self._by_name[descriptor.tool_name] = RegisteredTool(descriptor, handler)

    def get(self, tool_name: str) -> RegisteredTool | None:
        return self._by_name.get(tool_name)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._by_name))

    def __contains__(self, tool_name: object) -> bool:
        return tool_name in self._by_name


def register_read_source(
    registry: ToolHandlerRegistry,
    *,
    db_factory: Callable[[], Session],
    scope: TenantScope,
    tool_name: str,
    version: str,
    reader: Callable[[ReadSourceBinding, str, str], Awaitable[dict]] | None = None,
) -> None:
    """Bind one validated catalog source; an enforcing network boundary is still required."""
    if reader is None:
        from app.agents.tools.handlers.registered_read_transport import registered_https_reader

        reader = registered_https_reader()
    with db_factory() as db:
        admitted = get_read_source_in_session(
            db, scope=scope, tool_name=tool_name, version=version
        )
    origin = urlsplit(admitted.origin)
    destination = f"{origin.hostname}:{origin.port or 443}"

    async def handle(ctx):
        if set(ctx.arguments) != {"operation_id", "entity_id"}:
            raise ReadSourceRefused("read_source_arguments_invalid")
        with db_factory() as db:
            current = get_read_source_in_session(
                db, scope=ctx.scope, tool_name=tool_name, version=version
            )
        if current != admitted:
            raise ReadSourceRefused("read_source_binding_changed")
        path = current.path_for(
            ctx.arguments["operation_id"], ctx.arguments["entity_id"]
        )
        credential = os.environ.get(current.credential_env) if current.credential_env else ""
        if current.public_reference is None and not credential:
            raise ReadSourceRefused("read_source_credential_unavailable")
        try:
            result = await reader(current, path, credential)
        except Exception:
            raise ReadSourceRefused("read_source_fetch_failed") from None
        if (not isinstance(result, dict)
                or set(result) != ({"observation", "source_receipt_sha256", "verified", "provenance"}
                                   if current.public_reference is not None else {"observation", "source_receipt_sha256", "verified"})
                or result.get("verified") is not False):
            raise ReadSourceRefused("read_source_receipt_invalid")
        observation = result.get("observation")
        digest = sha256(
            json.dumps(observation, sort_keys=True, default=str).encode()
        ).hexdigest()
        if not isinstance(observation, dict) or result.get("source_receipt_sha256") != digest:
            raise ReadSourceRefused("read_source_receipt_invalid")
        return result

    registry.register(
        ToolDescriptor(
            tool_name=tool_name,
            capability=ToolCapability(name=tool_name, auth_required=True),
            category=ToolCategory.NETWORK,
            risk_class=ToolRiskClass.MEDIUM,
            sandbox=RESTRICTED_READONLY,
            egress=EgressPolicy(
                requires_network=True,
                allowed_destinations=frozenset({destination}),
            ),
            timeout_s=20.0,
            accepts_idempotency_key=False,
            description="Read a registered business source operation within the caller scope.",
        ),
        handle,
    )


# ---------------------------------------------------------------------------
# Canonical seeds — real handlers for the safe, low-risk tools.
# ---------------------------------------------------------------------------

RAG_SEARCH_DESCRIPTOR = ToolDescriptor(
    tool_name="rag.search",
    capability=ToolCapability(name="rag.search", auth_required=True),
    category=ToolCategory.MEMORY_OP,
    risk_class=ToolRiskClass.LOW,
    sandbox=RESTRICTED_READONLY,
    egress=EgressPolicy(requires_network=False),
    timeout_s=10.0,
    idempotent=True,
    default_retry_on_error=RetryClass.RETRYABLE,
    schema_major=1,
    description=(
        "Retrieve indexed knowledge relevant to a query within the "
        "caller's tenant scope. Read-only, no egress."
    ),
)


def build_default_registry() -> ToolHandlerRegistry:
    """A fresh registry with the canonical safe tools bound.

    Kept a factory (not a module global) so tests get an isolated
    registry and the executor default cannot be mutated across runs.
    """
    reg = ToolHandlerRegistry()
    reg.register(RAG_SEARCH_DESCRIPTOR, handle_rag_search)
    return reg


_DEFAULT: ToolHandlerRegistry | None = None


def default_registry() -> ToolHandlerRegistry:
    """Process-wide default registry (lazy singleton)."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = build_default_registry()
    return _DEFAULT


# ---------------------------------------------------------------------------
# Backward-compatibility aliases (pre-#551 public names).
#
# The canonical names carry the ``Error`` suffix (ruff N818 / PEP 8). The
# historical names below are retained INDEFINITELY as aliases bound to the
# exact same class object: ``Old is NewError`` is True, so old imports keep
# resolving and ``except Old`` catches an instance raised as ``NewError`` and
# vice versa. Do not remove these aliases.
# ---------------------------------------------------------------------------
IncompatibleToolMajor = IncompatibleToolMajorError
