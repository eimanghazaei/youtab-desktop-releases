"""TenantScope + CognitiveCapability — the two shapes every cognitive
operation crosses with.

``TenantScope`` is the tenancy + actor envelope every protocol method
accepts. The substrate refuses any operation whose scope does not match
the caller's authenticated identity. Mirrors :class:`app.memory.types.MemoryScope`
in spirit; lives separately so the cognitive substrate can be reasoned
about independently of the memory bus.

``CognitiveCapability`` is the tag the capability graph uses to register
a sibling. Read-only at runtime; mutated only via the manifest in
:mod:`app.cognitive.capability_graph`.
"""

from __future__ import annotations

from app.office.scope import WorkspaceScope
from pydantic import BaseModel, ConfigDict, Field


class TenantScope(BaseModel):
    """The tenancy + actor envelope every cognitive operation runs inside.

    Frozen by construction — once produced (typically by a request
    middleware), the scope cannot be mutated. Downstream consumers can
    derive a narrower scope but never a wider one.
    """

    model_config = ConfigDict(frozen=True)

    tenant_id: str = Field(..., min_length=1, max_length=64)
    user_id: str | None = Field(default=None, max_length=64)
    agent_id: str | None = Field(default=None, max_length=64)
    workspace: WorkspaceScope | None = None
    session_id: str | None = Field(default=None, max_length=64)
    customer_key_id: str | None = Field(default=None, max_length=64)
    request_trace_id: str | None = Field(default=None, max_length=64)


class CognitiveCapability(BaseModel):
    """Capability registration tag used by the capability graph.

    Each sibling declares its capability at the manifest level. The graph
    invariant check at module load time (``python -c "import app.cognitive"``)
    asserts every declared dependency resolves and no cycles exist.
    """

    model_config = ConfigDict(frozen=True)

    name: str = Field(..., min_length=1, max_length=64)
    version: str = Field(default="0.1.0", max_length=16)
    load_bearing: bool = Field(default=False)


__all__ = ["CognitiveCapability", "TenantScope"]
