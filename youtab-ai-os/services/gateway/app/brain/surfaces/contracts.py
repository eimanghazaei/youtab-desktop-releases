"""Shared surface-admission contract for the One-Brain surface layer (ADR-0044).

ADR-0044 requires Chat, Agents and Voice to reach reasoning ONLY through the
Simorgh Brain boundary, each via a surface adapter with two properties this
module owns:

* **A trusted scope.** Every surface request carries a ``WorkspaceScope`` (the
  ADR-0039 trusted, server-derived authority) and *cannot widen it from client
  data*. :class:`SurfaceScope` is the memory-relevant projection of that
  authority — ``(tenant_id, user_id)`` — and is constructed only from
  authenticated state (:meth:`SurfaceScope.for_authenticated`) or from a
  resolved :class:`~app.office.scope.WorkspaceScope`
  (:meth:`SurfaceScope.from_workspace_scope`). A surface adapter derives the
  Brain :class:`~app.brain.contracts.Principal`, and therefore the memory
  namespace, from this object alone — never from the request body, the task
  text, or any other client-supplied field. That is the mechanism by which a
  client locator can never widen scope (ADR-0044 ND-09).

* **Explicit admission.** A surface may enter the boundary only through a
  :class:`SurfaceAdmission` record produced by :func:`admit_surface`, which
  refuses an engine adapter that does not positively declare that it performs
  inference. The production non-inference stub therefore can never satisfy
  admission on a surface path (ADR-0044 ND-08) — admission is a decision about
  a real inference engine, not a side effect of code being importable.

Keeping both shapes here — rather than in each adapter — is what lets a second
surface (Voice) extend the same contract instead of inventing a parallel one
(ADR-0044 ND-05, ND-10).
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

from app.brain.contracts import BRAIN_SCHEMA_VERSION, Principal
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:  # pragma: no cover - typing only
    from app.office.scope import WorkspaceScope


class SurfaceKind(str, Enum):
    """The closed set of surfaces that enter the Brain boundary.

    Data-driven on purpose (ADR-0044 ND-05): routing keys on this value and the
    scope, never on a hard-coded per-surface business branch. A new surface is a
    new member here plus its adapter, not an ``if surface == ...`` chain spread
    through the runtime.
    """

    CHAT = "chat"
    AGENT = "agent"
    VOICE = "voice"


class SurfaceAdmissionRefused(Exception):  # noqa: N818 - a refusal, not an error condition
    """A surface was not admitted to the Brain boundary.

    Raised when the engine that would serve the surface does not positively
    declare that it performs inference — the case ADR-0044 ND-08 forbids from
    ever answering on a surface path. Distinct from an engine *fault*: nothing
    broke, the boundary declined to admit a stub.
    """

    def __init__(self, *, surface: str, reason: str) -> None:
        self.surface = surface
        self.reason = reason
        super().__init__(f"surface {surface!r} not admitted to the Brain boundary: {reason}")


class SurfaceScope(BaseModel):
    """The trusted ``(tenant_id, user_id)`` a surface request enters under.

    The memory-relevant projection of the ADR-0039 ``WorkspaceScope``. It is
    frozen and constructed only from server-established authority, so the Brain
    namespace a surface derives from it is trusted by construction. The adapter
    never builds one from client data, which is what makes "a client locator
    cannot widen scope" (ND-09) a structural property rather than a promise.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(default=BRAIN_SCHEMA_VERSION)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    user_id: str = Field(..., min_length=1, max_length=64)

    @classmethod
    def for_authenticated(cls, *, tenant_id: str, user_id: str) -> SurfaceScope:
        """Build the scope from authenticated request state.

        The two ids must already be the authenticated caller's — the same
        ``user["tenant_id"]`` / ``user["user_id"]`` the route reads from the
        JWT-derived context, never a value taken from the request body.
        """

        return cls(tenant_id=tenant_id, user_id=user_id)

    @classmethod
    def from_workspace_scope(cls, scope: WorkspaceScope) -> SurfaceScope:
        """Project a resolved ADR-0039 ``WorkspaceScope`` onto the Brain's key.

        The full ``WorkspaceScope`` carries workspace, membership, epoch and
        capability authority a later work packet threads through the surfaces;
        the Brain's continuity key is ``(tenant_id, user_id)``, so that is what
        this projects. Because the source is already the trusted resolver's
        output, the projection is trusted too.
        """

        return cls(tenant_id=scope.tenant_id, user_id=scope.user_id)

    def principal(self, *, surface: SurfaceKind | str, session_id: str | None = None) -> Principal:
        """The Brain :class:`Principal` for this scope on ``surface``.

        ``surface`` is recorded on every memory the turn writes (provenance),
        and deliberately does *not* narrow retrieval — one brain recalls across
        surfaces (see :mod:`app.brain.memory_link`). The namespace is a function
        of this trusted scope, so it cannot be moved by client data.
        """

        return Principal(
            tenant_id=self.tenant_id,
            user_id=self.user_id,
            surface=surface.value if isinstance(surface, SurfaceKind) else surface,
            session_id=session_id,
        )


class SurfaceAdmission(BaseModel):
    """The durable record that a surface entered the Brain boundary.

    The ADR-0044 expand-only ``*_surface_admission.py`` migration persists this
    shape; the connection proofs exercise the in-process contract and the gate.
    ``engine_ref`` is provenance — which real inference engine backed the
    admission — never parsed to derive behaviour.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(default=BRAIN_SCHEMA_VERSION)
    surface: SurfaceKind
    tenant_id: str = Field(..., min_length=1, max_length=64)
    user_id: str = Field(..., min_length=1, max_length=64)
    engine_ref: str | None = Field(default=None, max_length=128)
    reason: str = Field(default="admitted", min_length=1, max_length=128)


def _adapter_performs_inference(engine_adapter: object) -> bool:
    """Whether an engine adapter positively declares that it performs inference.

    Deferred import: the marker lives with the engine resolver, and importing it
    at module load would pull the executor stack into anything that only needs
    the surface contract.
    """

    from app.core.router import adapter_performs_inference

    return adapter_performs_inference(engine_adapter)


def admit_surface(
    *,
    surface: SurfaceKind,
    scope: SurfaceScope,
    engine_adapter: object | None = None,
    engine_ref: str | None = None,
) -> SurfaceAdmission:
    """Admit ``surface`` to the Brain boundary, or refuse.

    Admission is explicit and inference-gated: when an ``engine_adapter`` is
    supplied it must positively declare that it performs inference, so the
    production non-inference stub can never be admitted on a surface path
    (ADR-0044 ND-08). ``engine_adapter=None`` is used only where the engine is
    resolved later in the turn and admitted then; it still returns a record, so
    the caller cannot skip the gate silently.

    Returns a :class:`SurfaceAdmission`; raises :class:`SurfaceAdmissionRefused`
    when a stub is presented.
    """

    if engine_adapter is not None and not _adapter_performs_inference(engine_adapter):
        raise SurfaceAdmissionRefused(
            surface=surface.value,
            reason=(
                "engine adapter does not perform inference "
                f"({type(engine_adapter).__name__}); a non-inference stub cannot "
                "answer on a surface path"
            ),
        )
    return SurfaceAdmission(
        surface=surface,
        tenant_id=scope.tenant_id,
        user_id=scope.user_id,
        engine_ref=engine_ref,
        reason="admitted" if engine_adapter is not None else "admitted_pending_engine",
    )


__all__ = [
    "SurfaceAdmission",
    "SurfaceAdmissionRefused",
    "SurfaceKind",
    "SurfaceScope",
    "admit_surface",
]
