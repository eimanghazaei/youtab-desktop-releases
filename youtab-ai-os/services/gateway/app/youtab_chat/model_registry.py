"""Youtab branded model identity — the typed choke point.

ADR 0020 Layer 1 (operator-locked 2026-06-10) — Product Identity &
Two-Tier Architecture. This module is the **sole egress translation
point** for model-identity surfaces across the Youtab product.

Operator governing principle (verbatim):

    On EVERY user-reachable surface across the ENTIRE Youtab product
    — chat, agents, code (Layer 2 coding/PLC/ITO capabilities),
    automation, the displayed chat, the chat the user exports, API
    responses, SSE frames (text AND metadata AND envelope), error
    messages, HTTP response headers, history loads, any log or output
    the USER can access — ONLY "Youtab" may appear as the
    model/provider. NO underlying model name (Ollama, Gemma, Llama,
    Qwen, OpenAI, Anthropic, Claude, GPT, DeepSeek, Google, or ANY
    future provider) may be visible to the user through ANY path
    whatsoever.

Design decisions locked by operator decision documents
DOC-1 + DOC-2 + DOC-3 (2026-06-10):

* **Q-II = (C) typed choke point NOW.** Implement the value object
  as a runtime-enforcing Pydantic model (NOT a bare ``NewType``).
  Empirical CI finding: ``mypy`` runs but is permissive
  (``disallow_untyped_defs = false``, ``ignore_missing_imports =
  true``) — static enforcement alone is illusory. Runtime guard
  required.
* **Blocking condition (1) — sole-path construction.** Frozen
  Pydantic alone is illusory; the constructor still accepts arbitrary
  ``str`` fields. Therefore the value object's ``@model_validator``
  enforces ``construction_key is _FACTORY_KEY`` via identity
  comparison. Only :meth:`BrandedModelRef.brand` holds the sentinel
  in scope. Direct construction outside the factory raises.
* **Blocking condition (2) — FLAT wire shape preserved.**
  :func:`branded_ref_to_wire_fields` returns a 2-tuple
  ``(provider, name)`` of sibling strings, destined for
  ``ChatMessageOut.model_provider`` and ``ChatMessageOut.model_name``.
  Never a nested object. No schema bump.
* **Q1(a) lock.** Wire ``provider`` is always the branded string
  ``"youtab"`` for assistant rows (never the raw substrate provider).
* **Q2(a) lock.** DB persistence stays RAW (provenance preserved);
  egress translation happens at the boundary.
* **Q4(a) lock.** Rollback (e.g. ``qwen2.5-coder:14b`` →
  ``qwen3-coder:30b``) is a registry-only edit — zero migration.
* **Q5 lock.** Free-text error ``detail`` uses a branded generic
  message. PR-3 scope: the generic constant lives in this module
  then; for now PR-1 keeps it out.
* **Host-agnostic.** This module imports only stdlib + pydantic.
  It deliberately does NOT import anything from ``app.youtab_chat.*``
  or other app subpackages, so Layer 2 (agents, code/PLC,
  automation) can reuse the same primitive by import path — no
  rewrite, no chat-specific coupling.

Security mapping (OWASP):

* **A09 Information Disclosure** — closed structurally for the
  identity surface: raw provider/variant cannot reach the wire
  because :class:`BrandedModelRef` refuses to hold them.
* **A05 Misconfiguration** — closed for the registry: the only
  branded names in scope are :data:`BRANDED_NAMES`; the only branded
  provider is :data:`BRANDED_PROVIDER`. A typo cannot leak.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, Final

from app.engine_registry import get_engine_registry
from pydantic import BaseModel, ConfigDict, Field, model_validator

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Branded identifiers — the 4 Layer-1 names + branded provider.
# ---------------------------------------------------------------------------

# ADR-0020 Layer-1 amendment (2026-07-24) — per-model DISPLAY NAMES amended.
# See Architectureintake/DRAFT-ADR-0020-AMENDMENT-model-display-names.md.
# Format change: "Youtab" is dropped from per-model names (the brand stays at the
# PRODUCT level, not repeated inside each model name) and names carry a version so
# the engine behind a name can be swapped without renaming. This is an UPDATE, not
# a replacement: old values are recorded here + in git history; nothing is deleted.
# Owner-intended engines are noted, but RE-BINDING each name to its engine
# (Sonnet / Kimi / local Qwen 3.5) is the selection-model step and is gated by the
# admission amendment — _RAW_TO_BRANDED below is UNCHANGED by this rename.
YOUTAB_CORE_FAST: Final[str] = "Fast v.01"   # amended 2026-07-24; was "youtab-core-fast"
"""Display name for the fast tier (owner-intended engine: claude-sonnet-5).
Amended from "youtab-core-fast"."""

YOUTAB_PRO: Final[str] = "Eco v.01"          # amended 2026-07-24; was "youtab-pro"
"""Display name for the local/economic tier (owner-intended engine: local Ollama
Qwen 3.5 9B). Amended from "youtab-pro" (the tier the owner named "Home" -> "Eco")."""

YOUTAB_CODER: Final[str] = "Coder v.01"      # amended 2026-07-24; was "youtab-coder"
"""Display name for the coding tier (owner-intended engine: Moonshot Kimi K3).
Amended from "youtab-coder"."""

YOUTAB_REASONING: Final[str] = "youtab-reasoning"   # UNCHANGED by the 2026-07-24 amendment
"""Branded name for the deep-reasoning tier. Deliberately unchanged: Opus placement
is deferred (owner decides), and "the Brain is reasoning" is the identity Simorgh —
the One Brain, one layer ABOVE this registry — not a tier rename here."""

BRANDED_NAMES: Final[frozenset[str]] = frozenset(
    {YOUTAB_CORE_FAST, YOUTAB_PRO, YOUTAB_CODER, YOUTAB_REASONING}
)
"""Exhaustive set of branded model names the user may see.

These are product presentation categories, not Provider or Engine inventory.
Provider-specific ADRs are not required. Engine-to-category membership comes
from the versioned Engine Registry.
"""

BRANDED_PROVIDER: Final[str] = "youtab"
"""The ONLY provider string the user may see on assistant rows.

Q1(a) lock 2026-06-10: provider is ``"youtab"`` on the wire (NOT
``null``, NOT the raw substrate name).
"""

DEFAULT_BRANDED_NAME: Final[str] = YOUTAB_PRO
"""Fallback branded name when an unmapped raw pair is observed.

Chosen as :data:`YOUTAB_PRO` (display value ``"Eco v.01"`` after the
2026-07-24 amendment — the local/economic tier) because an unmapped
pair indicates a misconfigured or pre-release substrate where the
safest user-facing label is a neutral, low-cost tier. The internal
log (see :func:`to_branded_name`) captures the real provider+name
for ops triage. The reference is unchanged by the amendment; only
its display value changed.
"""


# ---------------------------------------------------------------------------
# Raw -> branded compatibility projection.
#
# The Engine Registry is authoritative. This mapping remains an immutable
# process-local projection so the existing typed egress choke point and flat
# wire contract do not change.
# ---------------------------------------------------------------------------

_RAW_TO_BRANDED: Final[Mapping[tuple[str, str], str]] = (
    get_engine_registry().legacy_brand_mappings()
)


# ---------------------------------------------------------------------------
# Translation helpers (pure functions; only side effect is log).
# ---------------------------------------------------------------------------


def to_branded_name(real_provider: str, real_name: str) -> str:
    """Translate a (raw_provider, raw_name) pair to a branded name.

    Returns the branded name from :data:`BRANDED_NAMES`. Unmapped
    pairs fall back to :data:`DEFAULT_BRANDED_NAME` and emit an
    internal-log warning carrying the real identifiers for ops
    triage. The warning is NEVER surfaced to the user.
    """
    pair = (real_provider, real_name)
    branded = _RAW_TO_BRANDED.get(pair)
    if branded is None:
        log.warning(
            "model_registry: unmapped raw pair provider=%r name=%r "
            "- falling back to %r. Add a _RAW_TO_BRANDED entry to "
            "remove this warning.",
            real_provider,
            real_name,
            DEFAULT_BRANDED_NAME,
        )
        return DEFAULT_BRANDED_NAME
    return branded


def to_branded_provider() -> str:
    """Return the branded provider string.

    Q1(a) lock: always :data:`BRANDED_PROVIDER` (``"youtab"``).
    Exists as a function for symmetry with :func:`to_branded_name`.
    """
    return BRANDED_PROVIDER


def is_known_raw_pair(real_provider: str, real_name: str) -> bool:
    """Return ``True`` iff the raw pair is in :data:`_RAW_TO_BRANDED`.

    Used by the regression suite (issue #239): when a new underlying
    model is added, the suite asserts the registry covers it BEFORE
    it can reach production.
    """
    return (real_provider, real_name) in _RAW_TO_BRANDED


# ---------------------------------------------------------------------------
# Typed choke point - the value object.
# ---------------------------------------------------------------------------

_FACTORY_KEY: Final[object] = object()
"""Module-private sentinel - identity-comparison-only.

NOT exported in ``__all__``. Only :meth:`BrandedModelRef.brand`
holds it. A forged ``object()`` instance from outside this module
CANNOT match ``is _FACTORY_KEY`` - that is the structural guarantee
behind blocking condition (1).
"""

_DIRECT_CONSTRUCTION_REJECTED: Final[str] = (
    "BrandedModelRef construction outside the brand() factory is "
    "forbidden - call BrandedModelRef.brand(real_provider=..., "
    "real_name=...) instead. Raw strings on the wire are structurally "
    "forbidden by ADR 0020 Layer 1."
)


class BrandedModelRef(BaseModel):
    """Branded projection of model identity - the typed choke point.

    DO NOT construct directly. Use :meth:`BrandedModelRef.brand`.

    Operator-locked guarantees (DOC-2 + DOC-3 Q-II):

    * **Sole-path construction.** The ``@model_validator`` checks
      ``self.construction_key is _FACTORY_KEY`` (identity). Only
      :meth:`brand` passes the real sentinel. Forged keys fail.
      Blocking condition (1).
    * **Frozen + extra="forbid".** Immutable; no field smuggling via
      ``model_validate`` of unknown keys.
    * **Value-space pin.** ``provider`` must equal
      :data:`BRANDED_PROVIDER`; ``name`` must be in
      :data:`BRANDED_NAMES`. Defence in depth.
    * **FLAT wire shape.** :func:`branded_ref_to_wire_fields` returns
      a 2-tuple ``(provider, name)``, destined for sibling string
      fields on the existing wire schema. NOT a nested object.
      Blocking condition (2).
    * **Host-agnostic.** Imports only stdlib + pydantic + module-
      local constants. Layer 2 (agents/code/automation) reuse by
      import path.

    Does NOT depend on mypy strict mode (empirical CI finding
    2026-06-10: ``ignore_missing_imports = true``,
    ``disallow_untyped_defs = false``). Guarantee holds at runtime
    regardless of CI type-checker configuration.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        protected_namespaces=(),
    )

    construction_key: Any = Field(
        ...,
        exclude=True,
        description=(
            "Sole-path-construction sentinel. Must be the module-"
            "private :data:`_FACTORY_KEY` (identity comparison). "
            "Excluded from serialisation by ``exclude=True`` so it "
            "cannot leak via ``model_dump`` / ``model_dump_json``."
        ),
    )
    provider: str = Field(
        ...,
        min_length=1,
        max_length=32,
        description="Branded provider. Pinned to BRANDED_PROVIDER.",
    )
    name: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Branded model name. Pinned to BRANDED_NAMES.",
    )

    @model_validator(mode="after")
    def _enforce_sentinel_and_branding(self) -> BrandedModelRef:
        """Runtime enforcement - three layers.

        Layer 1 (sentinel): the construction_key must be the literal
        module-private :data:`_FACTORY_KEY` object. Identity
        comparison (``is``). Forged ``object()`` instances fail here.

        Layer 2 (provider): the provider must be the exact branded
        constant. Raw substrate provider strings fail here.

        Layer 3 (name): the name must be in the branded frozenset.
        Raw model variants fail here.
        """
        if self.construction_key is not _FACTORY_KEY:
            raise ValueError(_DIRECT_CONSTRUCTION_REJECTED)
        if self.provider != BRANDED_PROVIDER:
            raise ValueError(
                f"BrandedModelRef.provider must be "
                f"{BRANDED_PROVIDER!r}, got {self.provider!r}. Raw "
                "provider names are forbidden on the wire by "
                "ADR 0020 Layer 1."
            )
        if self.name not in BRANDED_NAMES:
            raise ValueError(
                f"BrandedModelRef.name must be in "
                f"{sorted(BRANDED_NAMES)!r}, got {self.name!r}. Raw "
                "model names are forbidden on the wire by ADR 0020 "
                "Layer 1."
            )
        return self

    @classmethod
    def brand(
        cls,
        *,
        real_provider: str,
        real_name: str,
    ) -> BrandedModelRef:
        """Sole authorised construction path. Registry-driven.

        Args:
            real_provider: Raw substrate provider, e.g. ``"ollama"``.
            real_name: Raw model variant, e.g.
                ``"qwen2.5-coder:14b"``.

        Returns:
            A :class:`BrandedModelRef` carrying the branded
            projection. Unmapped raw pairs fall back via
            :func:`to_branded_name` to :data:`DEFAULT_BRANDED_NAME`
            with an internal-log warning (never surfaced to user).
        """
        return cls(
            construction_key=_FACTORY_KEY,
            provider=to_branded_provider(),
            name=to_branded_name(real_provider, real_name),
        )


# ---------------------------------------------------------------------------
# Flat wire-shape serialiser - blocking condition (2).
# ---------------------------------------------------------------------------


def branded_ref_to_wire_fields(
    ref: BrandedModelRef | None,
) -> tuple[str | None, str | None]:
    """Serialise a :class:`BrandedModelRef` to the FLAT wire shape.

    Returns a 2-tuple ``(provider, name)`` of sibling strings,
    suitable for the existing flat fields::

        ChatMessageOut.model_provider = provider
        ChatMessageOut.model_name     = name

    NEVER returns a nested object. NEVER bumps the schema. Blocking
    condition (2) is satisfied structurally: this is the ONLY shape
    the wire sees.

    Args:
        ref: A :class:`BrandedModelRef`, or ``None`` for non-
            assistant rows (user/system messages have no model
            identity).

    Returns:
        ``(provider, name)`` when ``ref`` is set; ``(None, None)``
        otherwise.
    """
    if ref is None:
        return None, None
    return ref.provider, ref.name


# ---------------------------------------------------------------------------
# Public exports. ``_FACTORY_KEY`` is deliberately EXCLUDED - it
# stays module-private. ``_DIRECT_CONSTRUCTION_REJECTED`` is also
# excluded (an internal error message, not part of the API).
# ---------------------------------------------------------------------------

__all__ = [
    # Branded constants (Layer 1 identifiers).
    "YOUTAB_CORE_FAST",
    "YOUTAB_PRO",
    "YOUTAB_CODER",
    "YOUTAB_REASONING",
    "BRANDED_NAMES",
    "BRANDED_PROVIDER",
    "DEFAULT_BRANDED_NAME",
    # Translation helpers.
    "to_branded_name",
    "to_branded_provider",
    "is_known_raw_pair",
    # Typed choke point.
    "BrandedModelRef",
    "branded_ref_to_wire_fields",
]
