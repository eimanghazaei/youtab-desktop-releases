"""Personality layer for the Phase 7.U Layer 1 chat surface.

Per ROADMAP §13: ``Host → Personality (model-independent) → Router →
swappable models``. The personality layer is **architecturally locked**
(must always exist; must remain model-independent; must never merge
into model weights). The CONTENT (current count, current bodies) is
upgradeable and expandable; the LAYER ITSELF is not removable.
Anti-shrink invariant per ROADMAP §13 line 743.

Cap 3 lands three operator-locked directives:

* :data:`D_PROOF_NOT_CLAIM` — "اثبات نه ادعا / proof not claim".
* :data:`D_OWASP_AWARE_CODEGEN` — OWASP-aware behaviour when writing
  code FOR THE USER.
* :data:`D_TONE_ADAPTATION` — detect-and-adapt to the user's
  conversational tone (formal / humorous / frustrated / casual /
  technical) without changing the substance of the response. Layer-1
  scope is in-context instruction only; runtime tone detection and
  user profiling are deferred to Layer 2.

These are exposed via :data:`BASELINE_DIRECTIVES`. The Layer-1 endpoint
(future Commit 7.U.3) will call :func:`prepend_system_directives` to
inject the directive content as a ``role="system"`` message at the
HEAD of the conversation history BEFORE the executor is invoked —
so the system context applies identically regardless of which
executor handles the call (Ollama today; Gemma 4 / DeepSeek / OpenAI
future).

ADD-1 module-boundary lock: imports only stdlib + pydantic + a
sibling module (:mod:`..schemas`). Zero host-specific imports. The
7.U.6 AST guard will pass cleanly.

Cap 3 scope: content + pure helper functions ONLY. The CALL of
:func:`prepend_system_directives` from the executor path is 7.U.3
work and is NOT in this commit.
"""
from __future__ import annotations

from .directives import (
    BASELINE_DIRECTIVES,
    CORE_DIRECTIVES,
    D_BRAND_IDENTITY,
    D_OWASP_AWARE_CODEGEN,
    D_PROOF_NOT_CLAIM,
    D_SIMORGH_LORE,
    D_TONE_ADAPTATION,
    EXTENDED_DIRECTIVES,
    Directive,
    select_directives,
)
from .injector import (
    build_system_directives_message,
    prepend_system_directives,
)

__all__ = [
    "BASELINE_DIRECTIVES",
    "CORE_DIRECTIVES",
    "EXTENDED_DIRECTIVES",
    "D_BRAND_IDENTITY",
    "D_OWASP_AWARE_CODEGEN",
    "D_PROOF_NOT_CLAIM",
    "D_SIMORGH_LORE",
    "D_TONE_ADAPTATION",
    "Directive",
    "build_system_directives_message",
    "prepend_system_directives",
    "select_directives",
]
