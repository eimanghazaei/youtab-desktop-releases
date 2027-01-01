"""Layer-1 feature-flag gate — must run BEFORE any persistence/dispatch work.

Per ROADMAP §13 ADD-3 + PHASE_07_U_DESIGN §11.2: the ``youtab_chat_enabled``
flag short-circuits the endpoint at the very first step. Flag default is
``False`` for every tenant (registered at ``app/cognitive/flags_registry.py:61``
in 7.U.1) — tenants must opt in before any chat traffic flows.

OWASP coverage:

* **A05 Security Misconfiguration.** New infrastructure ships off-by-default.
  No env-var trapdoor, no implicit-on for "test" tenants.
* **A09 Logging Failures.** Disabled-tenant short-circuit logs nothing
  (the 503 problem+json carries only ``type_slug`` and tenant-agnostic
  ``detail``; no tenant_id is logged here).
"""
from __future__ import annotations

from app.cognitive.feature_flags import is_flag_enabled
from app.core.problems import raise_problem


FLAG_NAME: str = "youtab_chat_enabled"
"""Canonical flag name — must match the entry registered in
``app/cognitive/flags_registry.py:61``."""


def assert_youtab_chat_enabled(tenant_id: str) -> None:
    """Raise HTTP 503 problem+json if ``youtab_chat_enabled`` is OFF.

    Must be called FIRST inside the route handler — before any DB read,
    before any executor lookup, before any expensive work. Mirrors the
    dormant-by-flag pattern used by ``cognitive_loop_enabled`` /
    ``cognitive_approval_enabled`` etc.
    """
    if not is_flag_enabled(tenant_id, FLAG_NAME):
        raise_problem(
            status=503,
            type_slug="youtab_chat/disabled",
            detail="youtab_chat is not enabled for this tenant",
        )
