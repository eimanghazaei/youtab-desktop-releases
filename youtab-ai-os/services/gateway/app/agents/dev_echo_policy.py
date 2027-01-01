"""Production policy for the in-gateway echo runtime (AR-PROD-01 architecture correction).

The authoritative agent executor is the **Youtab Agent Runtime engine**, reached
through :class:`AgentRuntimeConnector`. The in-gateway runtime in
``app/agents/runtime.py`` (echo/verified strategies) is retained ONLY as an
explicitly named **development/test adapter**. Per the Owner architecture
correction it must be:

* impossible to activate in production;
* never selected by automatic fallback (``/v1/agents`` fails closed to an honest
  ``NOT_CONFIGURED`` / ``RUNTIME_UNAVAILABLE`` / ``VERSION_MISMATCH`` instead — see
  ``engine_delegate``);
* clearly identified as non-production;
* covered by a production-policy test (``tests/agents/test_dev_echo_policy.py``).

:func:`is_dev_echo_enabled` is the ONE sanctioned check. Nothing in the product
request path calls the in-gateway executor as a fallback; this gate exists so
that any deliberate developer/test use of it is loud, opt-in, and structurally
impossible under a production environment.
"""

from __future__ import annotations

import os

#: Explicit, non-production opt-in. Even when set, it is ignored in production.
DEV_ECHO_ENV = "AGENT_RUNTIME_DEV_ECHO"


def _is_production() -> bool:
    """Authoritative production check — identical computation to
    ``Settings.is_production`` (``APP_ENV`` in {prod, production}) but read
    directly from the environment so this gate never depends on constructing
    the full settings object (which fail-closes on insecure production defaults).
    """
    return os.getenv("APP_ENV", "local").strip().lower() in {"prod", "production"}


def is_dev_echo_enabled() -> bool:
    """True only in a non-production env AND with the explicit opt-in set.

    Returns ``False`` unconditionally when ``APP_ENV`` is production — the flag
    cannot override the environment. This is the property the production-policy
    test pins.
    """
    if _is_production():
        return False
    return os.getenv(DEV_ECHO_ENV, "").strip().lower() in {"1", "true", "yes"}
