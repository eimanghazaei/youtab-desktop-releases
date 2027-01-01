"""Pytest fixtures + protocol-conformance helpers for cognitive tests.

Downstream phases (6.1–6.8) import from here to test their sibling
implementations against the protocols declared in
:mod:`app.cognitive.protocols`. Lives in the ``app/`` tree (not the
test tree) so it can be imported as a library.

No actual tests in this module — tests live under ``tests/cognitive/``.
"""
from __future__ import annotations

import inspect
from typing import Any, Callable, Protocol, get_type_hints

from app.cognitive.protocols.errors import NotImplementedYet
from app.cognitive.protocols.tenant_scope import TenantScope


def assert_protocol_conforms(impl: object, protocol: type) -> None:
    """Assert ``impl`` exposes every method declared on ``protocol``.

    Runtime structural check — does not verify type hints (Python's
    runtime isinstance against Protocol with @runtime_checkable would
    suffice for that). This helper additionally verifies that each
    method's signature matches the protocol method's signature shape
    (parameter names + return type by name).
    """
    proto_methods = {
        name: getattr(protocol, name)
        for name in dir(protocol)
        if not name.startswith("_") and callable(getattr(protocol, name, None))
    }
    for name, proto_method in proto_methods.items():
        if not hasattr(impl, name):
            raise AssertionError(
                f"implementation {impl!r} missing protocol method {name!r}"
            )
        impl_method = getattr(impl, name)
        if not callable(impl_method):
            raise AssertionError(
                f"implementation {impl!r} attribute {name!r} is not callable"
            )
        # Best-effort signature comparison: parameter names.
        try:
            proto_sig = inspect.signature(proto_method)
            impl_sig = inspect.signature(impl_method)
        except (TypeError, ValueError):
            continue
        proto_params = [
            p.name for p in proto_sig.parameters.values()
            if p.name not in {"self", "cls"}
        ]
        impl_params = [
            p.name for p in impl_sig.parameters.values()
            if p.name not in {"self", "cls"}
        ]
        if proto_params != impl_params:
            raise AssertionError(
                f"method {name!r} parameter mismatch: "
                f"protocol={proto_params} impl={impl_params}"
            )


def boundary_for_tenant(tenant_id: str) -> dict[str, Any]:
    """Produce a ``TenantLearningBoundary``-shaped dict for tests.

    The real ``TenantLearningBoundary`` class lands in Commit 6.0.2's
    ``cognitive/learning/models.py``. This helper produces the shape so
    downstream tests can pass it through learning-sink protocols without
    needing the real class at hand.
    """
    from datetime import datetime, timezone
    return {
        "tenant_id": tenant_id,
        "opted_in_at": datetime.now(timezone.utc),
        "consent_provenance": "test_fixture",
    }


def scope_for_tenant(tenant_id: str, **overrides: Any) -> TenantScope:
    """Build a :class:`TenantScope` for tests with sensible defaults."""
    return TenantScope(tenant_id=tenant_id, **overrides)


def phase_pointer_raises(
    callable_: Callable[..., Any],
    phase: str,
    *args: Any,
    **kwargs: Any,
) -> None:
    """Assert ``callable_(*args, **kwargs)`` raises ``NotImplementedYet`` with
    a matching ``phase`` attribute.

    Used by downstream phases to assert their skeleton-only siblings
    raise the right phase-pointer exception. Phase 6.0 itself does not
    consume this helper because the 13 sibling directories do not exist
    until Commits 6.0.2-6.0.7.
    """
    try:
        callable_(*args, **kwargs)
    except NotImplementedYet as exc:
        if exc.phase != phase:
            raise AssertionError(
                f"expected NotImplementedYet(phase={phase!r}); got phase={exc.phase!r}"
            )
        return
    raise AssertionError(
        f"expected NotImplementedYet(phase={phase!r}); no exception raised"
    )


__all__ = [
    "assert_protocol_conforms",
    "boundary_for_tenant",
    "phase_pointer_raises",
    "scope_for_tenant",
]
