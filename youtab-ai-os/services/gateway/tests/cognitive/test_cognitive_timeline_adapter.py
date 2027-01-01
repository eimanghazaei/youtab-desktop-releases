"""Phase 6.2.5 — adapter wire-through tests for cognitive/timeline/.

Asserts:

* The 8 capability functions are exported, async, and accept ``scope``
  as a keyword-only argument.
* Anti-shrink: exactly 8 functions in ``__all__``.
* No raw ``tenant_id`` parameter on any function (tenancy must flow
  through ``TenantScope`` only).
"""

from __future__ import annotations

import inspect

import pytest

from app.cognitive.timeline import adapter


_EXPECTED_ADAPTER_FUNCS: tuple[str, ...] = (
    "append_event",
    "declare_deadline",
    "mark_unresolved",
    "query_events",
    "upcoming_deadlines",
    "unresolved_items",
    "resolve_causal_links_for",
    "infer_new_causal_links",
)


@pytest.mark.parametrize("name", _EXPECTED_ADAPTER_FUNCS)
def test_adapter_function_exported(name: str) -> None:
    """Each of the 8 capability functions is exported via __all__."""
    assert hasattr(adapter, name), f"adapter missing function: {name}"
    assert name in adapter.__all__


@pytest.mark.parametrize("name", _EXPECTED_ADAPTER_FUNCS)
def test_adapter_function_is_async(name: str) -> None:
    """All adapter functions are async."""
    fn = getattr(adapter, name)
    assert inspect.iscoroutinefunction(fn), f"adapter function {name!r} must be async"


@pytest.mark.parametrize("name", _EXPECTED_ADAPTER_FUNCS)
def test_adapter_function_accepts_scope_kwarg(name: str) -> None:
    """Every adapter function accepts ``scope`` keyword-only argument."""
    fn = getattr(adapter, name)
    sig = inspect.signature(fn)
    assert "scope" in sig.parameters, f"adapter function {name!r} must accept ``scope`` keyword"


@pytest.mark.parametrize("name", _EXPECTED_ADAPTER_FUNCS)
def test_adapter_function_does_not_accept_raw_tenant_id(name: str) -> None:
    """Tenancy must flow through TenantScope only — no raw tenant_id."""
    fn = getattr(adapter, name)
    sig = inspect.signature(fn)
    assert "tenant_id" not in sig.parameters, (
        f"adapter function {name!r} must NOT accept raw tenant_id; "
        f"tenancy flows through TenantScope only"
    )


def test_adapter_function_count_is_8() -> None:
    """Anti-shrink: exactly 8 capability functions exported.

    The 8 functions correspond 1:1 to the Phase 6.0.2 protocol
    methods (3 writer + 3 reader + 2 causal). Adding a new bus
    capability requires updating this test + __all__ atomically."""
    assert len(_EXPECTED_ADAPTER_FUNCS) == 8
    exported = [n for n in adapter.__all__ if not n.startswith("_")]
    assert len(exported) == 8
