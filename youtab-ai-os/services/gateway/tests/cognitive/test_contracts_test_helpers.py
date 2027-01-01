"""Tests for :mod:`app.cognitive.contracts_test_helpers`."""

from __future__ import annotations

from typing import Protocol

import pytest

from app.cognitive.contracts_test_helpers import (
    assert_protocol_conforms,
    boundary_for_tenant,
    phase_pointer_raises,
    scope_for_tenant,
)
from app.cognitive.protocols.errors import NotImplementedYet
from app.cognitive.protocols.tenant_scope import TenantScope


# ---------------------------------------------------------------------------
# scope_for_tenant.
# ---------------------------------------------------------------------------


def test_scope_for_tenant_basic() -> None:
    scope = scope_for_tenant("tenant_a")
    assert isinstance(scope, TenantScope)
    assert scope.tenant_id == "tenant_a"
    assert scope.user_id is None


def test_scope_for_tenant_with_overrides() -> None:
    scope = scope_for_tenant(
        "tenant_a",
        user_id="user_1",
        request_trace_id="req_xyz",
    )
    assert scope.user_id == "user_1"
    assert scope.request_trace_id == "req_xyz"


# ---------------------------------------------------------------------------
# boundary_for_tenant.
# ---------------------------------------------------------------------------


def test_boundary_for_tenant_shape() -> None:
    b = boundary_for_tenant("tenant_a")
    assert b["tenant_id"] == "tenant_a"
    assert "opted_in_at" in b
    assert "consent_provenance" in b


# ---------------------------------------------------------------------------
# phase_pointer_raises.
# ---------------------------------------------------------------------------


def test_phase_pointer_raises_matches() -> None:
    def fake_unwired() -> None:
        raise NotImplementedYet(phase="6.4")

    phase_pointer_raises(fake_unwired, "6.4")  # must not raise


def test_phase_pointer_raises_mismatched_phase() -> None:
    def fake_unwired() -> None:
        raise NotImplementedYet(phase="6.4")

    with pytest.raises(AssertionError) as exc:
        phase_pointer_raises(fake_unwired, "6.5")
    assert "expected NotImplementedYet(phase='6.5')" in str(exc.value)


def test_phase_pointer_raises_no_exception() -> None:
    def fake_wired() -> None:
        return

    with pytest.raises(AssertionError) as exc:
        phase_pointer_raises(fake_wired, "6.4")
    assert "no exception raised" in str(exc.value)


# ---------------------------------------------------------------------------
# assert_protocol_conforms.
# ---------------------------------------------------------------------------


class _SampleProtocol(Protocol):
    def do_thing(self, x: int, y: str) -> bool: ...


class _GoodImpl:
    def do_thing(self, x: int, y: str) -> bool:
        return True


class _MissingMethodImpl:
    pass


class _WrongParamNamesImpl:
    def do_thing(self, a: int, b: str) -> bool:
        return True


def test_assert_protocol_conforms_passes() -> None:
    assert_protocol_conforms(_GoodImpl(), _SampleProtocol)


def test_assert_protocol_conforms_missing_method() -> None:
    with pytest.raises(AssertionError) as exc:
        assert_protocol_conforms(_MissingMethodImpl(), _SampleProtocol)
    assert "missing protocol method" in str(exc.value)


def test_assert_protocol_conforms_param_mismatch() -> None:
    with pytest.raises(AssertionError) as exc:
        assert_protocol_conforms(_WrongParamNamesImpl(), _SampleProtocol)
    assert "parameter mismatch" in str(exc.value)
