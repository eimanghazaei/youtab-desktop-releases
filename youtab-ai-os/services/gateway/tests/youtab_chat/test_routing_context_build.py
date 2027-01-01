"""Unit tests for :func:`app.youtab_chat.routing.build_routing_context`.

Pins every drift footnote from PHASE_07_U_DESIGN §5.1 + the H4 lock:

* **J1** — six-tuple shape (not five), per ``models.py:226-256``.
* **J3** — ``request`` slot carries ``latest_user_content`` +
  ``model_dump()`` of every :class:`FileRef`.
* **J5** — ``BudgetEnvelope`` permissive placeholder until Phase 5.W.
* **J6** — ``task_class=TaskClass.CHAT`` hardcoded for Layer 1.
* **H4** — ``provider_health=()`` empty tuple, matching
  ``reason.py:109`` precedent.

These tests run zero HTTP / DB / network calls — pure Pydantic
construction of inputs + assertion on the helper's return value.
"""

from __future__ import annotations

from app.cognitive.model_router.models import (
    RoutingContext,
    SovereigntyPreference,
    TaskClass,
)
from app.youtab_chat.routing import build_routing_context
from app.youtab_chat.schemas import ChatMessageIn, FileRef


def _ct_user_dict() -> dict:
    """Build a minimal locked-shape user dict."""
    return {
        "user_id": "ct_user",
        "username": "ct_user",
        "role": "tenant_admin",
        "tenant_id": "ct_tenant_routing_test",
        "must_change_password": False,
        "mfa_enabled": False,
    }


def _ct_request(content: str | None = "ct_user_input", files=None) -> ChatMessageIn:
    return ChatMessageIn(content=content, files=files or [])


# ---------------------------------------------------------------------------
# Shape + type pins.
# ---------------------------------------------------------------------------


def test_ct_helper_returns_routing_context_instance() -> None:
    ctx = build_routing_context(user=_ct_user_dict(), request=_ct_request())
    assert isinstance(ctx, RoutingContext)


def test_ct_tenant_id_is_taken_from_user_dict() -> None:
    """A01: tenant_id is the dict-key form (not getattr)."""
    user = _ct_user_dict()
    ctx = build_routing_context(user=user, request=_ct_request())
    assert ctx.tenant_id == user["tenant_id"]


# ---------------------------------------------------------------------------
# J6 — task_class hardcoded for Layer 1.
# ---------------------------------------------------------------------------


def test_ct_task_class_is_chat_drift_j6() -> None:
    ctx = build_routing_context(user=_ct_user_dict(), request=_ct_request())
    assert ctx.task_class == TaskClass.CHAT


# ---------------------------------------------------------------------------
# Sovereignty + capability.
# ---------------------------------------------------------------------------


def test_ct_sovereignty_preference_is_local_preferred_default() -> None:
    ctx = build_routing_context(user=_ct_user_dict(), request=_ct_request())
    assert ctx.sovereignty_preference == SovereigntyPreference.LOCAL_PREFERRED


def test_ct_capability_required_includes_supports_streaming() -> None:
    """C3 acceptance precursor — Layer-1 needs SSE."""
    ctx = build_routing_context(user=_ct_user_dict(), request=_ct_request())
    assert "supports_streaming" in ctx.capability_required


# ---------------------------------------------------------------------------
# J5 — permissive budget placeholder.
# ---------------------------------------------------------------------------


def test_ct_budget_envelope_token_max_is_layer1_placeholder_j5() -> None:
    """Phase 5.W wires real caps; Layer-1 uses generous defaults."""
    ctx = build_routing_context(user=_ct_user_dict(), request=_ct_request())
    assert ctx.budget_envelope.token_max == 32_768


def test_ct_budget_envelope_latency_ms_is_layer1_placeholder_j5() -> None:
    ctx = build_routing_context(user=_ct_user_dict(), request=_ct_request())
    assert ctx.budget_envelope.latency_ms_max == 120_000


# ---------------------------------------------------------------------------
# H4 — provider_health=() empty tuple precedent.
# ---------------------------------------------------------------------------


def test_ct_provider_health_is_empty_tuple_h4_precedent() -> None:
    """Mirrors ``reason.py:109``. Phase 6.8 (task #42) owns the real
    snapshotter; Layer 1 reuses the established pattern."""
    ctx = build_routing_context(user=_ct_user_dict(), request=_ct_request())
    assert ctx.provider_health == ()


# ---------------------------------------------------------------------------
# J3 — request slot carries latest content + files via model_dump.
# ---------------------------------------------------------------------------


def test_ct_request_slot_carries_latest_user_content_drift_j3() -> None:
    ctx = build_routing_context(
        user=_ct_user_dict(), request=_ct_request(content="ct_unique_marker")
    )
    assert ctx.request["latest_user_content"] == "ct_unique_marker"


def test_ct_request_slot_handles_none_content_as_empty_string() -> None:
    """File-only message: ``content=None`` becomes ``''`` in the request
    slot so the selector classifier doesn't NPE."""
    ctx = build_routing_context(user=_ct_user_dict(), request=_ct_request(content=None))
    assert ctx.request["latest_user_content"] == ""


def test_ct_request_slot_carries_files_as_model_dump_drift_j3() -> None:
    files = [FileRef(file_id="ct_file_alpha"), FileRef(file_id="ct_file_beta")]
    ctx = build_routing_context(user=_ct_user_dict(), request=_ct_request(files=files))
    dumped = ctx.request["files"]
    assert isinstance(dumped, list)
    assert len(dumped) == 2
    assert dumped[0]["file_id"] == "ct_file_alpha"
    assert dumped[1]["file_id"] == "ct_file_beta"


def test_ct_request_slot_files_empty_when_no_files() -> None:
    ctx = build_routing_context(user=_ct_user_dict(), request=_ct_request(files=[]))
    assert ctx.request["files"] == []


# ---------------------------------------------------------------------------
# RoutingContext immutability — defense against in-flight mutation.
# ---------------------------------------------------------------------------


def test_ct_routing_context_is_frozen() -> None:
    """RoutingContext has ``model_config = ConfigDict(frozen=True)``;
    rebinding any field must raise."""
    from pydantic import ValidationError

    import pytest

    ctx = build_routing_context(user=_ct_user_dict(), request=_ct_request())
    with pytest.raises(ValidationError):
        ctx.tenant_id = "ct_overwritten"  # type: ignore[misc]
