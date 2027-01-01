"""Error → RFC 7807 mapping smoke for the Layer-1 chat endpoint.

Pins PHASE_07_U_DESIGN §6.2 mapping table verbatim:

| Exception                       | HTTP | type_slug                                   |
|---------------------------------|------|---------------------------------------------|
| ExecutorNotRegistered           | 501  | youtab_chat/executor-not-implemented        |
| NotImplementedYet(phase="6.8")  | 501  | youtab_chat/executor-not-implemented        |
| CloudRouteBlocked               | 403  | routing/cloud-blocked-by-sovereignty        |
| NoEligibleModel                 | 503  | routing/no-eligible-model                   |
| IncompleteRoutingContext        | 422  | routing/incomplete-context                  |
| BudgetEnvelopeExceeded          | 402  | routing/budget-envelope-exceeded            |
| CostAttributionRefused          | 402  | routing/cost-attribution-refused            |

OWASP A09: every error response carries only ``status`` +
``type_slug`` + ``detail`` (+ optional ``phase``); never URLs, bodies,
or stack traces. Pinned per-row by the matrix below.
"""

from __future__ import annotations

from typing import Callable

import pytest

from app.cognitive.model_router.errors import (
    BudgetEnvelopeExceeded,
    CloudRouteBlocked,
    CostAttributionRefused,
    IncompleteRoutingContext,
    NoEligibleModel,
)
from app.cognitive.protocols.errors import NotImplementedYet
from app.youtab_chat.executors.registry import ExecutorNotRegistered


def _ct_minimal_payload() -> dict:
    return {"schema_version": "1.0", "content": "ct_hello", "files": []}


# ---------------------------------------------------------------------------
# Constructor-shape helpers — one factory per cognitive error class.
#
# CloudRouteBlocked requires three positional args (tenant_id, provider,
# model_family per app/cognitive/model_router/errors.py:58-66) so direct
# parametrized instantiation breaks. Factories keep the test matrix uniform
# and respect each error's actual constructor signature.
# ---------------------------------------------------------------------------


def _ct_cloud_route_blocked() -> CloudRouteBlocked:
    return CloudRouteBlocked(
        tenant_id="ct_tenant_layer1",
        provider="openai",
        model_family="gpt_4o",
    )


def _ct_no_eligible_model() -> NoEligibleModel:
    return NoEligibleModel("ct_no_model_satisfies_constraints")


def _ct_incomplete_routing_context() -> IncompleteRoutingContext:
    return IncompleteRoutingContext(missing_field="task_class")


def _ct_budget_envelope_exceeded() -> BudgetEnvelopeExceeded:
    return BudgetEnvelopeExceeded("ct_envelope_breach")


def _ct_cost_attribution_refused() -> CostAttributionRefused:
    return CostAttributionRefused("ct_wallet_refused")


def _install_selector_raising_factory(factory: Callable[[], Exception]):
    """Install a stub selector whose ``select`` raises ``factory()``.

    Returns the dep callable so the test can uninstall via
    ``app.dependency_overrides.pop(get_model_selector, None)``.
    """
    from app.main import app
    from app.youtab_chat.deps import get_model_selector

    class _RaisingSelector:
        def select(self, ctx):  # noqa: ARG002
            raise factory()

    app.dependency_overrides[get_model_selector] = lambda: _RaisingSelector()
    return get_model_selector


def _uninstall(app_dep) -> None:
    from app.main import app

    app.dependency_overrides.pop(app_dep, None)


# ---------------------------------------------------------------------------
# Router-error rows.
# ---------------------------------------------------------------------------


def test_ct_cloud_route_blocked_maps_to_403(ct_test_client, ct_flag_on) -> None:
    """``CloudRouteBlocked(tenant_id, provider, model_family)`` → 403."""
    dep = _install_selector_raising_factory(_ct_cloud_route_blocked)
    try:
        response = ct_test_client.post(
            "/v1/youtab_chat/threads/ct_thread_1/messages",
            json=_ct_minimal_payload(),
        )
    finally:
        _uninstall(dep)
    assert response.status_code == 403
    body = response.json()
    assert body["type"].endswith("/routing/cloud-blocked-by-sovereignty")


def test_ct_no_eligible_model_maps_to_503(ct_test_client, ct_flag_on) -> None:
    dep = _install_selector_raising_factory(_ct_no_eligible_model)
    try:
        response = ct_test_client.post(
            "/v1/youtab_chat/threads/ct_thread_1/messages",
            json=_ct_minimal_payload(),
        )
    finally:
        _uninstall(dep)
    assert response.status_code == 503
    body = response.json()
    assert body["type"].endswith("/routing/no-eligible-model")


def test_ct_incomplete_routing_context_maps_to_422(ct_test_client, ct_flag_on) -> None:
    dep = _install_selector_raising_factory(_ct_incomplete_routing_context)
    try:
        response = ct_test_client.post(
            "/v1/youtab_chat/threads/ct_thread_1/messages",
            json=_ct_minimal_payload(),
        )
    finally:
        _uninstall(dep)
    assert response.status_code == 422
    body = response.json()
    assert body["type"].endswith("/routing/incomplete-context")


def test_ct_budget_envelope_exceeded_maps_to_402(ct_test_client, ct_flag_on) -> None:
    dep = _install_selector_raising_factory(_ct_budget_envelope_exceeded)
    try:
        response = ct_test_client.post(
            "/v1/youtab_chat/threads/ct_thread_1/messages",
            json=_ct_minimal_payload(),
        )
    finally:
        _uninstall(dep)
    assert response.status_code == 402
    body = response.json()
    assert body["type"].endswith("/routing/budget-envelope-exceeded")


def test_ct_cost_attribution_refused_maps_to_402(ct_test_client, ct_flag_on) -> None:
    dep = _install_selector_raising_factory(_ct_cost_attribution_refused)
    try:
        response = ct_test_client.post(
            "/v1/youtab_chat/threads/ct_thread_1/messages",
            json=_ct_minimal_payload(),
        )
    finally:
        _uninstall(dep)
    assert response.status_code == 402
    body = response.json()
    assert body["type"].endswith("/routing/cost-attribution-refused")


# ---------------------------------------------------------------------------
# Executor-missing rows.
# ---------------------------------------------------------------------------


def test_ct_executor_not_registered_maps_to_501(
    ct_test_client, ct_flag_on, ct_mock_selector
) -> None:
    """Cap-2's ``ExecutorNotRegistered`` → 501 ``executor-not-implemented``."""
    from app.main import app
    from app.youtab_chat.deps import get_executor_resolver

    def _raise(model_identity):  # noqa: ARG001
        raise ExecutorNotRegistered(provider="deepseek", variant="v4-flash")

    app.dependency_overrides[get_executor_resolver] = lambda: _raise
    try:
        response = ct_test_client.post(
            "/v1/youtab_chat/threads/ct_thread_1/messages",
            json=_ct_minimal_payload(),
        )
    finally:
        app.dependency_overrides.pop(get_executor_resolver, None)
    assert response.status_code == 501
    body = response.json()
    assert body["type"].endswith("/youtab_chat/executor-not-implemented")
    assert body.get("phase") == "6.8"


def test_ct_not_implemented_yet_maps_to_501(ct_test_client, ct_flag_on, ct_mock_selector) -> None:
    """Substrate ``NotImplementedYet`` → 501 (defense in depth path)."""
    from app.main import app
    from app.youtab_chat.deps import get_executor_resolver

    def _raise(model_identity):  # noqa: ARG001
        raise NotImplementedYet("openai executor not in Cap 2", phase="6.8")

    app.dependency_overrides[get_executor_resolver] = lambda: _raise
    try:
        response = ct_test_client.post(
            "/v1/youtab_chat/threads/ct_thread_1/messages",
            json=_ct_minimal_payload(),
        )
    finally:
        app.dependency_overrides.pop(get_executor_resolver, None)
    assert response.status_code == 501
    body = response.json()
    assert body["type"].endswith("/youtab_chat/executor-not-implemented")


# ---------------------------------------------------------------------------
# OWASP A09 — no information leak in the error responses.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("exc_factory", "expected_status"),
    [
        (_ct_cloud_route_blocked, 403),
        (_ct_no_eligible_model, 503),
        (_ct_budget_envelope_exceeded, 402),
        (_ct_cost_attribution_refused, 402),
    ],
)
def test_ct_error_body_carries_only_allowed_keys(
    ct_test_client, ct_flag_on, exc_factory, expected_status
) -> None:
    """The error body's whitelisted keys: ``type``, ``title``, ``status``,
    ``detail`` (+ optional ``phase``). Anything else is taxonomy drift."""
    dep = _install_selector_raising_factory(exc_factory)
    try:
        response = ct_test_client.post(
            "/v1/youtab_chat/threads/ct_thread_1/messages",
            json=_ct_minimal_payload(),
        )
    finally:
        _uninstall(dep)
    assert response.status_code == expected_status
    body = response.json()
    allowed = {"type", "title", "status", "detail", "phase"}
    leaked = set(body.keys()) - allowed
    assert not leaked, f"unexpected keys in problem body: {leaked!r}"


def test_ct_error_detail_does_not_leak_url_or_traceback(ct_test_client, ct_flag_on) -> None:
    """Detail string must be a short human message, not a URL or stack."""
    dep = _install_selector_raising_factory(_ct_no_eligible_model)
    try:
        response = ct_test_client.post(
            "/v1/youtab_chat/threads/ct_thread_1/messages",
            json=_ct_minimal_payload(),
        )
    finally:
        _uninstall(dep)
    detail = response.json().get("detail", "")
    assert "http://" not in detail.lower()
    assert "https://" not in detail.lower()
    assert "Traceback" not in detail
    assert "/v1/youtab_chat" not in detail
