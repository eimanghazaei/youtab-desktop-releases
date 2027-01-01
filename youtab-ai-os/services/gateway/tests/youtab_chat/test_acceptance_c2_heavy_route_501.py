"""Phase 7.U Layer 1 — C2 acceptance smoke: heavy/cloud-route → 501.

Per ROADMAP §13 + PHASE_07_U_DESIGN §12.2, the C2 ready-when definition:

    A request that by-policy should route to a non-Ollama model is
    both routed by ``DefaultModelSelector.select()`` AND structurally
    consumed by the endpoint — but yields **HTTP 501** rather than a
    silent fallback to Ollama. The 501 IS the success condition for
    Layer 1; heavy-route execution is Phase 6.8 work.

Per design §12.2 final paragraph:

    Layer-1 behavior: path open + structurally consumed. **Heavy
    route doesn't work yet** — that's Phase 6.8. The 501 IS the
    success condition.

§12.2 assertions:
1. HTTP **501** (NOT a fallback to Ollama).
2. Response body ``type_slug: "youtab_chat/executor-not-implemented"``.
3. Response body ``phase: "6.8"``.
4. Router telemetry — ``select()`` was called and returned the non-
   Ollama decision (proves the path is consumed, not bypassed). We
   verify by introspecting the stub selector's call counter.
"""

from __future__ import annotations


def _ct_minimal_payload() -> dict:
    return {"schema_version": "1.0", "content": "ct_c2_question", "files": []}


def _install_non_ollama_selector_and_resolver():
    """Install (selector → non-ollama provider) + (resolver raising
    ExecutorNotRegistered for that provider). Returns the dep callables
    for the test to uninstall in its finally clause + the call counter."""
    from app.cognitive.model_router.models import (
        ModelFamily,
        ModelIdentity,
        RoutingDecision,
        SovereigntyClass,
    )
    from app.main import app
    from app.youtab_chat.deps import get_executor_resolver, get_model_selector
    from app.youtab_chat.executors.registry import ExecutorNotRegistered

    # Counter for §12.2 assertion 4 — proves select() was called.
    state = {"select_called": 0, "decision_returned": None}

    cloud_identity = ModelIdentity(
        provider="openai",
        family=ModelFamily.OPENAI,
        variant="gpt-4o",
    )
    cloud_decision = RoutingDecision(
        tenant_id="ct_tenant_layer1",
        provider="openai",
        model_identity=cloud_identity,
        sovereignty_class=SovereigntyClass.CLOUD,
        decision_reason="ct_c2_force_cloud_route",
    )

    class _CloudSelector:
        def select(self, ctx):  # noqa: ARG002
            state["select_called"] += 1
            state["decision_returned"] = cloud_decision
            return cloud_decision

    def _resolver_raising(model_identity):
        raise ExecutorNotRegistered(
            provider=model_identity.provider, variant=model_identity.variant
        )

    app.dependency_overrides[get_model_selector] = lambda: _CloudSelector()
    app.dependency_overrides[get_executor_resolver] = lambda: _resolver_raising
    return state


def _uninstall_overrides():
    from app.main import app
    from app.youtab_chat.deps import get_executor_resolver, get_model_selector

    app.dependency_overrides.pop(get_model_selector, None)
    app.dependency_overrides.pop(get_executor_resolver, None)


# ---------------------------------------------------------------------------
# §12.2 assertion 1 — HTTP 501 (not a silent Ollama fallback).
# ---------------------------------------------------------------------------


def test_ct_c2_non_ollama_provider_returns_501_not_silent_fallback(
    ct_test_client,
    ct_flag_on,
    ct_mock_message_repo_resolver,
) -> None:
    """Forbidden shortcut defense: when the selector returns a non-Ollama
    provider, the endpoint MUST surface 501 rather than silently routing
    to Ollama. The 501 IS the success condition for Layer 1."""
    _install_non_ollama_selector_and_resolver()
    try:
        response = ct_test_client.post(
            "/v1/youtab_chat/threads/ct_c2_thread/messages",
            json=_ct_minimal_payload(),
        )
    finally:
        _uninstall_overrides()
    assert response.status_code == 501, (
        f"C2 endpoint silently fell back instead of returning 501. "
        f"status={response.status_code} body={response.text[:200]!r}"
    )


# ---------------------------------------------------------------------------
# §12.2 assertion 2 — body carries ``type_slug = "youtab_chat/executor-not-implemented"``.
# ---------------------------------------------------------------------------


def test_ct_c2_response_body_carries_executor_not_implemented_type_slug(
    ct_test_client,
    ct_flag_on,
    ct_mock_message_repo_resolver,
) -> None:
    """The 501 problem document type_slug names the exact contract slot."""
    _install_non_ollama_selector_and_resolver()
    try:
        response = ct_test_client.post(
            "/v1/youtab_chat/threads/ct_c2_thread/messages",
            json=_ct_minimal_payload(),
        )
    finally:
        _uninstall_overrides()
    body = response.json()
    assert body["type"].endswith("/youtab_chat/executor-not-implemented")


# ---------------------------------------------------------------------------
# §12.2 assertion 3 — body carries ``phase: "6.8"``.
# ---------------------------------------------------------------------------


def test_ct_c2_response_body_carries_phase_six_eight(
    ct_test_client,
    ct_flag_on,
    ct_mock_message_repo_resolver,
) -> None:
    """The phase field tells the embedder exactly where the implementation
    lives. A future deploy that wires Phase 6.8 changes this surface
    semantically — making the pin worth having."""
    _install_non_ollama_selector_and_resolver()
    try:
        response = ct_test_client.post(
            "/v1/youtab_chat/threads/ct_c2_thread/messages",
            json=_ct_minimal_payload(),
        )
    finally:
        _uninstall_overrides()
    body = response.json()
    assert body.get("phase") == "6.8", (
        f"phase field is {body.get('phase')!r}, expected '6.8'. "
        "If Phase 6.8 has landed, update this test."
    )


# ---------------------------------------------------------------------------
# §12.2 assertion 4 — the stub selector was actually invoked (proves
# the path is consumed, not bypassed by a hardcoded shortcut).
# ---------------------------------------------------------------------------


def test_ct_c2_selector_was_actually_called_path_not_bypassed(
    ct_test_client,
    ct_flag_on,
    ct_mock_message_repo_resolver,
) -> None:
    """Forbidden-shortcut defense: even when the selector returns a
    non-Ollama provider, the endpoint MUST have CALLED select() first.
    A hardcoded Ollama bypass would not trigger this counter."""
    state = _install_non_ollama_selector_and_resolver()
    try:
        _ = ct_test_client.post(
            "/v1/youtab_chat/threads/ct_c2_thread/messages",
            json=_ct_minimal_payload(),
        )
    finally:
        _uninstall_overrides()
    assert state["select_called"] == 1, (
        f"selector.select() was called {state['select_called']} times — "
        "expected exactly 1. Endpoint may be bypassing the router "
        "(forbidden shortcut)."
    )
    assert state["decision_returned"] is not None
    assert state["decision_returned"].provider == "openai"
