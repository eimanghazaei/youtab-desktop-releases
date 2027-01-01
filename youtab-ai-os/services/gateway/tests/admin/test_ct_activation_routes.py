"""Contract tests — the Owner surface over HTTP: reachable, and Owner-only.

The unit tests beside this file exercise the services directly. These exercise
the ROUTES, because a service that works and a route that reaches it are two
different claims, and the gap between them is where a panel silently 404s.

Two properties, both load-bearing:

* every path exists and is mounted (a 401 proves the route resolved; a 404
  would mean the router never reached the app);
* every path refuses a staff ``admin`` session, because ``require_role`` is
  exact-match and Owner is a different role, not "admin plus extras".
"""

from __future__ import annotations

import pytest
from app.auth.dependencies import get_current_user
from app.main import app
from fastapi.testclient import TestClient

#: Every Owner route the model-routing panel calls, with a body where the
#: method needs one. Enumerated rather than discovered, so a route that
#: disappears fails here instead of silently leaving a dead button.
OWNER_ROUTES: tuple[tuple[str, str, dict | None], ...] = (
    ("GET", "/v1/superadmin/engines/activation", None),
    ("GET", "/v1/superadmin/engines/moonshot.kimi_k3/activation", None),
    (
        "POST",
        "/v1/superadmin/engines/moonshot.kimi_k3/attest",
        {"state": "owner_authorization", "evidence_ref": "owner/probe", "apply": False},
    ),
    (
        "POST",
        "/v1/superadmin/engines/moonshot.kimi_k3/revoke",
        {"state": "enabled", "reason": "probe", "apply": False},
    ),
    ("GET", "/v1/superadmin/profiles", None),
    (
        "POST",
        "/v1/superadmin/profiles/amour.v03/rebind",
        {"primary_engine_id": "openai.gpt_4o_mini", "apply": False},
    ),
    ("POST", "/v1/superadmin/profiles/amour.v03/state", {"state": "enabled", "apply": False}),
    # Inventory, naming and order — the three the Owner asked to do from the
    # panel. Enumerated here for the same reason as the rest: a route that
    # disappears fails on this line instead of leaving a dead button.
    ("GET", "/v1/superadmin/engines/inventory", None),
    (
        "POST",
        "/v1/superadmin/engines/with-api",
        {
            "engine_id": "acme.probe",
            "provider_id": "acme",
            "model_id": "probe-1",
            "base_url": "https://api.acme.example/v1",
            "auth_env_var": "ACME_API_KEY",
            "apply": False,
        },
    ),
    (
        "PUT",
        "/v1/superadmin/engines/moonshot.kimi_k3/product-name",
        {"product_name": "Probe v1", "apply": False},
    ),
    ("POST", "/v1/superadmin/engines/moonshot.kimi_k3/remove", {"apply": False}),
    ("POST", "/v1/superadmin/engines/providers/acme/remove", {"apply": False}),
    ("PUT", "/v1/superadmin/engines/providers/acme/credential", {"api_key": "test-only"}),
    ("DELETE", "/v1/superadmin/engines/providers/acme/credential", None),
    ("GET", "/v1/superadmin/routing", None),
    (
        "PUT",
        "/v1/superadmin/routing",
        {
            "text_ladder": ["Eco v.01", "Amour v0.3", "Alpha v0.6"],
            "image_tier": "Homa",
            "heavy_image_tier": "Homa",
            "document_tier": "Pirouz v2.0",
            "apply": False,
        },
    ),
    # Which Engine does the thinking that is NOT chat. The routing pair above
    # orders the tier ladder and says nothing about these purposes.
    ("GET", "/v1/superadmin/engine-selection", None),
    (
        "PUT",
        "/v1/superadmin/engine-selection/inference",
        {"engine_id": "ollama.qwen3_5_9b", "apply": False},
    ),
    # ADR-0048 completion — the six surfaces added on the same Owner-only prefix.
    ("GET", "/v1/superadmin/engine-selection/availability", None),
    ("GET", "/v1/superadmin/engine-selection/effective", None),
    ("GET", "/v1/superadmin/engine-selection/versions", None),
    (
        "POST",
        "/v1/superadmin/engine-selection/rollback",
        {"target_version_id": "none", "apply": False},
    ),
    (
        "PUT",
        "/v1/superadmin/engine-selection/cognition/policy",
        {"reasoning_effort": "medium", "apply": False},
    ),
    (
        "PUT",
        "/v1/superadmin/engine-selection/inference/fallback",
        {"engine_ids": ["ollama.qwen3_5_9b"], "apply": False},
    ),
)


@pytest.fixture
def client(tmp_path, monkeypatch):
    """A client whose writes cannot reach a real journal or policy file."""
    monkeypatch.setenv("ENGINE_ACTIVATION_JOURNAL", str(tmp_path / "activation.jsonl"))
    # The selection policy resolves its path once, at import, so the module
    # attribute is what has to move — setting the environment variable here
    # would be read by nothing. Redirected for the same reason as the journal:
    # a route test that could write the real governance file would leave the
    # next test, and a developer's container, holding whatever it wrote.
    from app.core import engine_selection

    monkeypatch.setattr(
        engine_selection,
        "ENGINE_SELECTION_POLICY_PATH",
        tmp_path / "engine_selection.v1.json",
    )
    return TestClient(app)


def _as(role: str):
    """Override the auth dependency with a session carrying ``role``."""
    return lambda: {"user_id": "u1", "tenant_id": "_public", "role": role, "email": "x@y.z"}


@pytest.fixture
def as_staff():
    app.dependency_overrides[get_current_user] = _as("admin")
    yield
    app.dependency_overrides.pop(get_current_user, None)


@pytest.mark.parametrize(("method", "path", "body"), OWNER_ROUTES)
def test_ct_the_route_exists_and_is_authenticated(client, method, path, body) -> None:
    """401, never 404.

    The distinction is the entire point of this test. A 404 would mean the
    router never reached the app and the panel is calling into nothing — which
    is a failure mode that looks identical to "not signed in" from the browser.
    """
    response = client.request(method, path, json=body)
    assert response.status_code != 404, f"{method} {path} is not mounted"
    assert response.status_code in (401, 403), (
        f"{method} {path} answered {response.status_code} without a session — "
        "an Owner surface must never be anonymous"
    )


@pytest.mark.parametrize(("method", "path", "body"), OWNER_ROUTES)
def test_ct_a_staff_admin_is_refused_on_every_owner_route(
    client, as_staff, method, path, body
) -> None:
    """Owner is not "admin plus extras".

    ``require_role`` compares the role for equality with no hierarchy, so a
    staff session must be refused everywhere here. This is the property the
    /v1/superadmin/ prefix promises, checked rather than assumed.
    """
    response = client.request(method, path, json=body)
    assert response.status_code == 403, (
        f"{method} {path} answered {response.status_code} for a staff admin — "
        "the prefix promises the Owner and the guard must agree"
    )


def test_ct_the_owner_reaches_the_activation_overview(client, monkeypatch) -> None:
    """The read the panel opens with, end to end through the route."""
    app.dependency_overrides[get_current_user] = _as("super_admin")
    try:
        response = client.get("/v1/superadmin/engines/activation")
        assert response.status_code == 200
        payload = response.json()
        engines = {e["engine_id"]: e for e in payload["engines"]}

        # Capability and admission are reported separately — the distinction the
        # panel exists to make visible.
        assert engines["moonshot.kimi_k3"]["supports_image"] is False
        assert engines["openai.gpt_4o"]["supports_image"] is True
        assert all("routable" in e for e in payload["engines"])
        # Nothing is admitted against the temp journal, so this is also a check
        # that the overview reads the journal rather than the registry's
        # `enabled` field, which claims nothing about admission.
        assert all(e["routable"] is False for e in payload["engines"])
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_ct_the_owner_reaches_the_tier_bindings(client) -> None:
    """The second read: which engine answers as which tier."""
    app.dependency_overrides[get_current_user] = _as("super_admin")
    try:
        response = client.get("/v1/superadmin/profiles")
        assert response.status_code == 200
        profiles = {p["profile_id"]: p for p in response.json()["profiles"]}
        assert profiles["amour.v03"]["public_label"] == "Amour v0.3"
        assert profiles["amour.v03"][
            "candidate_engine_ids"
        ], "the panel needs legal alternatives to render its picker"
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_ct_a_refusal_reaches_the_operator_as_400_with_the_reason(client) -> None:
    """The governed path's own message is the most useful text on the screen.

    It names the missing prerequisite. Swallowing it into a generic 400 would
    leave the operator guessing which of seven states to attest next.
    """
    app.dependency_overrides[get_current_user] = _as("super_admin")
    try:
        response = client.post(
            "/v1/superadmin/engines/moonshot.kimi_k3/attest",
            json={"state": "enabled", "evidence_ref": "owner/x", "apply": True},
        )
        assert response.status_code == 400
        assert "requires" in response.json()["detail"]
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_ct_the_owner_reaches_the_routing_order(client) -> None:
    """The ladder, in order, with the position of each rung.

    Position 1 answers first — the direct answer to "which request goes to
    which model", which is the question this whole surface exists for.
    """
    app.dependency_overrides[get_current_user] = _as("super_admin")
    try:
        response = client.get("/v1/superadmin/routing")
        assert response.status_code == 200
        payload = response.json()
        rungs = payload["text_ladder"]
        assert [rung["position"] for rung in rungs] == list(range(1, len(rungs) + 1))
        assert rungs[0]["tier"] == "Eco v.01", "the cheapest rung answers first"
        # A rung nothing publishes is flagged rather than silently skipped.
        assert all("has_engine" in rung for rung in rungs)
        assert payload["available_tiers"], "the console needs options to render a picker"
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_ct_a_ladder_naming_a_tier_no_engine_publishes_is_refused(client) -> None:
    """Such a rung is skipped at every request, and nothing on screen says so.

    The Owner would set the order, watch traffic arrive one rung lower, and
    have no way to tell the two apart. Better to refuse at the click.
    """
    app.dependency_overrides[get_current_user] = _as("super_admin")
    try:
        response = client.put(
            "/v1/superadmin/routing",
            json={
                "text_ladder": ["Eco v.01", "Nonexistent Tier"],
                "image_tier": "Homa",
                "heavy_image_tier": "Homa",
                "document_tier": "Pirouz v2.0",
                "apply": True,
            },
        )
        assert response.status_code == 400
        assert "Nonexistent Tier" in response.json()["detail"]
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_ct_a_blind_tier_cannot_be_made_the_image_tier(client) -> None:
    """Sight is a fact about the engine and cannot be granted by policy.

    Putting a text-only tier on the image rung reproduces the original
    production failure exactly: the resolver injects, the executor builds
    ``image_url`` parts, every layer logs success, and the model answers as
    though nothing were attached.
    """
    app.dependency_overrides[get_current_user] = _as("super_admin")
    try:
        response = client.put(
            "/v1/superadmin/routing",
            json={
                "text_ladder": ["Eco v.01", "Amour v0.3", "Alpha v0.6"],
                "image_tier": "Amour v0.3",
                "heavy_image_tier": "Homa",
                "document_tier": "Pirouz v2.0",
                "apply": True,
            },
        )
        assert response.status_code == 400
        assert "image modality" in response.json()["detail"]
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_ct_a_substrate_name_is_refused_at_the_naming_route(client) -> None:
    """ADR-0020 Layer 1 holds at the boundary, not only in the service.

    This name becomes a tier the user sees, so a client-side check would be a
    suggestion.
    """
    app.dependency_overrides[get_current_user] = _as("super_admin")
    try:
        response = client.put(
            "/v1/superadmin/engines/moonshot.kimi_k2_7_code/product-name",
            json={"product_name": "DeepSeek Turbo", "apply": True},
        )
        assert response.status_code == 400
        assert "provider or model name" in response.json()["detail"]
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_ct_a_pasted_credential_is_refused_at_the_add_engine_route(client) -> None:
    """A05: the connections file is committed, so a key that reaches it has
    already leaked by the time anybody notices."""
    app.dependency_overrides[get_current_user] = _as("super_admin")
    try:
        response = client.post(
            "/v1/superadmin/engines/with-api",
            json={
                "engine_id": "acme.probe",
                "provider_id": "acme",
                "model_id": "probe-1",
                "base_url": "https://api.acme.example/v1",
                "auth_env_var": "sk-not-a-real-key",
                "apply": True,
            },
        )
        assert response.status_code == 400
        assert "NAME" in response.json()["detail"]
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_ct_owner_can_preview_tool_capability_without_activation(client) -> None:
    app.dependency_overrides[get_current_user] = _as("super_admin")
    try:
        response = client.post(
            "/v1/superadmin/engines/with-api",
            json={
                "engine_id": "probe.tool_model",
                "provider_id": "probe",
                "model_id": "tool-model",
                "base_url": "https://api.probe.example/v1",
                "auth_env_var": "PROBE_MODEL_KEY",
                "tool_calling": True,
                "tool_calling_evidence_ref": "pilot/qwen-tool-calls-20261016",
                "apply": False,
            },
        )
        assert response.status_code == 200
        assert response.json()["applied"] is False
        assert response.json()["engine_id"] == "probe.tool_model"
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_ct_tool_evidence_secret_is_refused_without_echo(client) -> None:
    app.dependency_overrides[get_current_user] = _as("super_admin")
    secret = "sk-" + "x" * 30
    try:
        response = client.post(
            "/v1/superadmin/engines/with-api",
            json={
                "engine_id": "probe.tool_model",
                "provider_id": "probe",
                "model_id": "tool-model",
                "base_url": "https://api.probe.example/v1",
                "auth_env_var": "PROBE_MODEL_KEY",
                "tool_calling": True,
                "tool_calling_evidence_ref": secret,
                "apply": False,
            },
        )
        assert response.status_code == 400
        assert secret not in response.text
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_ct_a_pasted_credential_is_refused_at_the_route(client) -> None:
    """A09 holds at the boundary, not only in the service.

    The journal is append-only, so a credential that reached it could not be
    removed without abandoning the audit trail.
    """
    app.dependency_overrides[get_current_user] = _as("super_admin")
    try:
        response = client.post(
            "/v1/superadmin/engines/moonshot.kimi_k3/attest",
            json={
                "state": "owner_authorization",
                "evidence_ref": "api_key=sk-not-a-real-key",
                "apply": True,
            },
        )
        assert response.status_code == 400
        assert "credential" in response.json()["detail"]
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_ct_the_owner_reaches_the_engine_selection(client) -> None:
    """The read behind the panel that says which Engine does the non-chat work.

    All cognitive purposes, always all of them: the four legacy runtime purposes
    plus the five ADR-0048 canonical ones. A surface that reported only the
    assigned ones would let purposes stay invisible while one looked configured.
    """
    app.dependency_overrides[get_current_user] = _as("super_admin")
    try:
        response = client.get("/v1/superadmin/engine-selection")
        assert response.status_code == 200
        payload = response.json()
        assert [entry["purpose"] for entry in payload["purposes"]] == [
            "agent_reasoning",
            "inference",
            "memory_reflection",
            "memory_importance",
            "reasoning",
            "embedding",
            "reranker",
            "multimodal",
            "voice",
            "verification",
            "memory_claim_extraction",
        ]
        # Nothing is admitted against the temp journal, so the picker is empty
        # and every purpose is refused — which is also a check that the surface
        # reads the journal rather than `enabled` in registry.v1.json.
        assert payload["assignable_engine_ids"] == []
        assert all(entry["servable"] is False for entry in payload["purposes"])
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_ct_an_unadmitted_engine_is_refused_at_the_selection_route(client) -> None:
    """The three gates hold at the boundary, not only in the command.

    ``ollama.qwen3_5_9b`` is a real Registry Engine with an executor bound, so
    the only thing standing between it and this assignment is the activation
    journal — which is empty here. Saving it would produce a green setting in
    the panel and a 503 at the next request.
    """
    app.dependency_overrides[get_current_user] = _as("super_admin")
    try:
        response = client.put(
            "/v1/superadmin/engine-selection/inference",
            json={"engine_id": "ollama.qwen3_5_9b", "apply": True},
        )
        assert response.status_code == 400
        assert "admitted" in response.json()["detail"]
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_ct_an_unknown_purpose_is_refused_at_the_selection_route(client) -> None:
    """A path segment is caller text, and ``extra="forbid"`` makes a near-miss fatal.

    The refusal names the legal four rather than 404-ing, because a typo'd
    purpose in this position is the same mistake as a typo'd key in the
    hand-edited file — and that one reads as "not assigned".
    """
    app.dependency_overrides[get_current_user] = _as("super_admin")
    try:
        response = client.put(
            "/v1/superadmin/engine-selection/memory-reflection",
            json={"engine_id": "ollama.qwen3_5_9b", "apply": False},
        )
        assert response.status_code == 400
        assert "memory_reflection" in response.json()["detail"]
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_ct_a_refused_selection_does_not_echo_the_value(client) -> None:
    """A09 at the boundary: this body is rendered, logged and screenshotted.

    The engine id arrives straight from a form field, so at the point it is
    refused it is unvalidated text that may be anything — including a
    credential pasted into the wrong box.
    """
    app.dependency_overrides[get_current_user] = _as("super_admin")
    # Deliberately NOT key-shaped. The property under test is that the
    # refusal echoes nothing the caller submitted, and any distinctive
    # value proves that; a realistic-looking credential committed to a
    # test file is a scanner finding, not a better test.
    pasted = "a-value-from-the-wrong-form-field"
    try:
        response = client.put(
            "/v1/superadmin/engine-selection/inference",
            json={"engine_id": pasted, "apply": True},
        )
        assert response.status_code == 400
        assert pasted not in response.text
    finally:
        app.dependency_overrides.pop(get_current_user, None)
