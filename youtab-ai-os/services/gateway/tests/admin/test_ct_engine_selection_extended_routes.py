"""Contract tests for the ADR-0048 completion routes — reachable, Owner-only, and
correct end to end.

The convention test in ``test_ct_activation_routes`` proves every one of these
paths is mounted and refuses a staff ``admin``. This file proves the other half:
a non-super_admin is refused server-side on the MUTATING routes, and the readback
and write chains behave through the route the way the service does directly.
"""

from __future__ import annotations

import json

import pytest
from app.auth.dependencies import get_current_user
from app.engine_registry.activation import GovernanceState
from app.engine_registry.contracts import OWNER_IDENTITY
from app.main import app
from fastapi.testclient import TestClient

TEXT_ENGINE = "ollama.qwen3_5_9b"
IMAGE_ENGINE = "openai.gpt_4o"

#: The mutating routes ADR-0048 adds. Each must be refused for a non-super_admin
#: BY THE SERVER, not merely hidden by a panel.
MUTATING_ROUTES: tuple[tuple[str, str, dict], ...] = (
    ("PUT", "/v1/superadmin/engine-selection/inference", {"engine_id": TEXT_ENGINE, "apply": True}),
    (
        "PUT",
        "/v1/superadmin/engine-selection/inference/fallback",
        {"engine_ids": [TEXT_ENGINE], "apply": True},
    ),
    (
        "PUT",
        "/v1/superadmin/engine-selection/cognition/policy",
        {"reasoning_effort": "high", "apply": True},
    ),
    ("POST", "/v1/superadmin/engine-selection/rollback", {"target_version_id": "x", "apply": True}),
)


def _attestation(engine_id: str, state: GovernanceState) -> str:
    return json.dumps(
        {
            "engine_id": engine_id,
            "state": state.value,
            "value": True,
            "actor": OWNER_IDENTITY,
            "recorded_at": "2026-08-18T00:00:00+00:00",
            "evidence_ref": "test/adr-0048-routes",
            "reason": "",
        },
        sort_keys=True,
    )


def _as(role: str):
    return lambda: {"user_id": "u1", "tenant_id": "_public", "role": role, "email": "x@y.z"}


@pytest.fixture
def selection_env(tmp_path, monkeypatch):
    """A client whose writes reach only a temp journal and policy file.

    Returns the client and an ``admit`` callable that writes a real activation
    journal admitting the named engines, so an end-to-end write has something the
    request path will actually resolve.
    """
    journal = tmp_path / "activation.jsonl"
    monkeypatch.setenv("ENGINE_ACTIVATION_JOURNAL", str(journal))
    monkeypatch.delenv("AI_PROVIDER", raising=False)

    from app.core import engine_selection

    monkeypatch.setattr(
        engine_selection,
        "ENGINE_SELECTION_POLICY_PATH",
        tmp_path / "engine_selection.v1.json",
    )

    def admit(*engine_ids: str) -> None:
        lines = [_attestation(e, s) for e in engine_ids for s in GovernanceState]
        journal.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    client = TestClient(app)
    try:
        yield client, admit
    finally:
        app.dependency_overrides.pop(get_current_user, None)


@pytest.mark.parametrize(("method", "path", "body"), MUTATING_ROUTES)
def test_a_non_super_admin_is_refused_server_side(selection_env, method, path, body) -> None:
    """An ``operator`` session — authenticated, but not the Owner — is refused.

    The guard is server-side: the enforcement is in the route dependency, not the
    UI, so calling the API directly cannot get past it.
    """
    client, _ = selection_env
    app.dependency_overrides[get_current_user] = _as("operator")
    response = client.request(method, path, json=body)
    assert response.status_code == 403, f"{method} {path} let a non-super_admin through"


def test_the_owner_reads_availability(selection_env) -> None:
    client, admit = selection_env
    admit(TEXT_ENGINE)
    app.dependency_overrides[get_current_user] = _as("super_admin")

    response = client.get("/v1/superadmin/engine-selection/availability")
    assert response.status_code == 200
    engines = {e["engine_id"]: e for e in response.json()["engines"]}
    assert engines[TEXT_ENGINE]["available"] is True
    assert "inference" in engines[TEXT_ENGINE]["eligible_purposes"]
    assert "embedding" not in engines[TEXT_ENGINE]["eligible_purposes"]
    # Defined and bound but not admitted -> not available.
    assert engines[IMAGE_ENGINE]["available"] is False


def test_the_owner_reads_effective_and_versions(selection_env) -> None:
    client, _ = selection_env
    app.dependency_overrides[get_current_user] = _as("super_admin")

    effective = client.get("/v1/superadmin/engine-selection/effective")
    assert effective.status_code == 200
    payload = effective.json()
    assert payload["policy_readable"] is True
    # Nothing assigned or admitted yet: every purpose is a visible refusal, no stub.
    assert all(row["servable"] is False for row in payload["purposes"])

    versions = client.get("/v1/superadmin/engine-selection/versions")
    assert versions.status_code == 200
    assert versions.json()["count"] == 0


def test_assign_version_and_rollback_end_to_end(selection_env) -> None:
    """The whole governed loop through the routes: assign, re-assign, roll back."""
    client, admit = selection_env
    admit(TEXT_ENGINE, IMAGE_ENGINE)
    app.dependency_overrides[get_current_user] = _as("super_admin")

    r1 = client.put(
        "/v1/superadmin/engine-selection/inference",
        json={"engine_id": TEXT_ENGINE, "apply": True},
    )
    assert r1.status_code == 200 and r1.json()["applied"] is True

    r2 = client.put(
        "/v1/superadmin/engine-selection/inference",
        json={"engine_id": IMAGE_ENGINE, "apply": True},
    )
    assert r2.status_code == 200 and r2.json()["applied"] is True

    versions = client.get("/v1/superadmin/engine-selection/versions").json()
    assert versions["count"] == 2
    v1_id = versions["versions"][0]["version_id"]

    # Effective now resolves to the second engine.
    eff = client.get("/v1/superadmin/engine-selection/effective").json()
    inference = {row["purpose"]: row for row in eff["purposes"]}["inference"]
    assert inference["engine_id"] == IMAGE_ENGINE

    # Roll back to the first version.
    rb = client.post(
        "/v1/superadmin/engine-selection/rollback",
        json={"target_version_id": v1_id, "apply": True},
    )
    assert rb.status_code == 200 and rb.json()["applied"] is True

    after = client.get("/v1/superadmin/engine-selection/versions").json()
    assert after["count"] == 3  # a NEW version, history not mutated
    eff2 = client.get("/v1/superadmin/engine-selection/effective").json()
    inference2 = {row["purpose"]: row for row in eff2["purposes"]}["inference"]
    assert inference2["engine_id"] == TEXT_ENGINE


def test_a_capability_mismatch_is_refused_through_the_route(selection_env) -> None:
    """Assigning a text-only engine to embedding is a 400, not a saved-but-dark row."""
    client, admit = selection_env
    admit(TEXT_ENGINE)
    app.dependency_overrides[get_current_user] = _as("super_admin")

    response = client.put(
        "/v1/superadmin/engine-selection/embedding",
        json={"engine_id": TEXT_ENGINE, "apply": True},
    )
    assert response.status_code == 400
    assert "embedding modality" in response.json()["detail"]


def test_set_cognition_through_the_route(selection_env) -> None:
    client, _ = selection_env
    app.dependency_overrides[get_current_user] = _as("super_admin")

    response = client.put(
        "/v1/superadmin/engine-selection/cognition/policy",
        json={"reasoning_effort": "high", "embedding_space_id": "space-v3", "apply": True},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["applied"] is True
    assert body["reasoning_effort_after"] == "high"

    eff = client.get("/v1/superadmin/engine-selection/effective").json()
    assert eff["reasoning_effort"] == "high"
    assert eff["embedding_space_id"] == "space-v3"


def test_an_unknown_reasoning_effort_is_refused_through_the_route(selection_env) -> None:
    client, _ = selection_env
    app.dependency_overrides[get_current_user] = _as("super_admin")

    response = client.put(
        "/v1/superadmin/engine-selection/cognition/policy",
        json={"reasoning_effort": "turbo", "apply": True},
    )
    assert response.status_code == 400
    assert "unknown reasoning effort" in response.json()["detail"]


def test_assignment_actor_is_recorded_from_authenticated_user(selection_env) -> None:
    """The authenticated user's identity must reach the policy history.

    Regression for the bug where set_selection() received ``actor`` from the
    HTTP route but did not forward it to run_assignment(), so every assignment
    written through the HTTP surface stored actor="unknown" in the immutable
    version history instead of the authenticated caller's identity.
    """
    client, admit = selection_env
    admit(TEXT_ENGINE)
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "u-regression",
        "tenant_id": "_platform",
        "role": "super_admin",
        "email": "regression-actor@test.example",
    }

    response = client.put(
        "/v1/superadmin/engine-selection/inference",
        json={"engine_id": TEXT_ENGINE, "apply": True},
    )
    assert response.status_code == 200
    assert response.json()["applied"] is True

    versions = client.get("/v1/superadmin/engine-selection/versions").json()
    assert versions["count"] == 1
    recorded_actor = versions["versions"][0]["actor"]
    # Before the fix run_assignment used its default actor="unknown" because
    # set_selection did not pass the kwarg. Verify the email now reaches the file.
    assert recorded_actor == "regression-actor@test.example", (
        f"actor was not forwarded to run_assignment; got {recorded_actor!r}"
    )
