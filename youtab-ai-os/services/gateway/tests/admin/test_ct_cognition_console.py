"""Owner mandate §7 — the cognition policy is reachable from the Owner console.

Removing a compiled ceiling only counts as *moving* it if somebody can set it at
runtime. These tests cover the console half: the read reports enough to edit
safely, the write previews before it applies, an illegal policy is refused with a
sentence rather than a Pydantic blob, and the surface is Owner-guarded.
"""

from __future__ import annotations

import logging

import pytest
from app.admin import cognition_service as cognition
from app.admin import engines_routes
from app.youtab_chat import cognition_policy
from app.youtab_chat.cognition_policy import CognitionPolicy, load_policy
from fastapi.routing import APIRoute


@pytest.fixture(autouse=True)
def _isolated_policy(tmp_path, monkeypatch):
    """Point the module at a temp file so no test writes the real policy."""
    target = tmp_path / "cognition.v1.json"
    monkeypatch.setattr(cognition_policy, "COGNITION_POLICY_PATH", target)
    return target


# ---------------------------------------------------------------------------
# Read.
# ---------------------------------------------------------------------------


def test_ct_read_reports_the_unset_state_as_unset() -> None:
    """The console must be able to say "no ceiling", not just show four levels.

    An unset selectable set and one that enumerates all four behave identically
    today and differently the moment a level joins the wire contract. Flattening
    absence into a list here would delete the distinction the mandate is about.
    """
    payload = cognition.get_policy()

    assert payload["selectable_reasoning_efforts"] is None
    assert payload["narrowed"] is False
    assert payload["effective_selectable"] == ["none", "low", "medium", "high"]
    assert payload["default_reasoning_effort"] == "none"


def test_ct_read_offers_the_vocabulary_for_a_picker() -> None:
    """A free-text field is how an unknown level reaches a provider parameter."""
    payload = cognition.get_policy()
    assert payload["available_reasoning_efforts"] == ["none", "low", "medium", "high"]


def test_ct_reset_means_remove_the_ceiling_not_restore_a_number() -> None:
    """POSITIVE CONTROL against a reset that reinstates a compiled default."""
    defaults = cognition.get_policy()["defaults"]
    assert defaults["selectable_reasoning_efforts"] is None
    assert defaults["default_reasoning_effort"] == "none"


# ---------------------------------------------------------------------------
# Write.
# ---------------------------------------------------------------------------


def test_ct_write_previews_by_default_and_touches_nothing(_isolated_policy) -> None:
    result = cognition.set_policy(
        default_reasoning_effort="high",
        selectable_reasoning_efforts=None,
        actor="owner@example.test",
    )

    assert result["applied"] is False
    assert result["current"]["default_reasoning_effort"] == "none"
    assert result["proposed"]["default_reasoning_effort"] == "high"
    assert not _isolated_policy.exists()
    assert load_policy().default_reasoning_effort == "none"


def test_ct_applied_write_is_persisted_and_audited(_isolated_policy, caplog) -> None:
    caplog.set_level(logging.WARNING)
    result = cognition.set_policy(
        default_reasoning_effort="medium",
        selectable_reasoning_efforts=None,
        actor="owner@example.test",
        apply=True,
    )

    assert result["applied"] is True
    assert _isolated_policy.exists()
    assert load_policy().default_reasoning_effort == "medium"

    assert "cognition_admin outcome=policy_updated" in caplog.text
    assert "owner@example.test" in caplog.text


def test_ct_the_owner_can_grant_more_deliberation_end_to_end(_isolated_policy) -> None:
    """The capability the two compiled locks removed, exercised through the console.

    Before Owner mandate §7 this was unreachable at any price: a schema validator
    coerced every level to "none" and an endpoint constant ignored the payload,
    so no console write could grant it.
    """
    cognition.set_policy(
        default_reasoning_effort="high",
        selectable_reasoning_efforts=None,
        actor="owner@example.test",
        apply=True,
    )
    # A turn that names nothing now deliberates.
    assert load_policy().resolve_reasoning_effort(None) == "high"
    # And a turn that names a level still gets the level it named.
    assert load_policy().resolve_reasoning_effort("low") == "low"


def test_ct_narrowing_is_recorded_as_narrowing(_isolated_policy) -> None:
    cognition.set_policy(
        default_reasoning_effort="none",
        selectable_reasoning_efforts=["none", "low"],
        actor="owner@example.test",
        apply=True,
    )
    payload = cognition.get_policy()
    assert payload["narrowed"] is True
    assert payload["selectable_reasoning_efforts"] == ["none", "low"]
    assert payload["effective_selectable"] == ["none", "low"]


def test_ct_narrowing_can_be_undone(_isolated_policy) -> None:
    """A ceiling that cannot be removed again is not configuration."""
    cognition.set_policy(
        default_reasoning_effort="none",
        selectable_reasoning_efforts=["none"],
        actor="owner@example.test",
        apply=True,
    )
    assert cognition.get_policy()["narrowed"] is True

    cognition.set_policy(
        default_reasoning_effort="none",
        selectable_reasoning_efforts=None,
        actor="owner@example.test",
        apply=True,
    )
    assert cognition.get_policy()["narrowed"] is False
    assert load_policy().resolve_reasoning_effort("high") == "high"


def test_ct_each_applied_write_advances_the_version(_isolated_policy) -> None:
    first = cognition.set_policy(
        default_reasoning_effort="low",
        selectable_reasoning_efforts=None,
        actor="a",
        apply=True,
    )
    second = cognition.set_policy(
        default_reasoning_effort="high",
        selectable_reasoning_efforts=None,
        actor="b",
        apply=True,
    )
    assert first["policy_version"] != second["policy_version"]


# ---------------------------------------------------------------------------
# Refusals — a sentence, not a Pydantic blob.
# ---------------------------------------------------------------------------


def test_ct_a_default_outside_the_narrowed_set_is_refused_readably() -> None:
    with pytest.raises(cognition.CognitionAdminError) as caught:
        cognition.set_policy(
            default_reasoning_effort="high",
            selectable_reasoning_efforts=["none", "low"],
            actor="owner@example.test",
        )
    message = str(caught.value)
    assert "selectable set" in message
    # The panel displays this string; a docs URL and a stack of field paths is
    # not an instruction a human can act on.
    assert "pydantic" not in message.lower()
    assert "\n" not in message


def test_ct_an_unknown_level_is_refused() -> None:
    with pytest.raises(cognition.CognitionAdminError):
        cognition.set_policy(
            default_reasoning_effort="ultra",
            selectable_reasoning_efforts=None,
            actor="owner@example.test",
        )


def test_ct_an_empty_narrowed_set_is_refused() -> None:
    """Empty is not how you say "no ceiling" — omitting the field is."""
    with pytest.raises(cognition.CognitionAdminError):
        cognition.set_policy(
            default_reasoning_effort="none",
            selectable_reasoning_efforts=[],
            actor="owner@example.test",
        )


def test_ct_a_refused_write_leaves_the_stored_policy_alone(_isolated_policy) -> None:
    cognition.set_policy(
        default_reasoning_effort="medium",
        selectable_reasoning_efforts=None,
        actor="owner@example.test",
        apply=True,
    )
    with pytest.raises(cognition.CognitionAdminError):
        cognition.set_policy(
            default_reasoning_effort="ultra",
            selectable_reasoning_efforts=None,
            actor="owner@example.test",
            apply=True,
        )
    assert load_policy().default_reasoning_effort == "medium"


# ---------------------------------------------------------------------------
# The surface itself.
# ---------------------------------------------------------------------------


def _cognition_routes() -> list[APIRoute]:
    return [
        route for route in engines_routes.cognition_router.routes if isinstance(route, APIRoute)
    ]


def test_ct_the_cognition_surface_is_owner_prefixed_and_owner_guarded() -> None:
    routes = _cognition_routes()
    assert routes, "the cognition router exposes no routes"
    for route in routes:
        assert route.path.startswith("/v1/superadmin/cognition")


def test_ct_both_a_read_and_a_write_exist() -> None:
    """A read-only surface would leave the ceiling unchangeable in practice."""
    methods = {method for route in _cognition_routes() for method in route.methods}
    assert "GET" in methods
    assert "PUT" in methods


def test_ct_the_router_is_mounted_on_the_application() -> None:
    """POSITIVE CONTROL: a router nobody includes is an unreachable surface.

    Read from the OpenAPI schema rather than by walking ``app.routes``: FastAPI
    0.141 nests included routers as ``_IncludedRouter`` objects, so an
    ``isinstance(route, APIRoute)`` filter over ``app.routes`` finds only the
    handlers declared directly on the app and silently reports every mounted
    router as missing. Same reasoning as
    ``tests/security/test_no_unauthenticated_routes.py``.
    """
    from app.main import app

    assert "/v1/superadmin/cognition" in app.openapi()["paths"]


def test_ct_the_surface_is_shut_to_an_anonymous_caller() -> None:
    """Behavioural proof of the guard — what an attacker actually experiences.

    A 404 here would mean unmounted; a 200 would mean the platform's reasoning
    default is world-writable. Both are the same test.
    """
    from app.main import app
    from fastapi.testclient import TestClient

    client = TestClient(app)
    assert client.get("/v1/superadmin/cognition").status_code in {401, 403}
    assert client.put(
        "/v1/superadmin/cognition",
        json={"default_reasoning_effort": "high", "apply": True},
    ).status_code in {401, 403}


def test_ct_the_write_body_carries_absence_as_absence() -> None:
    """POSITIVE CONTROL: the wire must be able to express "no ceiling".

    A body that defaulted this to a list could never say "unset", so the only
    reachable states would be narrowed ones.
    """
    body = engines_routes.CognitionPolicyBody(default_reasoning_effort="none")
    assert body.selectable_reasoning_efforts is None
    assert body.apply is False


def test_ct_the_contract_and_the_console_agree_on_the_shipped_default() -> None:
    """Two places name the default; a drift between them is a silent ceiling."""
    assert (
        cognition.get_policy()["defaults"]["default_reasoning_effort"]
        == CognitionPolicy().default_reasoning_effort
    )
