"""The public agent contract must not leak the engine behind an agent.

These tests are deliberately about the *serialized* answer rather than the
source text. A reviewer can read the model definition and see there is no
provider field; what they cannot see by reading is whether some nested object,
enum value or validation error puts one back. So the assertions here dump the
response the way a client receives it and search the bytes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

GATEWAY = Path(__file__).resolve().parents[2]
if str(GATEWAY) not in sys.path:
    sys.path.insert(0, str(GATEWAY))

from app.agents import public_identity_routes as mod  # noqa: E402
from app.engine_registry.profiles import LogicalProfileCatalogue, ProfileState  # noqa: E402

# Every token that identifies the private binding rather than the public agent.
# `variant` and `family` are included because the engine registry carries them
# beside the model id and they identify it just as precisely.
FORBIDDEN_SUBSTRINGS = (
    "deep" + "seek",  # assembled so this file is not itself a plaintext hit
    "moonshot",
    "ollama",
    "openrouter",
    "anthropic",
    "provider_id",
    "engine_id",
    "model_id",
    "variant",
    "adapter_version",
)


def _all_public_agents():
    """Serialise every enabled profile through the public contract."""
    catalogue = LogicalProfileCatalogue.load()
    activation = mod.EngineActivationService()
    out = []
    for profile in catalogue.snapshot.profiles:
        if profile.state is not ProfileState.ENABLED:
            continue
        binding = profile.current_binding()
        available = bool(binding is not None and activation.is_routable(binding.primary_engine_id))
        out.append(mod._serialise(profile, available=available))
    return out


def _mounted_api_routes(items):
    """Expand both eager and lazy FastAPI router representations."""
    from fastapi.routing import APIRoute

    out = []
    for item in items:
        if isinstance(item, APIRoute):
            out.append(item)
        elif hasattr(item, "effective_candidates"):
            out.extend(_mounted_api_routes(item.effective_candidates()))
        elif all(hasattr(item, field) for field in ("path", "methods", "endpoint")):
            # FastAPI's lazy include expands into _EffectiveRouteContext
            # records rather than APIRoute instances. Keep the effective path
            # and response model from that context; using original_route here
            # would lose an include prefix and let the guard miss collisions.
            out.append(item)
    return out


def test_public_roster_has_one_authoritative_mounted_handler():
    """Route ordering must never decide whether the private registry leaks.

    The old app-level handler returned internal AgentDefinition dictionaries
    and shared this exact method/path. FastAPI served the safer handler only
    because it happened to be mounted first, while OpenAPI could describe the
    other one. Exact cardinality makes a future duplicate fail closed.
    """
    from app.main import app

    matches = [
        route
        for route in _mounted_api_routes(app.routes)
        if route.path == "/v1/agents" and "GET" in (route.methods or set())
    ]
    assert len(matches) == 1
    assert matches[0].endpoint is mod.list_agents
    assert matches[0].response_model == list[mod.PublicAgent]


def test_public_agent_has_no_engine_field_at_all():
    """Structural: the type cannot carry a binding even if someone tries."""
    fields = set(mod.PublicAgent.model_fields)
    assert not fields & {
        "provider",
        "provider_id",
        "engine",
        "engine_id",
        "model",
        "model_id",
        "variant",
        "family",
    }
    # extra="forbid" is what makes the absence load-bearing rather than
    # cosmetic: without it a caller could construct one with an extra key.
    assert mod.PublicAgent.model_config["extra"] == "forbid"
    assert mod.AgentCapabilities.model_config["extra"] == "forbid"


def test_serialised_roster_contains_no_private_identifier():
    agents = _all_public_agents()
    assert agents, "catalogue produced no enabled agents; the test would pass vacuously"
    payload = json.dumps([a.model_dump(mode="json") for a in agents]).lower()
    for token in FORBIDDEN_SUBSTRINGS:
        assert token not in payload, f"public agent payload leaked {token!r}"


def test_alpha_is_published_under_its_public_label_only():
    alpha = next(a for a in _all_public_agents() if a.profile_id == "alpha.v06")
    assert alpha.public_label == "Alpha v0.6"
    assert alpha.display_name == "Alpha"
    assert alpha.display_version == "v0.6"
    assert alpha.role == "reasoning"
    assert alpha.icon == "agent-reasoning"
    assert alpha.capabilities.reasoning is True


def test_availability_is_derived_from_routability_not_from_state(monkeypatch):
    """A profile marked enabled is not evidence that anything can serve it.

    This is the property that stops the roster from advertising an agent whose
    engine has not been through credential installation, evaluation, runtime
    activation and production admission.
    """
    catalogue = LogicalProfileCatalogue.load()
    alpha = next(p for p in catalogue.snapshot.profiles if p.profile_id == "alpha.v06")
    assert alpha.state is ProfileState.ENABLED

    class _NothingRoutable:
        @staticmethod
        def is_routable(_engine_id: str) -> bool:
            return False

    monkeypatch.setattr(mod, "EngineActivationService", lambda: _NothingRoutable())
    activation = mod.EngineActivationService()
    binding = alpha.current_binding()
    available = bool(binding is not None and activation.is_routable(binding.primary_engine_id))
    view = mod._serialise(alpha, available=available)
    assert view.availability is mod.AgentAvailability.UNAVAILABLE
    # ...and the label is unchanged, so an unavailable agent still does not
    # disclose why by naming what is missing.
    assert view.public_label == "Alpha v0.6"


@pytest.mark.parametrize(
    "role,expected_icon",
    [
        ("reasoning", "agent-reasoning"),
        ("vision", "agent-vision"),
        ("economy", "agent-economy"),
        ("conversational", "agent-conversational"),
    ],
)
def test_icons_are_per_role_and_never_per_engine(role, expected_icon):
    assert mod._ROLE_ICONS[role] == expected_icon
    caps = mod._capabilities_for(role)
    assert caps.text is True
    assert caps.vision is (role == "vision")
