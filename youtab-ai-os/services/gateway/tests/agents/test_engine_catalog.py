"""Consumer engine catalogue projection (Owner §2, §3 disclosure).

The gateway projects the engine's branded catalogue rows into the selector's
consumer shape, layering on Auto and the Owner ladder. Provider/model/endpoint
must never appear; an unreachable engine yields an honest empty catalogue.
"""

from __future__ import annotations

import json

from app.agents.engine_catalog import engine_catalog, engine_health

ROWS = [
    {
        "profile_id": "amour.v03",
        "public_label": "Amour v0.3",
        "display_name": "Amour",
        "display_version": "v0.3",
        "role": "conversational",
        "availability": "unavailable",
        "supported_modalities": ["text"],
    },
    {
        "profile_id": "eco.v01",
        "public_label": "Eco v.01",
        "display_name": "Eco",
        "display_version": "v.01",
        "role": "economy",
        "availability": "online",
        "supported_modalities": ["text"],
    },
]


def test_catalog_offers_auto_and_orders_by_ladder():
    cat = engine_catalog(ROWS)
    assert cat["default_mode"] == "auto"
    assert "auto" in cat["selection_modes"]
    labels = [e["public_label"] for e in cat["engines"]]
    # Eco precedes Amour because the Owner ladder is Eco -> Amour, regardless of
    # the order the engine returned them.
    assert labels.index("Eco v.01") < labels.index("Amour v0.3")


def test_catalog_reports_engine_availability_verbatim():
    cat = engine_catalog(ROWS)
    by_label = {e["public_label"]: e for e in cat["engines"]}
    assert by_label["Eco v.01"]["availability"] == "online"
    assert by_label["Eco v.01"]["eligible"] is True
    assert by_label["Amour v0.3"]["availability"] == "unavailable"
    assert by_label["Amour v0.3"]["eligible"] is False
    # Eco has a fallback (Amour is a later rung) only when that later rung is
    # online; here Amour is down, so Eco reports no available fallback.
    assert by_label["Eco v.01"]["fallback_available"] is False


def test_catalog_engine_id_is_profile_id():
    cat = engine_catalog(ROWS)
    by_label = {e["public_label"]: e for e in cat["engines"]}
    assert by_label["Eco v.01"]["engine_id"] == "eco.v01"


def test_catalog_is_provider_free():
    cat = engine_catalog(ROWS)
    blob = json.dumps(cat).lower()
    for token in ("deepseek", "ollama", "qwen", "openai", "gpt", "anthropic", "moonshot", "kimi"):
        assert token not in blob, f"provider/model token leaked: {token}"


def test_catalog_empty_when_engine_unavailable():
    cat = engine_catalog(None)
    assert cat["engines"] == []
    assert cat["default_mode"] == "auto"


def test_generic_youtab_agent_label_is_not_treated_as_a_leak():
    # The engine's generic label is literally "Youtab Agent"; the brand must not
    # trip the physical-identifier guard.
    rows = [
        {
            "profile_id": "generic",
            "public_label": "Youtab Agent",
            "display_name": "Youtab Agent",
            "role": "general",
            "availability": "online",
            "supported_modalities": ["text"],
        }
    ]
    cat = engine_catalog(rows)  # must not raise
    assert cat["engines"][0]["public_label"] == "Youtab Agent"


def test_health_is_booleans_only():
    h = engine_health(ROWS)
    by_label = {e["public_label"]: e for e in h["engines"]}
    assert by_label["Eco v.01"]["availability"] == "online"
    assert by_label["Amour v0.3"]["availability"] == "unavailable"
    # Only the three safe fields.
    assert set(h["engines"][0]) == {"engine_id", "public_label", "availability"}
