"""Consumer engine catalogue for the Agent Runtime product surface.

This is the Web OS engine selector's data source: the safe, provider-neutral
projection of *which product engines an agent may run on* (Auto, Eco, Amour, …),
each with honest availability.

Authority split (AR-PROD-01)
----------------------------
* **Availability and the roster** are the engine's to state. The Youtab Agent
  Runtime owns execution and holds the provider bindings and credentials, so it
  is the only layer that can honestly say whether ``Eco`` (local runtime) or
  ``Amour`` (an external provider) can serve a run right now. The gateway asks
  the engine (``GET /api/runtime/v1/engines`` via the connector) and never
  invents an availability.
* **Order** — which engine Auto attempts first — is the Owner's routing policy
  (:mod:`app.youtab_chat.routing_policy`), read live. Reordering the ladder in
  the console reorders Auto here with no code change.

This module performs no I/O: the route fetches the engine catalogue and passes
the rows in. It projects them into the consumer shape, layers on the Auto mode
and the ladder, and fails closed if anything leaks a physical identifier.

Disclosure (ADR-0020 Layer 1, OWASP A01/A09)
--------------------------------------------
Every field that crosses to a user is a branded product fact — display name,
role, modality, a boolean. Provider, model, engine id, endpoint, credential and
internal version never appear. The engine already guarantees this on its rows;
:func:`_assert_no_physical_identifiers` re-checks the assembled payload against
every provider/engine/model token the gateway registry knows, as defence in
depth.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from app.engine_registry import get_engine_registry
from app.youtab_chat.routing_policy import load_policy

log = logging.getLogger(__name__)

#: The recommended default selection mode. Auto attempts the cheapest capable
#: rung first and escalates by availability and task strength; ``manual`` pins
#: one product engine.
SELECTION_MODE_AUTO = "auto"
SELECTION_MODE_MANUAL = "manual"

AVAILABILITY_ONLINE = "online"
AVAILABILITY_UNAVAILABLE = "unavailable"

#: The consumer-safe fields we accept from an engine catalogue row. Anything the
#: engine sends outside this set is dropped rather than forwarded — a strict
#: allowlist so a future engine field cannot reach the browser without review.
_ROW_KEEP = (
    "profile_id",
    "public_label",
    "display_name",
    "display_version",
    "role",
    "availability",
    "supported_modalities",
)


def _project_row(row: dict[str, Any], *, ladder_index: dict[str, int]) -> dict[str, Any]:
    label = str(row.get("public_label") or "")
    availability = str(row.get("availability") or AVAILABILITY_UNAVAILABLE)
    online = availability == AVAILABILITY_ONLINE
    modalities = row.get("supported_modalities") or ["text"]
    return {
        # profile_id is the catalogue's own key and the id the selector echoes
        # back on a run; it is provider-free by construction.
        "engine_id": row.get("profile_id"),
        "public_label": label,
        "display_name": row.get("display_name"),
        "display_version": row.get("display_version"),
        "role": row.get("role"),
        "availability": AVAILABILITY_ONLINE if online else AVAILABILITY_UNAVAILABLE,
        "eligible": online,
        "supported_modalities": [str(m) for m in modalities],
        # A rung has a fallback if any cheaper-than-last later rung is online.
        # Auto uses it; a manual pick does not silently fall through.
        "ladder_position": ladder_index.get(label),
        "selection_modes": [SELECTION_MODE_MANUAL],
    }


def engine_catalog(engine_rows: list[dict[str, Any]] | None) -> dict[str, Any]:
    """The Agent Runtime engine selector's catalogue — dynamic and provider-free.

    ``engine_rows`` is the engine's ``GET /engines`` payload (or ``None`` when
    the engine is not configured/unreachable, which yields an honest empty
    catalogue rather than a fabricated one). Auto is always offered; the engines
    are exactly what the engine published, ordered by the Owner's ladder with any
    unlisted engines appended in the engine's own order.
    """
    rows = list(engine_rows or [])
    ladder = list(load_policy().text_ladder)
    ladder_index = {label: position for position, label in enumerate(ladder)}

    def _sort_key(row: dict[str, Any]) -> tuple[int, str]:
        label = str(row.get("public_label") or "")
        return (ladder_index.get(label, len(ladder)), label)

    projected = [
        _project_row(row, ladder_index=ladder_index) for row in sorted(rows, key=_sort_key)
    ]

    # fallback_available: for each engine, is any later (more capable) ladder rung
    # online? Derived here so the row does not need the whole list.
    online_labels = [p["public_label"] for p in projected if p["eligible"]]
    for view in projected:
        pos = view.get("ladder_position")
        if pos is None:
            view["fallback_available"] = False
            continue
        view["fallback_available"] = any(
            (ladder_index.get(label, -1) > pos) for label in online_labels
        )

    payload = {
        "selection_modes": [SELECTION_MODE_AUTO, SELECTION_MODE_MANUAL],
        "default_mode": SELECTION_MODE_AUTO,
        "auto": {
            "mode": SELECTION_MODE_AUTO,
            "recommended": True,
            "description": (
                "Attempts the most efficient capable engine first and moves to a "
                "stronger one when it is unavailable or the task needs it."
            ),
            "ladder": ladder,  # branded labels only — the same public strings
        },
        "engines": [
            {k: v for k, v in view.items() if k != "ladder_position"} for view in projected
        ],
    }
    _assert_no_physical_identifiers(payload)
    return payload


def engine_health(engine_rows: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Per-engine availability for the selector — booleans only, no diagnostics."""
    rows = list(engine_rows or [])
    engines = [
        {
            "engine_id": row.get("profile_id"),
            "public_label": row.get("public_label"),
            "availability": (
                AVAILABILITY_ONLINE
                if str(row.get("availability") or "") == AVAILABILITY_ONLINE
                else AVAILABILITY_UNAVAILABLE
            ),
        }
        for row in rows
    ]
    payload = {"engines": engines}
    _assert_no_physical_identifiers(payload)
    return payload


def _assert_no_physical_identifiers(payload: dict[str, Any]) -> None:
    """Fail closed if any assembled string leaks a physical identifier.

    Defence in depth over the engine's own guarantee: re-checks the payload
    against every provider/engine/model/variant/family token the gateway
    registry knows, the same shape as
    :meth:`LogicalProfileCatalogue._reject_physical_identifiers`.
    """
    registry = get_engine_registry()
    forbidden: set[str] = set()
    for provider in registry.snapshot.providers:
        forbidden.add(provider.provider_id.lower())
    for engine in registry.snapshot.engines:
        forbidden.update(
            {
                engine.engine_id.lower(),
                engine.model_id.lower(),
                engine.variant.lower(),
                engine.family.lower(),
                engine.provider_id.lower(),
            }
        )
    # The guard blocks THIRD-PARTY provider/model names, not Youtab's own brand.
    # ``youtab`` is a registry provider id and appears inside Youtab-branded
    # engine ids; the legitimate generic engine label is literally "Youtab
    # Agent", so a token carrying the brand is not a leak and must not trip.
    forbidden = {token for token in forbidden if token and "youtab" not in token}
    haystack = json.dumps(payload, ensure_ascii=False).lower()
    for token in forbidden:
        if token and token in haystack:
            raise RuntimeError(f"agent engine catalogue leaks the physical identifier {token!r}")


__all__ = [
    "AVAILABILITY_ONLINE",
    "AVAILABILITY_UNAVAILABLE",
    "SELECTION_MODE_AUTO",
    "SELECTION_MODE_MANUAL",
    "engine_catalog",
    "engine_health",
]
