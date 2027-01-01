"""Server-side product-engine resolution for an Agent run.

The browser proposes a *mode* — Auto, or a pinned product engine — and this
module makes the authoritative decision about which product engine serves the
run and why. It is the Agent Runtime's ``/engine-selection/resolve``: resolution
happens on the server, never in the client, and never returns a provider, model
or endpoint.

Routing decision (Owner, 2026-08-26 — BINDING)
----------------------------------------------
The default mode is **Auto**, and the ONLY automatic order is **ECO → Amour**:

    Auto:  if ECO available -> ECO   else -> Amour   else -> fail closed
    ECO:   if ECO available -> ECO   else -> fail honestly (never Amour)
    Amour: -> Amour

* Auto ALWAYS selects ECO first while ECO is operationally available. Amour is
  chosen automatically **only** when ECO is genuinely unavailable. Task
  difficulty, prompt length, predicted quality, "Amour is stronger", a scoring
  model, an Agent's request for more reasoning, or a desire for speed **never**
  reroute Auto off a healthy ECO. The prior capability/strength start-rung is
  removed.
* **No third provider in the automatic chain.** Alpha (and any other profile) is
  not an implicit fallback after Amour. The agent Auto ladder is exactly the
  ECO→Amour pair; the caller passes it constrained.

Authority split (AR-PROD-01)
----------------------------
* **Order** is fixed ECO→Amour (above). **Availability** is the engine's to state
  — passed in as the engine catalogue rows (``GET /engines``). This module never
  probes a runtime or reads a journal; it decides *which* engine given honest
  availability it was handed. This is a pure function: no I/O, no globals mutated.

Honesty rules (fail-closed)
---------------------------
* **Auto** falls from ECO to Amour ONLY on availability. When neither is
  available, Auto returns ``available=False`` with no engine and the caller
  **fails closed** with an honest ``ENGINE_UNAVAILABLE`` — never an unspecified
  engine default.
* **A pinned engine never silently becomes another.** An explicit ECO that is
  unavailable returns ``available=False`` naming ECO; the caller refuses the run,
  it does not answer from Amour.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

log = logging.getLogger(__name__)

#: The consumer selection that means "let the platform choose". Case-insensitive.
SELECTION_AUTO = "auto"

# Owner routing-reason vocabulary. Stable, provider-neutral reason strings
# recorded on the run; never parsed to derive behaviour.
REASON_USER_SELECTION = "user_selection"
REASON_AVAILABILITY_FALLBACK = "availability_fallback"
REASON_ECO_PRIMARY = "eco_primary"
REASON_POLICY_DECISION = "policy_decision"
REASON_RETRY_FAILOVER = "retry_failover"
# Retained for backward compatibility only. Auto NO LONGER emits a capability
# reason — task strength/quality/length never reroutes a healthy ECO.
REASON_CAPABILITY_REQUIREMENT = "capability_requirement"

# Sanitized ECO-unavailability reasons (Owner §2). The granular cause is known
# server-side at the engine's availability probe; these are the provider-neutral
# codes a fallback may record. No Ollama/Qwen/IP/model/URL ever appears.
REASON_ECO_UNREACHABLE = "eco_unreachable"
REASON_ECO_TIMEOUT = "eco_timeout"
REASON_ECO_MODEL_UNAVAILABLE = "eco_model_unavailable"
REASON_ECO_CIRCUIT_OPEN = "eco_circuit_open"
REASON_ECO_CONFIGURATION_INVALID = "eco_configuration_invalid"
REASON_ECO_TARGET_MISMATCH = "eco_target_mismatch"

ECO_UNAVAILABLE_REASONS = frozenset(
    {
        REASON_ECO_UNREACHABLE,
        REASON_ECO_TIMEOUT,
        REASON_ECO_MODEL_UNAVAILABLE,
        REASON_ECO_CIRCUIT_OPEN,
        REASON_ECO_CONFIGURATION_INVALID,
        REASON_ECO_TARGET_MISMATCH,
    }
)

ROUTING_REASONS = frozenset(
    {
        REASON_USER_SELECTION,
        REASON_AVAILABILITY_FALLBACK,
        REASON_ECO_PRIMARY,
        REASON_POLICY_DECISION,
        REASON_RETRY_FAILOVER,
        REASON_CAPABILITY_REQUIREMENT,
    }
    | ECO_UNAVAILABLE_REASONS
)


class EngineSelectionError(ValueError):
    """A manual selection named a product engine the catalogue does not offer.

    Carries the branded value the caller sent, never an engine id or provider,
    because the message can reach a user surface.
    """


class ResolvedEngineSelection(BaseModel):
    """The authoritative product-engine decision for one run. Consumer-safe.

    Every field is a branded product fact or a boolean. ``engine_id`` is the
    profile id — the catalogue's own key, provider-free — so the whole object is
    safe to persist on the run and return to the browser.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: Profile id of the engine that will serve (the catalogue engine_id), or the
    #: requested one when unavailable. ``None`` when Auto found nothing available
    #: (the run then takes the engine default).
    engine_id: str | None = Field(default=None, max_length=64)
    #: The branded label the UI shows, e.g. ``"Amour v0.3"``.
    selected_engine: str | None = Field(default=None, max_length=96)
    selection_mode: str = Field(max_length=16)
    requested_engine: str | None = Field(default=None, max_length=96)
    routing_reason: str = Field(max_length=64)
    fallback_used: bool = False
    available: bool = True


def _index_rows(
    engines: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, bool], dict[str, str], dict[str, str]]:
    """Build (availability_by_label, label_by_id, id_by_label) from engine rows."""
    availability: dict[str, bool] = {}
    label_by_id: dict[str, str] = {}
    id_by_label: dict[str, str] = {}
    for row in engines:
        label = str(row.get("public_label") or "")
        pid = str(row.get("profile_id") or "")
        if not label:
            continue
        availability[label] = str(row.get("availability") or "") == "online"
        if pid:
            label_by_id[pid] = label
            id_by_label[label] = pid
    return availability, label_by_id, id_by_label


def resolve_engine_selection(
    *,
    requested_engine: str | None,
    engines: Sequence[Mapping[str, Any]],
    ladder: Sequence[str],
    prompt: str | None = None,
    has_image: bool = False,
    has_document: bool = False,
    has_archive: bool = False,
    is_retry: bool = False,
) -> ResolvedEngineSelection:
    """Resolve the product engine for one run. The authoritative decision.

    ``engines`` is the engine catalogue (rows with ``profile_id``/
    ``public_label``/``availability``); ``ladder`` is the constrained agent Auto
    ladder — exactly **ECO first, then Amour** — passed by the caller.

    Auto is availability-only: ECO whenever it is available, Amour ONLY when ECO
    is not. ``prompt``/``has_image``/``has_document``/``has_archive`` are accepted
    for signature stability but DO NOT influence Auto — task strength, quality,
    length or modality never reroute a healthy ECO (Owner routing decision).
    """
    availability, label_by_id, id_by_label = _index_rows(engines)
    ladder = list(ladder)

    mode, requested_label = _normalise_requested(requested_engine, label_by_id, set(availability))

    # ---- Auto: ECO first, Amour only if ECO unavailable -----------------
    if mode == SELECTION_AUTO:
        # Walk the constrained ladder in order (ECO, then Amour). The FIRST rung
        # is ECO; Auto stays on it whenever it is available. No strength/quality/
        # length/modality start-rung — availability is the only reason to move.
        selected = next((rung for rung in ladder if availability.get(rung)), None)

        if selected is None:
            # Neither ECO nor Amour is available. FAIL CLOSED: no engine pinned,
            # the caller refuses with an honest ENGINE_UNAVAILABLE. Never a hidden
            # engine default outside the authoritative catalogue.
            log.info("engine_selection mode=auto outcome=no_available_engine fail_closed")
            return ResolvedEngineSelection(
                engine_id=None,
                selected_engine=None,
                selection_mode=SELECTION_AUTO,
                requested_engine=None,
                routing_reason=REASON_POLICY_DECISION,
                fallback_used=False,
                available=False,
            )

        primary = ladder[0] if ladder else None
        fallback_used = selected != primary
        if fallback_used:
            reason = REASON_RETRY_FAILOVER if is_retry else REASON_AVAILABILITY_FALLBACK
        else:
            reason = REASON_ECO_PRIMARY
        return ResolvedEngineSelection(
            engine_id=id_by_label.get(selected),
            selected_engine=selected,
            selection_mode=SELECTION_AUTO,
            requested_engine=None,
            routing_reason=reason,
            fallback_used=fallback_used,
            available=True,
        )

    # ---- Manual pin -----------------------------------------------------
    assert requested_label is not None
    is_available = availability.get(requested_label, False)
    return ResolvedEngineSelection(
        engine_id=id_by_label.get(requested_label),
        selected_engine=requested_label,
        selection_mode="manual",
        requested_engine=requested_label,
        routing_reason=REASON_USER_SELECTION,
        fallback_used=False,
        available=is_available,
    )


def _normalise_requested(
    requested_engine: str | None,
    label_by_id: Mapping[str, str],
    label_set: set[str],
) -> tuple[str, str | None]:
    """Return ``(mode, requested_label)`` from a raw consumer selection.

    Accepts ``None``/``"auto"`` for Auto, a profile id or a public label for a
    manual pin. An unknown manual value is refused rather than silently
    downgraded to Auto — a pinned engine that the catalogue does not offer is a
    client error, not a routing decision.
    """
    if requested_engine is None or requested_engine.strip().lower() == SELECTION_AUTO:
        return SELECTION_AUTO, None
    raw = requested_engine.strip()
    if raw in label_by_id:
        return "manual", label_by_id[raw]
    if raw in label_set:
        return "manual", raw
    raise EngineSelectionError(f"unknown engine selection: {raw}")


#: Roles that define the agent Auto chain, in order: ECO first, then Amour.
#: Any other role (e.g. reasoning=Alpha) is deliberately NOT in the automatic
#: chain — it can only be reached by an explicit user pin, never as fallback.
_AGENT_AUTO_ROLES: tuple[str, ...] = ("economy", "conversational")


def agent_auto_ladder(engines: Sequence[Mapping[str, Any]]) -> list[str]:
    """The fixed agent Auto ladder — ECO (economy) then Amour (conversational).

    Built from the catalogue rows by ROLE, not by label position, so it tracks a
    rename/version bump of ECO or Amour and can NEVER pick up a third provider as
    an implicit fallback. This is the Owner routing decision expressed in data:
    Auto considers exactly these two, in this order.
    """
    label_by_role: dict[str, str] = {}
    for row in engines:
        role = str(row.get("role") or "").strip().lower()
        label = str(row.get("public_label") or "")
        if label and role and role not in label_by_role:
            label_by_role[role] = label
    return [label_by_role[r] for r in _AGENT_AUTO_ROLES if r in label_by_role]


def agent_auto_candidates(
    engines: Sequence[Mapping[str, Any]],
) -> list[tuple[str, str]]:
    """Ordered ``(public_label, engine_id)`` for every AVAILABLE Auto rung.

    The Auto ladder is ECO then Amour; this returns exactly those that the
    catalogue reports available, in order. It lets the caller DISPATCH each in
    turn: the catalogue's ``availability`` is a reachability/credential probe, so
    a rung can still be rejected at create-run (e.g. ECO with no model tag). When
    that happens the caller walks to the next candidate here instead of failing
    the whole Auto run — capability-preserving and never hard-coded to one
    engine.

    A rung with no ``engine_id`` (profile id) is DROPPED, never emitted as
    ``(label, None)``: forwarding ``engine=None`` would omit the field and run
    the engine's hidden default while the run claimed the labelled rung served
    it. Dropping it keeps Auto fail-closed — an exhausted ladder stays exhausted
    instead of silently succeeding on an unspecified engine.
    """
    availability, _label_by_id, id_by_label = _index_rows(engines)
    out: list[tuple[str, str]] = []
    for label in agent_auto_ladder(engines):
        if not availability.get(label):
            continue
        engine_id = id_by_label.get(label)
        if engine_id:
            out.append((label, engine_id))
    return out


def resolved_for_auto_rung(
    *, label: str, engine_id: str | None, fallback_used: bool
) -> ResolvedEngineSelection:
    """Build the resolved decision for the Auto rung that actually dispatched.

    Used when a higher rung was catalogue-available but rejected at create-run,
    so the run truthfully ran on a lower rung. ``fallback_used`` records that the
    primary was not the one served.
    """
    return ResolvedEngineSelection(
        engine_id=engine_id,
        selected_engine=label,
        selection_mode=SELECTION_AUTO,
        requested_engine=None,
        routing_reason=REASON_AVAILABILITY_FALLBACK if fallback_used else REASON_ECO_PRIMARY,
        fallback_used=fallback_used,
        available=True,
    )


def consumer_engine_selection(resolved: ResolvedEngineSelection) -> dict[str, Any]:
    """The run's engine decision, in the shape the browser and run detail show.

    Explicit allowlist so a future field added to the model does not cross to the
    UI without review.
    """
    return {
        "engine_id": resolved.engine_id,
        "selected_engine": resolved.selected_engine,
        "selection_mode": resolved.selection_mode,
        "requested_engine": resolved.requested_engine,
        "routing_reason": resolved.routing_reason,
        "fallback_used": resolved.fallback_used,
        "available": resolved.available,
    }


__all__ = [
    "REASON_AVAILABILITY_FALLBACK",
    "REASON_CAPABILITY_REQUIREMENT",
    "REASON_ECO_PRIMARY",
    "REASON_ECO_UNREACHABLE",
    "REASON_ECO_TIMEOUT",
    "REASON_ECO_MODEL_UNAVAILABLE",
    "REASON_ECO_CIRCUIT_OPEN",
    "REASON_ECO_CONFIGURATION_INVALID",
    "REASON_ECO_TARGET_MISMATCH",
    "ECO_UNAVAILABLE_REASONS",
    "REASON_POLICY_DECISION",
    "REASON_RETRY_FAILOVER",
    "REASON_USER_SELECTION",
    "ROUTING_REASONS",
    "SELECTION_AUTO",
    "EngineSelectionError",
    "ResolvedEngineSelection",
    "consumer_engine_selection",
    "resolve_engine_selection",
]
