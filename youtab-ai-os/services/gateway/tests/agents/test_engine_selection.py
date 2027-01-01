"""Server-side product-engine resolution (Owner routing decision 2026-08-26).

Pure-function tests: the resolver takes engine-reported availability + the fixed
agent Auto ladder (ECO -> Amour) and decides which product engine serves the run
and why. Auto is availability-only: ECO whenever available, Amour ONLY when ECO
is not, nothing else. No I/O, no DB.
"""

from __future__ import annotations

import pytest
from app.agents.engine_selection import (
    REASON_AVAILABILITY_FALLBACK,
    REASON_ECO_PRIMARY,
    REASON_RETRY_FAILOVER,
    REASON_USER_SELECTION,
    EngineSelectionError,
    agent_auto_ladder,
    consumer_engine_selection,
    resolve_engine_selection,
)

# A long prompt that, under the retired strength router, would have escalated.
LONG_PROMPT = "please " + ("analyse and refactor this large codebase " * 40)
HARD_PROMPT = "debug and optimise this very complex distributed system, think hard"


def _rows(eco="online", amour="online", alpha=None):
    """Catalogue rows as the engine reports them — carry role so the agent Auto
    ladder (built by role) resolves ECO=economy, Amour=conversational."""
    rows = [
        {
            "profile_id": "eco.v01",
            "public_label": "Eco v.01",
            "role": "economy",
            "availability": eco,
        },
        {
            "profile_id": "amour.v03",
            "public_label": "Amour v0.3",
            "role": "conversational",
            "availability": amour,
        },
    ]
    if alpha is not None:
        rows.append(
            {
                "profile_id": "alpha.v06",
                "public_label": "Alpha v0.6",
                "role": "reasoning",
                "availability": alpha,
            }
        )
    return rows


def _auto(rows, **kw):
    """Resolve Auto with the fixed agent ladder derived from the rows by role."""
    return resolve_engine_selection(
        requested_engine="auto", engines=rows, ladder=agent_auto_ladder(rows), **kw
    )


# --- the ladder is ECO -> Amour, by role, never Alpha ----------------------


def test_agent_auto_ladder_is_eco_then_amour_only():
    assert agent_auto_ladder(_rows(alpha="online")) == ["Eco v.01", "Amour v0.3"]
    # Alpha (reasoning) is excluded even when present and online.
    assert "Alpha v0.6" not in agent_auto_ladder(_rows(alpha="online"))


# --- Auto: ECO first while healthy, regardless of the task -----------------


def test_auto_eco_healthy_picks_eco():
    r = _auto(_rows(), prompt="hi")
    assert r.selection_mode == "auto"
    assert r.selected_engine == "Eco v.01" and r.engine_id == "eco.v01"
    assert r.available and not r.fallback_used
    assert r.routing_reason == REASON_ECO_PRIMARY


def test_auto_eco_healthy_difficult_task_still_eco():
    r = _auto(_rows(), prompt=HARD_PROMPT)
    assert r.selected_engine == "Eco v.01"
    assert not r.fallback_used
    assert r.routing_reason == REASON_ECO_PRIMARY


def test_auto_eco_healthy_long_prompt_still_eco():
    r = _auto(_rows(), prompt=LONG_PROMPT)
    assert r.selected_engine == "Eco v.01"
    assert not r.fallback_used


def test_auto_eco_healthy_agent_wants_reasoning_still_eco():
    # An attachment/image hint must not reroute a healthy ECO either.
    r = _auto(_rows(), prompt=HARD_PROMPT, has_image=True, has_document=True)
    assert r.selected_engine == "Eco v.01"
    assert not r.fallback_used


# --- Auto: Amour ONLY when ECO is unavailable ------------------------------


def test_auto_eco_unavailable_falls_back_to_amour():
    r = _auto(_rows(eco="unavailable"))
    assert r.selected_engine == "Amour v0.3" and r.engine_id == "amour.v03"
    assert r.available and r.fallback_used
    assert r.routing_reason == REASON_AVAILABILITY_FALLBACK


def test_auto_eco_unavailable_retry_reason():
    r = _auto(_rows(eco="unavailable"), is_retry=True)
    assert r.fallback_used and r.routing_reason == REASON_RETRY_FAILOVER


def test_auto_both_unavailable_fails_closed():
    r = _auto(_rows(eco="unavailable", amour="unavailable"))
    assert r.available is False
    assert r.engine_id is None and r.selected_engine is None
    assert not hasattr(r, "use_engine_default")


def test_auto_never_selects_alpha_even_when_it_is_the_only_one_up():
    # ECO and Amour down, Alpha up: Auto FAILS CLOSED — Alpha is not in the
    # automatic chain and must never be an implicit third fallback.
    r = _auto(_rows(eco="unavailable", amour="unavailable", alpha="online"))
    assert r.available is False
    assert r.selected_engine is None
    assert r.engine_id != "alpha.v06"


def test_auto_empty_catalogue_fails_closed():
    r = resolve_engine_selection(requested_engine="auto", engines=[], ladder=[], prompt="hi")
    assert r.available is False
    assert r.engine_id is None and r.selected_engine is None


# --- Explicit selections ---------------------------------------------------


def test_explicit_eco_available_is_user_selection():
    r = resolve_engine_selection(
        requested_engine="eco.v01", engines=_rows(), ladder=agent_auto_ladder(_rows())
    )
    assert r.selection_mode == "manual"
    assert r.selected_engine == "Eco v.01"
    assert r.available and not r.fallback_used
    assert r.routing_reason == REASON_USER_SELECTION


def test_explicit_eco_unavailable_fails_honestly_never_amour():
    r = resolve_engine_selection(
        requested_engine="Eco v.01",
        engines=_rows(eco="unavailable"),
        ladder=agent_auto_ladder(_rows()),
    )
    assert r.selection_mode == "manual"
    assert r.selected_engine == "Eco v.01"  # names ECO, never swaps to Amour
    assert r.available is False and r.fallback_used is False


def test_explicit_amour_uses_amour():
    r = resolve_engine_selection(
        requested_engine="Amour v0.3", engines=_rows(), ladder=agent_auto_ladder(_rows())
    )
    assert r.selection_mode == "manual"
    assert r.selected_engine == "Amour v0.3" and r.engine_id == "amour.v03"
    assert r.available


def test_unknown_manual_selection_raises():
    with pytest.raises(EngineSelectionError):
        resolve_engine_selection(
            requested_engine="Nope v9", engines=_rows(), ladder=agent_auto_ladder(_rows())
        )


# --- Isolation + non-leakage ----------------------------------------------


def test_resolver_is_pure_no_cross_call_state():
    # One tenant reporting ECO down must not affect the next call's decision:
    # the resolver is a pure function of the rows it is handed.
    down = _auto(_rows(eco="unavailable"))
    up = _auto(_rows())
    assert down.selected_engine == "Amour v0.3"
    assert up.selected_engine == "Eco v.01"


def test_consumer_projection_is_provider_free():
    proj = consumer_engine_selection(_auto(_rows()))
    assert set(proj) == {
        "engine_id",
        "selected_engine",
        "selection_mode",
        "requested_engine",
        "routing_reason",
        "fallback_used",
        "available",
    }
    blob = " ".join(str(v) for v in proj.values()).lower()
    for forbidden in ("ollama", "deepseek", "qwen", "provider", "base_url", "11434"):
        assert forbidden not in blob


# ---- Auto dispatch candidates (catalogue availability is only a probe; a rung
# may still be rejected at create-run, so the delegate walks these in order) ----

from app.agents.engine_selection import (  # noqa: E402
    SELECTION_AUTO,
    agent_auto_candidates,
    resolved_for_auto_rung,
)


def test_auto_candidates_lists_available_rungs_in_ladder_order():
    # Both online -> ECO first, then Amour, each as (label, engine_id).
    assert agent_auto_candidates(_rows()) == [
        ("Eco v.01", "eco.v01"),
        ("Amour v0.3", "amour.v03"),
    ]


def test_auto_candidates_drops_unavailable_eco_so_amour_leads():
    assert agent_auto_candidates(_rows(eco="unavailable")) == [
        ("Amour v0.3", "amour.v03"),
    ]


def test_auto_candidates_empty_when_nothing_available():
    assert agent_auto_candidates(_rows(eco="unavailable", amour="unavailable")) == []


def test_resolved_for_auto_rung_marks_fallback_and_stays_auto():
    r = resolved_for_auto_rung(label="Amour v0.3", engine_id="amour.v03", fallback_used=True)
    assert r.selection_mode == SELECTION_AUTO
    assert r.selected_engine == "Amour v0.3"
    assert r.engine_id == "amour.v03"
    assert r.fallback_used is True
    assert r.available is True
    assert r.requested_engine is None


def test_resolved_for_auto_rung_primary_is_not_fallback():
    r = resolved_for_auto_rung(label="Eco v.01", engine_id="eco.v01", fallback_used=False)
    assert r.fallback_used is False
    assert r.routing_reason == REASON_ECO_PRIMARY


def test_auto_candidates_drops_a_rung_without_a_profile_id():
    # An available rung whose catalogue row carries no profile_id must NOT be
    # emitted as (label, None): forwarding engine=None would silently run the
    # engine's hidden default under this label. It is dropped -> Auto stays
    # fail-closed.
    rows = [
        {"profile_id": "", "public_label": "Eco v.01", "role": "economy", "availability": "online"},
        {
            "profile_id": "amour.v03",
            "public_label": "Amour v0.3",
            "role": "conversational",
            "availability": "online",
        },
    ]
    assert agent_auto_candidates(rows) == [("Amour v0.3", "amour.v03")]


def test_auto_candidates_are_all_non_null_ids():
    for _label, engine_id in agent_auto_candidates(_rows()):
        assert engine_id  # never None/empty
