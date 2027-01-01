"""Phase 6.2.4 — property tests for CausalLinkResolver.

Tests cover:

* **1:1 CausalLink ↔ CausalEventMemoryPayload mapping** — round-trip
  identity within the 5-field shared schema.
* **Three hand-tuned heuristics** — temporal proximity (5min),
  shared actor (24h), explicit parent_event_id.
* **Persistence filter** — only confidence >= 0.5 reaches
  memory_engineering + audit.
* **Tenancy isolation** — cross-tenant events excluded from
  inference + fetch.
* **DefaultCausalLinkResolver dormant-by-flag** — both methods
  return [] when flag is off.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from app.cognitive.protocols.tenant_scope import TenantScope
from app.cognitive.timeline.causal import (
    causal_link_to_payload,
    infer_parent_event_links,
    infer_shared_actor_links,
    infer_temporal_proximity_links,
    insert_causal_links_in_session,
    payload_to_causal_link,
)
from app.cognitive.timeline.models import CausalLink
from app.db.cognitive_timeline_models import TimelineEventRow
from app.memory.engineering_payloads import CausalEventMemoryPayload


# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------


def _utc(
    year: int = 2026, month: int = 5, day: int = 16, hour: int = 12, minute: int = 0
) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


def _scope(tenant: str = "tenant_a", user: str = "user_x") -> TenantScope:
    return TenantScope(tenant_id=tenant, user_id=user)


def _event_row(
    event_id: str,
    occurred_at: datetime,
    *,
    tenant: str = "tenant_a",
    actor: str | None = None,
    parent: str | None = None,
) -> TimelineEventRow:
    return TimelineEventRow(
        event_id=event_id,
        tenant_id=tenant,
        kind="user_action",
        occurred_at=occurred_at,
        payload={},
        actor=actor,
        parent_event_id=parent,
    )


class _RecordingSession:
    def __init__(self) -> None:
        self.added: list[Any] = []
        self.commits = 0

    def add(self, obj: Any) -> None:
        self.added.append(obj)

    def commit(self) -> None:
        self.commits += 1


# ---------------------------------------------------------------------------
# 1 — 1:1 CausalLink ↔ CausalEventMemoryPayload mapping.
# ---------------------------------------------------------------------------


def test_causal_link_to_payload_preserves_fields() -> None:
    link = CausalLink(
        link_id="lnk_1",
        from_event_id="ev_a",
        to_event_id="ev_b",
        relation="triggered",
        confidence=0.7,
        evidence_refs=("hint_1", "hint_2"),
    )
    payload = causal_link_to_payload(link)
    assert payload.cause_event_id == "ev_a"
    assert payload.effect_event_id == "ev_b"
    assert payload.relation == "triggered"
    assert payload.confidence == 0.7
    assert payload.evidence_refs == ("hint_1", "hint_2")


def test_payload_to_causal_link_round_trip_identity() -> None:
    """For every CausalLink L,
    payload_to_causal_link(causal_link_to_payload(L), link_id=L.link_id,
    tenant_id=...) == L (within the 5 shared fields)."""
    original = CausalLink(
        link_id="lnk_xyz",
        from_event_id="ev_alpha",
        to_event_id="ev_beta",
        relation="enabled",
        confidence=0.5,
        evidence_refs=("shared_actor:user_x",),
    )
    payload = causal_link_to_payload(original)
    restored = payload_to_causal_link(payload, link_id=original.link_id, tenant_id="tenant_a")
    assert restored.link_id == original.link_id
    assert restored.from_event_id == original.from_event_id
    assert restored.to_event_id == original.to_event_id
    assert restored.relation == original.relation
    assert restored.confidence == original.confidence
    assert restored.evidence_refs == original.evidence_refs


@pytest.mark.parametrize("relation", ["caused", "enabled", "blocked", "triggered", "preceded"])
def test_causal_link_supports_all_5_relations(relation: str) -> None:
    """All 5 operator-locked relation values round-trip cleanly."""
    link = CausalLink(
        link_id="lnk",
        from_event_id="a",
        to_event_id="b",
        relation=relation,
        confidence=0.5,
    )
    payload = causal_link_to_payload(link)
    assert payload.relation == relation


# ---------------------------------------------------------------------------
# 2 — Temporal proximity heuristic.
# ---------------------------------------------------------------------------


def test_temporal_proximity_within_5min_produces_link() -> None:
    """Two events 3 minutes apart → 1 link (confidence 0.6, relation triggered)."""
    t0 = _utc()
    events = [
        _event_row("ev_a", t0),
        _event_row("ev_b", t0 + timedelta(minutes=3)),
    ]
    links = infer_temporal_proximity_links(events, tenant_id="tenant_a")
    assert len(links) == 1
    assert links[0].from_event_id == "ev_a"
    assert links[0].to_event_id == "ev_b"
    assert links[0].relation == "triggered"
    assert links[0].confidence == pytest.approx(0.6)


def test_temporal_proximity_beyond_5min_no_link() -> None:
    """Two events 10 minutes apart → no link."""
    t0 = _utc()
    events = [
        _event_row("ev_a", t0),
        _event_row("ev_b", t0 + timedelta(minutes=10)),
    ]
    links = infer_temporal_proximity_links(events, tenant_id="tenant_a")
    assert links == []


def test_temporal_proximity_filters_cross_tenant() -> None:
    """Events from different tenants → no links."""
    t0 = _utc()
    events = [
        _event_row("ev_a", t0, tenant="tenant_a"),
        _event_row("ev_b", t0 + timedelta(minutes=3), tenant="tenant_b"),
    ]
    links = infer_temporal_proximity_links(events, tenant_id="tenant_a")
    assert links == []


# ---------------------------------------------------------------------------
# 3 — Shared actor heuristic.
# ---------------------------------------------------------------------------


def test_shared_actor_within_24h_produces_link() -> None:
    t0 = _utc()
    events = [
        _event_row("ev_a", t0, actor="user_alpha"),
        _event_row("ev_b", t0 + timedelta(hours=12), actor="user_alpha"),
    ]
    links = infer_shared_actor_links(events, tenant_id="tenant_a")
    assert len(links) == 1
    assert links[0].relation == "enabled"
    assert links[0].confidence == pytest.approx(0.5)
    assert links[0].evidence_refs == ("shared_actor:user_alpha",)


def test_shared_actor_different_actors_no_link() -> None:
    t0 = _utc()
    events = [
        _event_row("ev_a", t0, actor="user_alpha"),
        _event_row("ev_b", t0 + timedelta(hours=12), actor="user_beta"),
    ]
    links = infer_shared_actor_links(events, tenant_id="tenant_a")
    assert links == []


def test_shared_actor_skips_actorless_events() -> None:
    """Events with actor=None are excluded from the heuristic."""
    t0 = _utc()
    events = [
        _event_row("ev_a", t0, actor=None),
        _event_row("ev_b", t0 + timedelta(hours=1), actor=None),
    ]
    links = infer_shared_actor_links(events, tenant_id="tenant_a")
    assert links == []


# ---------------------------------------------------------------------------
# 4 — Parent event heuristic.
# ---------------------------------------------------------------------------


def test_parent_event_id_produces_caused_link_confidence_1() -> None:
    t0 = _utc()
    events = [
        _event_row("ev_a", t0),
        _event_row("ev_b", t0 + timedelta(minutes=1), parent="ev_a"),
    ]
    links = infer_parent_event_links(events, tenant_id="tenant_a")
    assert len(links) == 1
    assert links[0].from_event_id == "ev_a"
    assert links[0].to_event_id == "ev_b"
    assert links[0].relation == "caused"
    assert links[0].confidence == pytest.approx(1.0)
    assert links[0].evidence_refs == ("explicit_parent_event_id",)


def test_parent_event_id_none_no_link() -> None:
    t0 = _utc()
    events = [_event_row("ev_a", t0)]
    links = infer_parent_event_links(events, tenant_id="tenant_a")
    assert links == []


# ---------------------------------------------------------------------------
# 5 — Persistence filter + audit.
# ---------------------------------------------------------------------------


def test_insert_causal_links_persists_only_confidence_above_threshold() -> None:
    """Only links with confidence >= 0.5 are persisted + audit-emitted.

    A link with confidence 0.3 should be silently dropped — no row,
    no audit."""
    db = _RecordingSession()
    scope = _scope()
    high = CausalLink(
        link_id="lnk_hi",
        from_event_id="ev_a",
        to_event_id="ev_b",
        relation="caused",
        confidence=0.9,
    )
    low = CausalLink(
        link_id="lnk_lo",
        from_event_id="ev_c",
        to_event_id="ev_d",
        relation="enabled",
        confidence=0.3,
    )
    persisted = insert_causal_links_in_session(db, scope=scope, links=[high, low])
    # Only the high-confidence link persisted: 1 row + 1 audit.
    assert len(persisted) == 1
    assert persisted[0].link_id == "lnk_hi"
    assert len(db.added) == 2
    audit = db.added[-1]
    assert audit.action == "cognitive_timeline_causal_link_inferred"
    assert audit.target_id == "lnk_hi"
    assert audit.details["confidence"] == 0.9


def test_insert_causal_links_stores_in_memory_engineering_overlay() -> None:
    """Verify ADR 0009 storage composition: memory_engineering row
    with engineering_kind=causal_event + cognitive_category=episodic +
    memory_id=effect_event_id."""
    db = _RecordingSession()
    scope = _scope()
    link = CausalLink(
        link_id="lnk_x",
        from_event_id="ev_cause",
        to_event_id="ev_effect",
        relation="triggered",
        confidence=0.6,
    )
    insert_causal_links_in_session(db, scope=scope, links=[link])
    row = db.added[0]
    assert row.engineering_kind == "causal_event"
    assert row.cognitive_category == "episodic"
    assert row.memory_id == "ev_effect"
    assert row.force_persist is False
    assert row.payload["cause_event_id"] == "ev_cause"


def test_insert_causal_links_emits_heuristic_in_audit_details() -> None:
    """The audit row's details include the heuristic name (first
    evidence_refs entry, or 'temporal_proximity' default)."""
    db = _RecordingSession()
    scope = _scope()
    link = CausalLink(
        link_id="lnk_x",
        from_event_id="ev_a",
        to_event_id="ev_b",
        relation="enabled",
        confidence=0.5,
        evidence_refs=("shared_actor:user_y",),
    )
    insert_causal_links_in_session(db, scope=scope, links=[link])
    audit = db.added[-1]
    assert audit.details["heuristic"] == "shared_actor:user_y"


# ---------------------------------------------------------------------------
# 6 — DefaultCausalLinkResolver dormant-by-flag.
# ---------------------------------------------------------------------------


def test_default_causal_resolver_flag_off_resolve_for_returns_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.cognitive.timeline.protocols import DefaultCausalLinkResolver

    monkeypatch.setattr(
        "app.cognitive.feature_flags.is_flag_enabled",
        lambda tenant_id, flag_name: False,
    )
    resolver = DefaultCausalLinkResolver()
    result = resolver.resolve_for("ev_x", _scope())
    assert result == []


def test_default_causal_resolver_flag_off_infer_new_links_returns_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.cognitive.timeline.protocols import DefaultCausalLinkResolver

    monkeypatch.setattr(
        "app.cognitive.feature_flags.is_flag_enabled",
        lambda tenant_id, flag_name: False,
    )
    resolver = DefaultCausalLinkResolver()
    result = resolver.infer_new_links(_scope())
    assert result == []
