"""Phase 6.2.1 — schema property tests for Timeline Intelligence Engine.

Asserts the 3-way lockstep across migration 0024 + ORM
(``cognitive_timeline_models.py``) + Pydantic enum
(``app.cognitive.timeline.models.TimelineEventKind``).
"""

from __future__ import annotations

import importlib.util
import pathlib
from types import ModuleType

import pytest

from app.cognitive.timeline.models import TimelineEventKind
from app.db import cognitive_timeline_models as ctm


def _load_migration() -> ModuleType:
    here = pathlib.Path(__file__).resolve()
    gateway_root = here.parents[2]
    migration_path = gateway_root / "alembic" / "versions" / "0024_timeline_intelligence_engine.py"
    assert migration_path.is_file(), f"missing migration: {migration_path}"
    spec = importlib.util.spec_from_file_location(
        "migration_0024_timeline_intelligence_engine",
        str(migration_path),
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1 — 3-way lockstep.
# ---------------------------------------------------------------------------


def test_timeline_event_kinds_set_matches_orm_and_enum() -> None:
    enum_values = {k.value for k in TimelineEventKind}
    orm_values = set(ctm.TIMELINE_EVENT_KINDS)
    migration = _load_migration()
    migration_values = set(migration._TIMELINE_EVENT_KINDS)
    assert enum_values == orm_values
    assert enum_values == migration_values
    assert len(enum_values) == 7


def test_deadline_severities_set_matches_orm() -> None:
    migration = _load_migration()
    assert set(ctm.DEADLINE_SEVERITIES) == set(migration._DEADLINE_SEVERITIES)
    assert len(ctm.DEADLINE_SEVERITIES) == 4
    assert set(ctm.DEADLINE_SEVERITIES) == {"soft", "normal", "hard", "critical"}


def test_deadline_statuses_set_matches_orm() -> None:
    migration = _load_migration()
    assert set(ctm.DEADLINE_STATUSES) == set(migration._DEADLINE_STATUSES)
    assert len(ctm.DEADLINE_STATUSES) == 4
    assert set(ctm.DEADLINE_STATUSES) == {"active", "met", "missed", "cancelled"}


# ---------------------------------------------------------------------------
# 2 — ORM class inventory.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["TimelineEventRow", "TimelineDeadlineRow", "TimelineUnresolvedItemRow"],
)
def test_orm_class_exists(name: str) -> None:
    assert hasattr(ctm, name)


def test_timeline_event_row_has_kind_check() -> None:
    names = {
        c.name
        for c in ctm.TimelineEventRow.__table__.constraints
        if c.__class__.__name__ == "CheckConstraint"
    }
    assert "ck_timeline_event_kind" in names


def test_timeline_deadline_row_has_severity_status_checks() -> None:
    names = {
        c.name
        for c in ctm.TimelineDeadlineRow.__table__.constraints
        if c.__class__.__name__ == "CheckConstraint"
    }
    assert "ck_timeline_deadline_severity" in names
    assert "ck_timeline_deadline_status" in names


def test_timeline_unresolved_item_row_has_age_score_check() -> None:
    names = {
        c.name
        for c in ctm.TimelineUnresolvedItemRow.__table__.constraints
        if c.__class__.__name__ == "CheckConstraint"
    }
    assert "ck_timeline_unresolved_age_score_bounds" in names


# ---------------------------------------------------------------------------
# 3 — Tenancy index coverage.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "table_name,index_name",
    [
        ("timeline_event", "ix_timeline_event_tenant_time"),
        ("timeline_event", "ix_timeline_event_tenant_project_time"),
        ("timeline_event", "ix_timeline_event_tenant_kind_time"),
        ("timeline_deadline", "ix_timeline_deadline_tenant_due"),
        ("timeline_deadline", "ix_timeline_deadline_tenant_status_due"),
        ("timeline_unresolved_item", "ix_timeline_unresolved_tenant_age"),
        ("timeline_unresolved_item", "ix_timeline_unresolved_tenant_touched"),
    ],
)
def test_tenancy_composite_index_exists(table_name: str, index_name: str) -> None:
    table_class_map = {
        "timeline_event": ctm.TimelineEventRow,
        "timeline_deadline": ctm.TimelineDeadlineRow,
        "timeline_unresolved_item": ctm.TimelineUnresolvedItemRow,
    }
    table = table_class_map[table_name].__table__
    names = {idx.name for idx in table.indexes}
    assert index_name in names


# ---------------------------------------------------------------------------
# 4 — Audit kinds registered (Phase 6.2.1 plumbing).
# ---------------------------------------------------------------------------


def test_four_new_timeline_audit_kinds_registered() -> None:
    from app.admin.safety_controls import audit_kinds

    expected = (
        "COGNITIVE_TIMELINE_EVENT_APPENDED",
        "COGNITIVE_TIMELINE_DEADLINE_DECLARED",
        "COGNITIVE_TIMELINE_UNRESOLVED_MARKED",
        "COGNITIVE_TIMELINE_CAUSAL_LINK_INFERRED",
    )
    for name in expected:
        assert hasattr(audit_kinds, name), f"missing audit kind: {name}"
        value = getattr(audit_kinds, name)
        assert isinstance(value, str)
        assert value == name.lower()
