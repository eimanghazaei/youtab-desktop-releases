"""Phase 6.1 Commit 6.1.2 ★ — property tests for the cognitive-category
foundational layer.

Tests cover (per design doc §4.3 + §14.4):

* **Foundational layer (4 tests):**
  - ``MemoryCategory`` has exactly 8 values.
  - 3-way lockstep: enum ↔ ORM ``COGNITIVE_CATEGORIES`` ↔ migration
    ``_COGNITIVE_CATEGORIES``.
  - All 5 new shapes instantiate with valid data.
  - :class:`PreferenceMemoryShape` default ``decay_floor`` is 0.5
    (high-signal preservation — operator caution 2026-05-16).

* **Emotional-contextual governance (5 tests, operator §14.4):**
  - ``signal_kind`` is exactly a 4-value Literal (allow-list).
  - 5 prohibited governance values raise pydantic.ValidationError
    (deny-list).
  - ``ttl_at`` is required (absent → ValidationError).
  - ``ttl_at`` caps at 7 days after ``observed_at`` (violation →
    ValidationError).
  - ``decay_floor`` field is ABSENT from the shape (cannot be set;
    DB CHECK enforces 0.0).

No bus methods are exercised — that's deferred to 6.1.4 onwards.
"""

from __future__ import annotations

import importlib.util
import pathlib
from datetime import datetime, timedelta, timezone
from types import ModuleType
from typing import Any

import pytest
from pydantic import ValidationError

from app.db import cognitive_memory_models as cm
from app.memory.category_shapes import (
    PROHIBITED_EMOTIONAL_KINDS,
    EmotionalContextualMemoryShape,
    PreferenceMemoryShape,
    ProjectMemoryShape,
    RelationalMemoryShape,
    TemporalMemoryShape,
)
from app.memory.types import MemoryCategory


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _load_migration_module() -> ModuleType:
    """Load the 0023 migration file as a standalone module."""
    here = pathlib.Path(__file__).resolve()
    gateway_root = here.parents[2]
    migration_path = gateway_root / "alembic" / "versions" / "0023_memory_engine_expansion.py"
    assert migration_path.is_file(), f"missing migration: {migration_path}"
    spec = importlib.util.spec_from_file_location(
        "migration_0023_memory_engine_expansion",
        str(migration_path),
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1 — MemoryCategory enum invariants.
# ---------------------------------------------------------------------------


def test_memory_category_enum_has_exactly_8_values() -> None:
    """Anti-collapse: exactly 8 foundational categories per ADR 0008."""
    assert len(MemoryCategory) == 8


def test_memory_category_values_match_canonical_set() -> None:
    """The 8 string values match the ADR 0008 spec verbatim."""
    expected = {
        "semantic",
        "episodic",
        "procedural",
        "project",
        "preference",
        "temporal",
        "relational",
        "emotional_contextual",
    }
    actual = {m.value for m in MemoryCategory}
    assert actual == expected


def test_three_way_lockstep_enum_orm_migration() -> None:
    """The 8-value set is identical across the enum, the ORM module-level
    tuple, and the migration's underscore-prefixed tuple. This is the
    load-bearing anti-collapse guarantee."""
    enum_values = {m.value for m in MemoryCategory}
    orm_values = set(cm.COGNITIVE_CATEGORIES)
    migration = _load_migration_module()
    migration_values = set(migration._COGNITIVE_CATEGORIES)
    assert enum_values == orm_values
    assert enum_values == migration_values


# ---------------------------------------------------------------------------
# 2 — All 5 shapes instantiate with valid data.
# ---------------------------------------------------------------------------


def _valid_payload_for(shape_cls: type) -> dict[str, Any]:
    now = _now()
    later = now + timedelta(hours=24)
    if shape_cls is ProjectMemoryShape:
        return {
            "project_id": "proj_x",
            "scope": "in_flight_work",
            "summary": "Draft Phase 6.1.2",
            "last_active_at": now,
        }
    if shape_cls is PreferenceMemoryShape:
        return {
            "preference_axis": "communication_style",
            "value": "concise",
            "provenance": "explicit_user_assertion",
        }
    if shape_cls is TemporalMemoryShape:
        return {"event_at": now, "temporal_anchor": "before deploy_5"}
    if shape_cls is RelationalMemoryShape:
        return {
            "subject_entity_id": "ent_alice",
            "predicate": "owns_repo",
            "object_entity_id": "ent_repo_a",
            "valid_from": now,
        }
    if shape_cls is EmotionalContextualMemoryShape:
        return {
            "signal_kind": "interaction_tone",
            "observed_at": now,
            "ttl_at": later,
        }
    raise AssertionError(f"unknown shape: {shape_cls}")


@pytest.mark.parametrize(
    "shape_cls",
    [
        ProjectMemoryShape,
        PreferenceMemoryShape,
        TemporalMemoryShape,
        RelationalMemoryShape,
        EmotionalContextualMemoryShape,
    ],
)
def test_shape_instantiates_with_valid_payload(shape_cls: type) -> None:
    """Every shape MUST accept a minimally valid payload."""
    instance = shape_cls(**_valid_payload_for(shape_cls))
    assert instance is not None


# ---------------------------------------------------------------------------
# 3 — Preference default decay_floor (operator high-signal preservation).
# ---------------------------------------------------------------------------


def test_preference_shape_default_decay_floor_is_0_5() -> None:
    """Operator caution 2026-05-16: preferences resist decay. Default 0.5
    mirrors the DB-level server_default on ``memory_preference.decay_floor``."""
    pref = PreferenceMemoryShape(preference_axis="communication_style", value="concise")
    assert pref.decay_floor == pytest.approx(0.5)


def test_preference_shape_decay_floor_explicit_override_accepted() -> None:
    """Authors can override the default (e.g. to 0.7 for an even
    stronger preference) within 0..1."""
    pref = PreferenceMemoryShape(
        preference_axis="response_length",
        value="brief",
        decay_floor=0.7,
    )
    assert pref.decay_floor == pytest.approx(0.7)


def test_preference_shape_decay_floor_out_of_range_rejected() -> None:
    """``decay_floor`` is bounded to [0.0, 1.0]."""
    with pytest.raises(ValidationError):
        PreferenceMemoryShape(
            preference_axis="x",
            value="y",
            decay_floor=1.5,
        )


# ---------------------------------------------------------------------------
# 4 — Emotional-contextual governance discipline (operator §14).
# ---------------------------------------------------------------------------


def test_emotional_contextual_signal_kind_is_exactly_4_value_literal() -> None:
    """Operator §14.1: exactly 4 allow-listed signal kinds."""
    allowed = (
        "interaction_tone",
        "frustration_indicator",
        "urgency_indicator",
        "conversational_pacing",
    )
    now = _now()
    later = now + timedelta(hours=24)
    for value in allowed:
        EmotionalContextualMemoryShape(signal_kind=value, observed_at=now, ttl_at=later)


@pytest.mark.parametrize("prohibited", PROHIBITED_EMOTIONAL_KINDS)
def test_emotional_contextual_prohibited_signal_kinds_raise(
    prohibited: str,
) -> None:
    """Operator §14.2: the 4 prohibited governance categories
    (psychological_inference / personality_modeling / hidden_emotional_state
    / long_term_mood and their close synonyms) raise ValidationError
    before the DB sees the write."""
    now = _now()
    later = now + timedelta(hours=24)
    with pytest.raises(ValidationError):
        EmotionalContextualMemoryShape(
            signal_kind=prohibited,
            observed_at=now,
            ttl_at=later,
        )


def test_emotional_contextual_ttl_at_is_required() -> None:
    """Operator §14.3: ``ttl_at`` REQUIRED on every row."""
    with pytest.raises(ValidationError):
        EmotionalContextualMemoryShape(
            signal_kind="interaction_tone",
            observed_at=_now(),
        )


def test_emotional_contextual_ttl_at_must_be_after_observed_at() -> None:
    """``ttl_at`` strictly after ``observed_at`` — pinning attempts
    via ttl <= observed are rejected."""
    now = _now()
    with pytest.raises(ValidationError):
        EmotionalContextualMemoryShape(
            signal_kind="interaction_tone",
            observed_at=now,
            ttl_at=now,
        )


def test_emotional_contextual_ttl_at_7_day_hard_cap() -> None:
    """Operator §14.3: 7-day hard cap. Writes beyond raise."""
    now = _now()
    over_cap = now + timedelta(hours=169)  # 7 days + 1 hour
    with pytest.raises(ValidationError):
        EmotionalContextualMemoryShape(
            signal_kind="interaction_tone",
            observed_at=now,
            ttl_at=over_cap,
        )


def test_emotional_contextual_ttl_at_7_day_boundary_accepted() -> None:
    """Exactly 7 days is the boundary — accepted, not rejected.
    Anything beyond raises."""
    now = _now()
    at_cap = now + timedelta(hours=168)
    shape = EmotionalContextualMemoryShape(
        signal_kind="interaction_tone",
        observed_at=now,
        ttl_at=at_cap,
    )
    assert shape.ttl_at == at_cap


def test_emotional_contextual_shape_has_no_decay_floor_field() -> None:
    """Operator §14.3: no pinning permitted. The shape intentionally
    omits ``decay_floor`` — authors cannot attempt to set it; the DB
    CHECK constraint enforces 0.0 at the storage layer."""
    fields = set(EmotionalContextualMemoryShape.model_fields.keys())
    assert "decay_floor" not in fields


def test_emotional_contextual_shape_rejects_extra_fields() -> None:
    """``extra='forbid'`` is the discipline lock — an author cannot
    sneak ``decay_floor`` or any prohibited field through by passing
    extras."""
    now = _now()
    later = now + timedelta(hours=24)
    with pytest.raises(ValidationError):
        EmotionalContextualMemoryShape(
            signal_kind="interaction_tone",
            observed_at=now,
            ttl_at=later,
            decay_floor=0.5,  # unknown field — forbidden
        )


# ---------------------------------------------------------------------------
# 5 — Relational shape model-validator (valid_to >= valid_from).
# ---------------------------------------------------------------------------


def test_relational_valid_to_must_not_precede_valid_from() -> None:
    """Schema-level temporal sanity check."""
    now = _now()
    with pytest.raises(ValidationError):
        RelationalMemoryShape(
            subject_entity_id="a",
            predicate="depends_on",
            object_entity_id="b",
            valid_from=now,
            valid_to=now - timedelta(hours=1),
        )


def test_relational_valid_to_none_accepted() -> None:
    """``valid_to=None`` means 'currently true' — accepted."""
    now = _now()
    shape = RelationalMemoryShape(
        subject_entity_id="a",
        predicate="depends_on",
        object_entity_id="b",
        valid_from=now,
    )
    assert shape.valid_to is None
