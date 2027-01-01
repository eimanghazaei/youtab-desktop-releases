"""Phase 6.1 Commit 6.1.2 ★ — per-category Pydantic shapes (foundational layer).

These are the 5 author-facing data shapes for the 8 cognitive
categories that did not previously have a dedicated layer. The 3
already-shipped categories (``semantic`` / ``episodic`` /
``procedural``) flow through the existing :class:`MemoryEvent`
in :mod:`app.memory.types` plus the storage-layer tables in
:mod:`app.memory.models`.

| Category | Shape (this module) | Storage table |
|---|---|---|
| ``project`` | :class:`ProjectMemoryShape` | ``memory_project_assignment`` |
| ``preference`` | :class:`PreferenceMemoryShape` | ``memory_preference`` |
| ``temporal`` | :class:`TemporalMemoryShape` | ``memory_temporal`` |
| ``relational`` | :class:`RelationalMemoryShape` | ``memory_relational_evolution`` |
| ``emotional_contextual`` | :class:`EmotionalContextualMemoryShape` | ``memory_emotional_contextual`` (GOVERNED §14) |

The shapes are **payload-only** by design — they carry the author-
provided data and nothing else. DB-level metadata (``id`` /
``tenant_id`` / ``created_at`` / ``access_count`` / etc.) lives on the
ORM rows in :mod:`app.db.cognitive_memory_models` and is stamped by
the bus at write time. This separation keeps the author-facing
surface minimal and prevents accidental tenancy leakage through DTOs.

**Anti-collapse invariant** (ADR 0008): these are FOUNDATIONAL
shapes. The 9 engineering-kind overlays land in Phase 6.1.3 as a
separate file (``engineering_payloads.py``) and NEVER replace these.

**Emotional-contextual governance** (operator §14, 2026-05-16):

* ``signal_kind`` is a 4-value ``Literal`` allow-list. Writes with any
  other value raise :class:`pydantic.ValidationError` before reaching
  the DB. Belt-and-braces: the migration 0023 CHECK constraint also
  rejects.
* ``ttl_at`` is REQUIRED on every row. Validator enforces
  ``ttl_at > observed_at`` AND ``ttl_at <= observed_at + 7 days``.
  The 7-day hard cap mirrors
  :data:`app.memory.limits.EMOTIONAL_CONTEXTUAL_TTL_HARD_CAP_HOURS`.
* ``decay_floor`` is intentionally ABSENT from the shape. The DB
  CHECK constraint enforces ``decay_floor = 0.0`` (no pinning); the
  shape simply does not expose the field, so authors cannot attempt
  to set it. The 4 prohibited governance categories (psychological
  inference / personality modeling / hidden emotional-state
  prediction / long-term mood profiling) are excluded by the
  ``Literal``.

**High-signal preservation** (operator caution 2026-05-16):

* :class:`PreferenceMemoryShape` ``decay_floor`` defaults to **0.5**,
  matching the DB-level default in
  ``memory_preference.decay_floor`` (column server_default 0.5).
  Preferences resist decay aggressively because they are
  continuity-critical signals per the operator caution.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.memory.limits import EMOTIONAL_CONTEXTUAL_TTL_HARD_CAP_HOURS


# ---------------------------------------------------------------------------
# Project — links memories to project-scoped context.
# ---------------------------------------------------------------------------


class ProjectMemoryShape(BaseModel):
    """A project-scoped memory payload.

    Phase 6.1 owns the persistence (``memory_project_assignment``).
    Phase 6.2 Timeline Intelligence Engine + Phase 7.6 Project Edit
    Mode consume.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    project_id: str = Field(..., min_length=1, max_length=64)
    scope: Literal[
        "current_focus",
        "in_flight_work",
        "goal",
        "blocked_item",
        "completed",
    ]
    summary: str = Field(..., min_length=1)
    related_memories: tuple[str, ...] = ()
    last_active_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="When the project was last touched.",
    )


# ---------------------------------------------------------------------------
# Preference — HIGH-SIGNAL PRESERVATION DEFAULTS APPLIED HERE.
# ---------------------------------------------------------------------------


class PreferenceMemoryShape(BaseModel):
    """A user-preference cognitive-category payload.

    **High-signal preservation defaults** (operator 2026-05-16):

    * ``decay_floor`` defaults to **0.5**, mirroring the DB column
      default in ``memory_preference`` and ensuring composite recall
      scores resist decay across long interaction droughts.
    * The bus layer flips ``force_persist=True`` on every row written
      from this shape (preferences are continuity-critical).

    The ``superseded_by`` + ``revision_history`` chain lets a
    preference evolve without losing audit trail.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    preference_axis: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="e.g. 'communication_style', 'response_length', 'reasoning_visibility'.",
    )
    value: str = Field(..., min_length=1)
    confidence: float = Field(1.0, ge=0.0, le=1.0)
    provenance: str | None = Field(
        None,
        description="How this preference was inferred or asserted.",
    )
    superseded_by: str | None = None
    revision_history: tuple[str, ...] = ()
    decay_floor: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description="High-signal preservation: preferences resist decay aggressively.",
    )


# ---------------------------------------------------------------------------
# Temporal — Phase 6.1 owns persistence; Phase 6.2 consumes.
# ---------------------------------------------------------------------------


class TemporalMemoryShape(BaseModel):
    """A temporal cognitive-category payload.

    Per operator answer to design-doc §23.2 Q4: Phase 6.1 owns the
    persistence layer (``memory_temporal``); Phase 6.2 Timeline
    Intelligence Engine reads without writing back here directly.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_at: datetime
    related_event_ids: tuple[str, ...] = ()
    temporal_anchor: str | None = Field(
        None,
        max_length=255,
        description="e.g. 'before deploy_5', 'during outage_2026_05_14'.",
    )
    duration_seconds: int | None = Field(None, ge=0)


# ---------------------------------------------------------------------------
# Relational — time-stamped subject/predicate/object evolution.
# ---------------------------------------------------------------------------


class RelationalMemoryShape(BaseModel):
    """A relational cognitive-category payload — time-stamped triple.

    Distinct from the snapshot-style :class:`app.memory.models.MemorySemantic`:
    this shape is dedicated to the *evolution* of a relation
    (``valid_from`` / ``valid_to`` / ``superseded_by``).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    subject_entity_id: str = Field(..., min_length=1, max_length=64)
    predicate: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="e.g. 'owns_repo', 'reports_to', 'depends_on'.",
    )
    object_entity_id: str = Field(..., min_length=1, max_length=64)
    valid_from: datetime
    valid_to: datetime | None = Field(
        None,
        description="None = currently true.",
    )
    confidence: float = Field(1.0, ge=0.0, le=1.0)
    superseded_by: str | None = None

    @model_validator(mode="after")
    def _valid_range(self) -> "RelationalMemoryShape":
        if self.valid_to is not None and self.valid_to < self.valid_from:
            raise ValueError("valid_to must be >= valid_from")
        return self


# ---------------------------------------------------------------------------
# Emotional-contextual — GOVERNED §14, operator-locked discipline.
# ---------------------------------------------------------------------------


# The 4 prohibited governance categories per operator §14.2.
# Listed here as a module-level constant so the property test can
# parametrise across them without rebuilding the list.
PROHIBITED_EMOTIONAL_KINDS: tuple[str, ...] = (
    "psychological_inference",
    "personality_trait",
    "personality_modeling",
    "hidden_emotional_state",
    "long_term_mood",
    "mood_prediction",
)


class EmotionalContextualMemoryShape(BaseModel):
    """An emotional-contextual cognitive-category payload — GOVERNED §14.

    **Operator-locked governance discipline (2026-05-16):**

    * ``signal_kind`` is a 4-value ``Literal`` allow-list (operator
      §14.1). The 4 deny-listed governance categories (operator §14.2)
      cannot reach this shape — pydantic raises ``ValidationError``
      before the DB sees the write. Belt-and-braces: migration 0023
      also enforces the same allow-list at the DB layer via
      ``ck_memory_emotional_contextual_signal_kind``.
    * ``ttl_at`` is REQUIRED. Validators enforce
      ``ttl_at > observed_at`` AND
      ``ttl_at <= observed_at + 7 days``. The 7-day hard cap mirrors
      :data:`app.memory.limits.EMOTIONAL_CONTEXTUAL_TTL_HARD_CAP_HOURS`.
    * ``decay_floor`` is INTENTIONALLY ABSENT from this shape — the DB
      CHECK constraint enforces ``decay_floor = 0.0`` (no pinning).
      Authors cannot attempt to pin an emotional signal because the
      shape exposes no field to set.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    signal_kind: Literal[
        "interaction_tone",
        "frustration_indicator",
        "urgency_indicator",
        "conversational_pacing",
    ]
    observed_at: datetime
    evidence_refs: tuple[str, ...] = Field(
        default=(),
        description="Pointers into chat_turn / call_segment rows.",
    )
    ttl_at: datetime = Field(
        ...,
        description=(
            "Mandatory expiry — short retention by design. Must be "
            "strictly after observed_at and at most 7 days after."
        ),
    )

    @field_validator("ttl_at")
    @classmethod
    def _ttl_is_timezone_aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("ttl_at must be timezone-aware (use datetime.now(timezone.utc))")
        return v

    @field_validator("observed_at")
    @classmethod
    def _observed_is_timezone_aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("observed_at must be timezone-aware (use datetime.now(timezone.utc))")
        return v

    @model_validator(mode="after")
    def _ttl_within_7_day_hard_cap(
        self,
    ) -> "EmotionalContextualMemoryShape":
        if self.ttl_at <= self.observed_at:
            raise ValueError("ttl_at must be strictly after observed_at")
        max_ttl = self.observed_at + timedelta(hours=EMOTIONAL_CONTEXTUAL_TTL_HARD_CAP_HOURS)
        if self.ttl_at > max_ttl:
            raise ValueError(
                "ttl_at exceeds the {}-hour hard cap (operator §14.3)".format(
                    EMOTIONAL_CONTEXTUAL_TTL_HARD_CAP_HOURS
                )
            )
        return self


__all__ = [
    "EmotionalContextualMemoryShape",
    "PROHIBITED_EMOTIONAL_KINDS",
    "PreferenceMemoryShape",
    "ProjectMemoryShape",
    "RelationalMemoryShape",
    "TemporalMemoryShape",
]
