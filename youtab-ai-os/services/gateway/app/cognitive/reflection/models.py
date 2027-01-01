"""Typed shapes for reflection rows and retrieval.

This module is the single home for :class:`ReflectionRow`. Per the
operator-locked decision at addendum 6.0.1.1 (Option A), the row is
owned here; :mod:`app.cognitive.learning` imports it for the
:class:`ReflectionSink` protocol that ships in Phase 6.0.3.

The shape is intentionally rigid (typed fields, no free-text variant
for the action signal) per the anti-pattern call-out in
:doc:`LEARNING_AND_TRAINING_DIRECTION` §5:

> Free-text reflection is anecdotes. Structured reflection (typed rows
> with action_class + outcome + alternative_considered +
> alternative_rejected_reason) is signal. The platform learns from
> signal, not anecdotes.

``lessons_pii_redacted`` IS free-text, but it is the output of the PII
detector (Phase 1's ``app.memory.pii``), not raw user content. The
distinction matters because the reflection row gets retrieved into
future prompt contexts.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ReflectionOutcome(str, Enum):
    """Coarse outcome bucket. Subclass-able by domain (coding, voice,
    etc.) without protocol changes."""

    SUCCESS = "success"
    PARTIAL = "partial"
    FAILURE = "failure"
    BLOCKED = "blocked"
    REVERTED = "reverted"
    INDETERMINATE = "indeterminate"


class ReflectionRow(BaseModel):
    """One structured reflection emitted after a meaningful agent action.

    Shape locked at Phase 6.0.2; consumed by
    :class:`app.cognitive.learning.ReflectionSink` in Phase 6.0.3 and by
    the cognitive loop's reflect step in Phase 6.4.

    Fields:

    * ``action_class`` — e.g. ``code_edit``, ``outbound_message``,
      ``approval_gate``, ``model_route``, ``plan_step``. Free-form tag;
      observability dashboards filter on it.
    * ``outcome`` — coarse bucket; see :class:`ReflectionOutcome`.
    * ``intended_outcome`` — free-text description of what the actor
      hoped for. Optional.
    * ``alternative_considered`` — what other approach the actor
      considered; optional. Captures branching memory.
    * ``alternative_rejected_reason`` — why ``alternative_considered``
      was not chosen; optional.
    * ``would_repeat`` — boolean; the simplest learnable signal.
    * ``lessons_pii_redacted`` — free-text notes, MUST be PII-redacted
      at write time.
    * ``retrieval_key`` — opaque key the :class:`ReflectionSink` returns
      so future similar actions can surface this row. Populated by the
      sink, not the writer.
    """

    model_config = ConfigDict(frozen=True)

    tenant_id: str = Field(..., min_length=1, max_length=64)
    user_id: str | None = Field(default=None, max_length=64)

    action_class: str = Field(..., min_length=1, max_length=64)
    outcome: ReflectionOutcome
    intended_outcome: str | None = Field(default=None, max_length=2048)
    alternative_considered: str | None = Field(default=None, max_length=2048)
    alternative_rejected_reason: str | None = Field(
        default=None, max_length=2048
    )
    would_repeat: bool

    lessons_pii_redacted: str | None = Field(default=None, max_length=4096)

    retrieval_key: str | None = Field(default=None, max_length=128)
    """Populated by :class:`ReflectionSink.write` in Phase 6.0.3; None
    until the sink consumes the row."""

    emitted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    emitted_by_agent_id: str | None = Field(default=None, max_length=64)
    emitted_by_run_id: str | None = Field(default=None, max_length=64)

    metadata: dict[str, Any] = Field(default_factory=dict)


class ReflectionQuery(BaseModel):
    """Retrieval request for past reflections."""

    model_config = ConfigDict(frozen=True)

    action_class: str | None = Field(default=None, max_length=64)
    """Optional filter on action_class. None = all classes."""

    outcomes: tuple[ReflectionOutcome, ...] = Field(default=())
    """Optional filter on outcome bucket(s). Empty = all outcomes."""

    user_id: str | None = Field(default=None, max_length=64)
    """Optional user filter. None = whole tenant."""

    text_match: str | None = Field(default=None)
    """Optional substring / semantic match against
    ``lessons_pii_redacted``."""

    since: datetime | None = Field(default=None)
    until: datetime | None = Field(default=None)
    limit: int = Field(default=10, ge=1, le=200)


class ReflectionRetrievalKey(BaseModel):
    """Opaque-ish key the sink returns after writing. The cognitive
    loop's context-retrieval step uses this to surface the row when a
    similar action class comes up next."""

    model_config = ConfigDict(frozen=True)

    key: str = Field(..., min_length=1, max_length=128)
    action_class: str
    tenant_id: str


class ReflectionRetrievalResult(BaseModel):
    """Retrieval response shape."""

    model_config = ConfigDict(frozen=True)

    rows: list[ReflectionRow] = Field(default_factory=list)
    total_matched: int = Field(default=0, ge=0)
    truncated: bool = Field(default=False)


__all__ = [
    "ReflectionOutcome",
    "ReflectionQuery",
    "ReflectionRetrievalKey",
    "ReflectionRetrievalResult",
    "ReflectionRow",
]
