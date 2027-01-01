"""Tests for ``app.cognitive.timeline``."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.cognitive.contracts_test_helpers import assert_protocol_conforms
from app.cognitive.timeline import (
    CausalLinkResolver,
    TimelineEvent,
    TimelineReader,
    TimelineWriter,
)
from app.cognitive.timeline.models import TimelineEventKind
from app.cognitive.timeline.protocols import (
    DefaultCausalLinkResolver,
    DefaultTimelineReader,
    DefaultTimelineWriter,
)


# ---------------------------------------------------------------------------
# Protocol conformance.
# ---------------------------------------------------------------------------


def test_default_writer_conforms():
    assert_protocol_conforms(DefaultTimelineWriter(), TimelineWriter)


def test_default_reader_conforms():
    assert_protocol_conforms(DefaultTimelineReader(), TimelineReader)


def test_default_resolver_conforms():
    assert_protocol_conforms(DefaultCausalLinkResolver(), CausalLinkResolver)


# ---------------------------------------------------------------------------
# Shape validation.
# ---------------------------------------------------------------------------


def test_event_kind_open_enum():
    event = TimelineEvent(
        event_id="e_1",
        tenant_id="tenant_a",
        kind=TimelineEventKind.AGENT_ACTION,
        occurred_at=datetime.now(timezone.utc),
    )
    assert event.kind == TimelineEventKind.AGENT_ACTION


def test_event_frozen():
    event = TimelineEvent(
        event_id="e_1",
        tenant_id="tenant_a",
        kind=TimelineEventKind.SYSTEM_EVENT,
        occurred_at=datetime.now(timezone.utc),
    )
    with pytest.raises(Exception):
        event.payload = {"mutated": True}
