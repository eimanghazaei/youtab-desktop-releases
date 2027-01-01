"""Consolidation reports durable promotions, not attempted writes."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from app.memory import consolidation
from app.memory.types import MemoryScope

pytestmark = pytest.mark.asyncio


@dataclass(frozen=True)
class _Receipt:
    dropped: bool


class _Store:
    def fetch_short_term(self, *, scope, run_id):
        del scope, run_id
        return [
            SimpleNamespace(
                id="short-persisted",
                content="durable evidence",
                occurred_at=datetime(2026, 8, 20, tzinfo=UTC),
                role="user",
                seq=1,
            ),
            SimpleNamespace(
                id="short-dropped",
                content="policy declined this write",
                occurred_at=datetime(2026, 8, 20, tzinfo=UTC),
                role="assistant",
                seq=2,
            ),
        ]


class _Bus:
    def __init__(self):
        self.attempted = []

    async def remember(self, event):
        self.attempted.append(event)
        return _Receipt(dropped="declined" in event.content)

    async def reflect(self, scope):
        del scope
        return SimpleNamespace(insights=[])


async def test_dropped_consolidation_write_is_not_counted_as_promoted(monkeypatch):
    bus = _Bus()
    monkeypatch.setattr(consolidation, "get_memory_store", lambda: _Store())
    monkeypatch.setattr(consolidation, "get_memory_bus", lambda: bus)

    report = await consolidation.consolidate_run(
        MemoryScope(tenant_id="tenant-1", user_id="user-1", run_id="run-1")
    )

    assert len(bus.attempted) == 2, "bounded security must not suppress eligible attempts"
    assert report == {"promoted": 1, "reflections": 0}


async def test_missing_consolidation_receipt_is_not_persistence(monkeypatch):
    class ReceiptlessBus(_Bus):
        async def remember(self, event):
            self.attempted.append(event)

    bus = ReceiptlessBus()
    monkeypatch.setattr(consolidation, "get_memory_store", lambda: _Store())
    monkeypatch.setattr(consolidation, "get_memory_bus", lambda: bus)

    report = await consolidation.consolidate_run(
        MemoryScope(tenant_id="tenant-1", user_id="user-1", run_id="run-1")
    )

    assert len(bus.attempted) == 2
    assert report["promoted"] == 0
