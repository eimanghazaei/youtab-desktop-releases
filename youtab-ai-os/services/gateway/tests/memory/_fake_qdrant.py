"""An in-memory Qdrant stand-in that records upserts and deletes.

Qdrant is not available in the unit environment, so the drain is exercised
against this fake, which satisfies the same narrow ``QdrantLike`` surface the
drain uses (``collection_exists`` / ``create_collection`` / ``upsert`` /
``delete``) and lets a test read back exactly which points exist. What this
does NOT exercise is a real Qdrant's own persistence, vector index, or its
delete-by-filter semantics — those need a live Qdrant and are called out in the
report.

Failure injection lets the tests prove the drain's delivery guarantees:

- ``fail_upsert_ids`` raises an ordinary ``Exception`` *before* applying, so the
  point is untouched — models a transient Qdrant error the drain must survive
  and retry (fail-visible).
- ``fail_delete_ids`` provides the same fail-before-effect control for deletes.
- ``crash_after`` applies the op and then raises :class:`SimulatedCrash`, a
  ``BaseException`` the drain does not catch — models the process being killed
  after Qdrant has taken the write but before the outbox row is marked done.
"""

from __future__ import annotations

from typing import Any


class SimulatedCrash(BaseException):
    """An abrupt kill. A BaseException so the drain's ``except Exception`` misses
    it and the session rolls back with no ``processed_at`` committed."""


class FakeQdrant:
    def __init__(self) -> None:
        # collection -> {point_id: {"vector": [...], "payload": {...}}}
        self.collections: dict[str, dict[str, dict[str, Any]]] = {}
        self.op_log: list[tuple[str, str, Any]] = []
        self.fail_upsert_ids: set[str] = set()
        self.fail_delete_ids: set[str] = set()
        self.crash_after: int | None = None
        self._op_count = 0

    # -- QdrantLike surface --------------------------------------------------

    def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self.collections

    def create_collection(self, collection_name: str, vectors_config: Any) -> None:
        self.collections.setdefault(collection_name, {})

    def upsert(self, collection_name: str, points: Any) -> None:
        for point in points:
            if point.id in self.fail_upsert_ids:
                raise RuntimeError(f"simulated transient upsert failure for {point.id}")
            self.collections.setdefault(collection_name, {})[point.id] = {
                "vector": list(point.vector),
                "payload": dict(point.payload or {}),
            }
            self.op_log.append(("upsert", collection_name, point.id))
            self._tick()

    def delete(self, collection_name: str, points_selector: Any) -> None:
        bucket = self.collections.setdefault(collection_name, {})
        for pid in points_selector.points:
            if pid in self.fail_delete_ids:
                raise RuntimeError(f"simulated transient delete failure for {pid}")
            bucket.pop(pid, None)
            self.op_log.append(("delete", collection_name, pid))
            self._tick()

    def _tick(self) -> None:
        self._op_count += 1
        if self.crash_after is not None and self._op_count >= self.crash_after:
            # The op above already applied; now die.
            self.crash_after = None
            raise SimulatedCrash("simulated process kill mid-batch")

    # -- test inspection -----------------------------------------------------

    def ids(self, collection_name: str) -> set[str]:
        return set(self.collections.get(collection_name, {}))

    def all_ids(self) -> set[str]:
        out: set[str] = set()
        for bucket in self.collections.values():
            out |= set(bucket)
        return out

    def total_points(self) -> int:
        return sum(len(bucket) for bucket in self.collections.values())

    def has(self, collection_name: str, point_id: str) -> bool:
        return point_id in self.collections.get(collection_name, {})

    def upsert_count(self) -> int:
        return sum(1 for op, _, _ in self.op_log if op == "upsert")
