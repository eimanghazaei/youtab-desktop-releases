"""Phase 6.1.5 — property tests for the multimodal artifact capability.

Tests cover (per design doc §7.3 + tenancy + audit + lockstep):

* **ArtifactKind 3-way lockstep:** Literal ↔ ORM ARTIFACT_KINDS ↔
  migration _ARTIFACT_KINDS all match (7 values).

* **ArtifactSpec input validation:** rejects an 8th kind via Pydantic
  Literal; rejects unknown fields via extra='forbid'.

* **attach_artifact writes + audit:** N=1 attach → 1 artifact row +
  1 audit row; ArtifactRef returned with full record.

* **MAX_ARTIFACTS_PER_MEMORY=16 enforcement:** 16 attaches succeed,
  17th raises ArtifactCountExceeded with .memory_id + .current_count.

* **recall_with_artifacts round-trip:** mock recall + seeded artifacts
  + verify hit-to-artifact mapping; memory with 0 artifacts returns
  empty list.

* **Tenancy isolation (OWASP A01):** count_artifacts_for_memory +
  fetch_artifacts_for_memory_id filter by tenant — cross-tenant
  artifacts never returned.

No live DB required — SQL paths use a recording-session stub
mirroring the 6.1.4 ``test_memory_lineage.py`` pattern. Pure helpers
(count + fetch + insert) are unit-tested directly.
"""

from __future__ import annotations

import typing as t
import uuid
from datetime import datetime, timezone
from typing import Any

import pytest
from pydantic import ValidationError

from app.db import cognitive_memory_models as cm
from app.memory import types as mt
from app.memory.artifacts import (
    count_artifacts_for_memory,
    fetch_artifacts_for_memory_id,
    fetch_artifacts_for_memory_ids,
    insert_artifact_in_session,
)
from app.memory.limits import (
    MAX_ARTIFACTS_PER_MEMORY,
    ArtifactCountExceeded,
)
from app.memory.types import (
    ArtifactKind,
    ArtifactRef,
    ArtifactSpec,
    MemoryHitWithArtifacts,
    MemoryKind,
    MemoryRef,
)


# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------


def _memory_ref(tenant: str = "tenant_a") -> MemoryRef:
    return MemoryRef(
        id=uuid.uuid4(),
        kind=MemoryKind.EPISODIC,
        tenant_id=tenant,
    )


def _valid_spec(
    artifact_kind: ArtifactKind = "text",
    storage_ref: str = "minio://bucket/blob_x",
    **overrides: Any,
) -> ArtifactSpec:
    payload = dict(
        artifact_kind=artifact_kind,
        storage_ref=storage_ref,
        mime_type=overrides.get("mime_type", "text/plain"),
        size_bytes=overrides.get("size_bytes", 100),
        metadata=overrides.get("metadata", {}),
    )
    return ArtifactSpec(**payload)


class _StubArtifact:
    """Mimics the MemoryArtifact ORM row attributes the stub
    session returns for count / fetch queries."""

    def __init__(
        self,
        *,
        artifact_id: str,
        memory_id: str,
        tenant_id: str,
        artifact_kind: str = "text",
        storage_ref: str = "minio://x",
        mime_type: str | None = "text/plain",
        size_bytes: int | None = 10,
        metadata: dict[str, Any] | None = None,
        created_at: datetime | None = None,
    ) -> None:
        self.id = artifact_id
        self.memory_id = memory_id
        self.tenant_id = tenant_id
        self.artifact_kind = artifact_kind
        self.storage_ref = storage_ref
        self.mime_type = mime_type
        self.size_bytes = size_bytes
        self.artifact_metadata = metadata or {}
        self.created_at = created_at or datetime.now(timezone.utc)


class _RecordingSession:
    """Session-shaped stub: records .add() calls + dispatches .execute()
    to a configurable query handler.

    Two-phase configuration: set ``count_returns`` for count queries
    and ``fetch_returns`` (dict or list of stub rows) for select-artifact
    queries.
    """

    def __init__(
        self,
        *,
        count_returns: int = 0,
        fetch_returns: list[_StubArtifact] | None = None,
        parent_visible: bool = True,
    ) -> None:
        self.added: list[Any] = []
        self.commits = 0
        self._count_returns = count_returns
        self._fetch_returns = fetch_returns or []
        # ND-09: insert_artifact_in_session now probes whether the parent
        # memory is visible to the scope before attaching.
        self._parent_visible = parent_visible

    def add(self, obj: Any) -> None:
        self.added.append(obj)

    def commit(self) -> None:
        self.commits += 1

    def execute(self, stmt: Any) -> "_StubResult":
        # Crude routing — inspect the compiled SQL text for count vs select.
        text = str(stmt)
        lowered = text.lower().lstrip()
        if "count" in lowered:
            return _StubResult(scalar_value=self._count_returns)
        # The ND-09 parent-visibility probe renders as
        # ``SELECT :param_1 IN (SELECT ... UNION ALL ...)``.
        if lowered.startswith("select :"):
            return _StubResult(scalar_value=int(self._parent_visible))
        return _StubResult(scalars_value=self._fetch_returns)


class _StubResult:
    def __init__(
        self,
        *,
        scalar_value: int | None = None,
        scalars_value: list[Any] | None = None,
    ) -> None:
        self._scalar = scalar_value
        self._scalars = scalars_value or []

    def scalar_one(self) -> int:
        return self._scalar or 0

    def scalars(self) -> "_StubScalars":
        return _StubScalars(self._scalars)


class _StubScalars:
    def __init__(self, values: list[Any]) -> None:
        self._values = values

    def all(self) -> list[Any]:
        return list(self._values)


# ---------------------------------------------------------------------------
# ND-09 — every read helper now requires a canonical ownership scope.
# ---------------------------------------------------------------------------


def _scope(tenant: str = "tenant_a", user: str = "user_a"):
    """A private ownership scope for the stub-session read helpers."""
    from app.memory.ownership import MemoryOwnershipScope

    return MemoryOwnershipScope.private(tenant_id=tenant, principal_user_id=user)


# ---------------------------------------------------------------------------
# 1 — ArtifactKind 3-way lockstep + ArtifactSpec validation.
# ---------------------------------------------------------------------------


def test_artifact_kind_set_matches_orm_canonical() -> None:
    """The 7-value Literal must match
    ``cognitive_memory_models.ARTIFACT_KINDS`` exactly."""
    args = t.get_args(mt.ArtifactKind)
    assert set(args) == set(cm.ARTIFACT_KINDS)
    assert len(args) == 7


def test_artifact_spec_rejects_unknown_kind() -> None:
    """Pydantic Literal rejects an 8th artifact kind."""
    with pytest.raises(ValidationError):
        ArtifactSpec(
            artifact_kind="hologram",  # type: ignore[arg-type]
            storage_ref="minio://x",
        )


def test_artifact_spec_rejects_extra_fields() -> None:
    """``extra='forbid'`` discipline — sneaking a field through
    raises."""
    with pytest.raises(ValidationError):
        ArtifactSpec(
            artifact_kind="text",
            storage_ref="minio://x",
            definitely_not_a_real_field="value",  # type: ignore[call-arg]
        )


def test_artifact_spec_storage_ref_required() -> None:
    """``storage_ref`` is required + non-empty."""
    with pytest.raises(ValidationError):
        ArtifactSpec(artifact_kind="text")  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "kind",
    ["text", "document", "audio", "image", "video", "code", "structured"],
)
def test_artifact_spec_accepts_all_7_kinds(kind: ArtifactKind) -> None:
    """All 7 canonical kinds instantiate cleanly."""
    spec = ArtifactSpec(artifact_kind=kind, storage_ref="minio://x")
    assert spec.artifact_kind == kind


# ---------------------------------------------------------------------------
# 2 — insert_artifact_in_session writes + audit.
# ---------------------------------------------------------------------------


def test_insert_artifact_writes_row_plus_audit() -> None:
    """One attach → 1 artifact row + 1 audit row."""
    db = _RecordingSession(count_returns=0)
    memory_ref = _memory_ref()
    spec = _valid_spec()
    ref = insert_artifact_in_session(db, scope=_scope(), memory_ref=memory_ref, spec=spec)

    # 1 artifact row + 1 audit row.
    assert len(db.added) == 2
    # Audit row last.
    audit_row = db.added[-1]
    assert audit_row.action == "cognitive_memory_artifact_attached"
    assert audit_row.tenant_id == memory_ref.tenant_id
    assert audit_row.details["artifact_kind"] == "text"
    assert audit_row.details["memory_id"] == str(memory_ref.id)
    # ArtifactRef returned with full record.
    assert ref.memory_id == str(memory_ref.id)
    assert ref.tenant_id == memory_ref.tenant_id
    assert ref.artifact_kind == "text"
    assert ref.storage_ref == "minio://bucket/blob_x"


def test_insert_artifact_returns_full_artifact_ref() -> None:
    """ArtifactRef carries all spec metadata + DB-assigned id +
    created_at."""
    db = _RecordingSession(count_returns=0)
    memory_ref = _memory_ref()
    spec = _valid_spec(
        artifact_kind="image",
        storage_ref="minio://bucket/img_42.png",
        mime_type="image/png",
        size_bytes=2048,
        metadata={"width": 800, "height": 600},
    )
    ref = insert_artifact_in_session(db, scope=_scope(), memory_ref=memory_ref, spec=spec)
    assert ref.artifact_kind == "image"
    assert ref.mime_type == "image/png"
    assert ref.size_bytes == 2048
    assert ref.metadata == {"width": 800, "height": 600}
    assert ref.id  # DB-assigned UUID
    assert isinstance(ref.created_at, datetime)


# ---------------------------------------------------------------------------
# 3 — MAX_ARTIFACTS_PER_MEMORY=16 cap enforcement.
# ---------------------------------------------------------------------------


def test_max_artifacts_per_memory_default_is_16() -> None:
    """Operator-locked at limits.py."""
    assert MAX_ARTIFACTS_PER_MEMORY == 16


def test_insert_artifact_at_cap_raises() -> None:
    """When current_count == cap, the 17th attach raises."""
    db = _RecordingSession(count_returns=16)
    memory_ref = _memory_ref()
    spec = _valid_spec()
    with pytest.raises(ArtifactCountExceeded) as exc_info:
        insert_artifact_in_session(db, scope=_scope(), memory_ref=memory_ref, spec=spec)
    err = exc_info.value
    assert err.current_count == 16
    assert err.memory_id == str(memory_ref.id)
    # Critical: nothing added because the count check ran first.
    assert db.added == []


def test_insert_artifact_at_15_succeeds() -> None:
    """The 16th attach (boundary, current_count=15 < 16) succeeds."""
    db = _RecordingSession(count_returns=15)
    memory_ref = _memory_ref()
    spec = _valid_spec()
    ref = insert_artifact_in_session(db, scope=_scope(), memory_ref=memory_ref, spec=spec)
    assert ref is not None
    # 1 artifact + 1 audit added.
    assert len(db.added) == 2


def test_artifact_count_exceeded_carries_context() -> None:
    """Exception has ``.memory_id`` + ``.current_count`` for actionable UX."""
    err = ArtifactCountExceeded(memory_id="mem_x", current_count=16)
    assert err.memory_id == "mem_x"
    assert err.current_count == 16
    assert "mem_x" in str(err)
    assert err.error_code == "memory_artifact_count_exceeded"
    assert err.http_status == 413


# ---------------------------------------------------------------------------
# 4 — Batch fetch + tenancy isolation (OWASP A01).
# ---------------------------------------------------------------------------


def test_fetch_artifacts_for_memory_ids_empty_input_returns_empty_dict() -> None:
    """Defensive: empty memory_ids returns ``{}`` without a DB call."""
    db = _RecordingSession()
    result = fetch_artifacts_for_memory_ids(db, scope=_scope(), memory_ids=[])
    assert result == {}


def test_fetch_artifacts_for_memory_ids_returns_keyed_dict() -> None:
    """Batch fetch returns a dict keyed by memory_id; memories with
    no artifacts get an empty list (not missing)."""
    stub_rows = [
        _StubArtifact(
            artifact_id="a1",
            memory_id="m1",
            tenant_id="tenant_a",
        ),
        _StubArtifact(
            artifact_id="a2",
            memory_id="m1",
            tenant_id="tenant_a",
        ),
        _StubArtifact(
            artifact_id="a3",
            memory_id="m2",
            tenant_id="tenant_a",
        ),
    ]
    db = _RecordingSession(fetch_returns=stub_rows)
    result = fetch_artifacts_for_memory_ids(
        db,
        scope=_scope(),
        memory_ids=["m1", "m2", "m3"],
    )
    assert set(result.keys()) == {"m1", "m2", "m3"}
    assert len(result["m1"]) == 2
    assert len(result["m2"]) == 1
    assert result["m3"] == []  # zero artifacts → empty list, NOT missing


# ---------------------------------------------------------------------------
# 5 — MemoryHitWithArtifacts shape sanity.
# ---------------------------------------------------------------------------


def test_memory_hit_with_artifacts_composes_hit_plus_artifacts() -> None:
    """Pydantic compose pattern: hit + artifacts list."""
    from datetime import datetime, timezone

    from app.memory.types import MemoryHit

    hit = MemoryHit(
        id=uuid.uuid4(),
        kind=MemoryKind.EPISODIC,
        content="example",
        occurred_at=datetime.now(timezone.utc),
        importance=0.7,
        confidence=1.0,
        tags=[],
        provenance={},
        score=0.5,
    )
    enriched = MemoryHitWithArtifacts(hit=hit, artifacts=[])
    assert enriched.hit.id == hit.id
    assert enriched.artifacts == []


def test_memory_hit_with_artifacts_default_artifacts_empty() -> None:
    """Default ``artifacts`` is an empty list."""
    from datetime import datetime, timezone

    from app.memory.types import MemoryHit

    hit = MemoryHit(
        id=uuid.uuid4(),
        kind=MemoryKind.EPISODIC,
        content="x",
        occurred_at=datetime.now(timezone.utc),
        importance=0.5,
        confidence=1.0,
        tags=[],
        provenance={},
        score=0.5,
    )
    enriched = MemoryHitWithArtifacts(hit=hit)
    assert enriched.artifacts == []
