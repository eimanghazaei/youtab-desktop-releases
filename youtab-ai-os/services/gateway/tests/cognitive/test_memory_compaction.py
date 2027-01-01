"""Phase 6.1.8 — property tests for compaction + write-threshold + decay_log.

Tests cover (per operator-locked invariants):

* **Classifier purity** — classify_high_signal + is_compaction_candidate
  are pure functions, exercised exhaustively without a DB.
* **Write-threshold gate** — RememberResult.dropped default + field
  contract (the runtime path is covered by integration tests under
  Phase 6.1.9 wire-through).
* **Non-destructive candidate analysis + audit** — recording-session stub
  proves maintenance scoring never supplies lifecycle authority.
* **High-signal preservation** — force_persist / category=preference /
  category=project rows are NEVER swept (operator caution 2026-05-16).
* **Cross-tenant defence (OWASP A01)** — the bus method's scope binds
  tenant; helper never sees a tenant_id outside its argument.
* **Decay log** — shape sanity + tenancy isolation.

No live DB required.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from app.memory.compaction import (
    COMPACTION_AGE_DAYS,
    COMPACTION_LOW_IMPORTANCE,
    COMPACTION_STALE_DAYS,
    CompactionInProgress,
    classify_high_signal,
    is_compaction_candidate,
    run_compaction_in_session,
)
from app.memory.decay_log import DECAY_LOG_DEFAULT_WINDOW_DAYS
from app.memory.tombstone import ForgetDisposition, ForgetOutcome
from app.memory.types import (
    CompactionResult,
    DecayEvent,
    MemoryKind,
    MemoryRef,
    RedactionState,
    RememberResult,
)

# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------


def _now() -> datetime:
    return datetime.now(UTC)


class _FakeRow:
    """Duck-type for MemoryEpisodic row used by classifier tests."""

    def __init__(
        self,
        *,
        importance: float = 0.5,
        last_accessed_at: datetime | None = None,
        created_at: datetime | None = None,
        cognitive_category: str = "episodic",
        pinned: bool = False,
        row_id: str | None = None,
    ) -> None:
        self.id = row_id or str(uuid.uuid4())
        self.importance = importance
        self.last_accessed_at = last_accessed_at
        self.created_at = created_at
        self.cognitive_category = cognitive_category
        self.pinned = pinned


class _FakeStore:
    """Minimal MemoryStore-shaped stub for run_compaction_in_session."""

    def __init__(self) -> None:
        self.forgotten: list[MemoryRef] = []

    def soft_forget(self, ref: MemoryRef, reason: str) -> ForgetOutcome:
        """Return the archived disposition the real store now returns.

        ``run_compaction_in_session`` reads the outcome to count what actually
        happened rather than counting attempts, so a stub returning ``None``
        no longer conforms to ``_StoreLike``.
        """
        self.forgotten.append(ref)
        return ForgetOutcome(
            disposition=ForgetDisposition.ARCHIVED,
            reason=reason,
        )


class _RecordingSession:
    """Session-shaped stub with configurable execute() result list."""

    def __init__(self, *, rows: list[_FakeRow] | None = None) -> None:
        self.added: list[Any] = []
        self.commits = 0
        self._rows = rows or []

    def add(self, obj: Any) -> None:
        self.added.append(obj)

    def commit(self) -> None:
        self.commits += 1

    def execute(self, stmt: Any) -> _StubResult:
        return _StubResult(rows=self._rows)


class _StubResult:
    def __init__(self, *, rows: list[_FakeRow]) -> None:
        self._rows = rows

    def scalars(self) -> _StubScalars:
        return _StubScalars(self._rows)


class _StubScalars:
    def __init__(self, rows: list[_FakeRow]) -> None:
        self._rows = rows

    def all(self) -> list[_FakeRow]:
        return list(self._rows)


# ---------------------------------------------------------------------------
# 1 — Classifier purity.
# ---------------------------------------------------------------------------


def _operator_scope():
    """ND-09: a compaction sweep is organization-wide by declaration."""
    from app.memory.ownership import MemoryOwnershipScope

    return MemoryOwnershipScope.organization_operator(
        tenant_id="tenant_a", principal_user_id="operator_a"
    )


def test_classify_high_signal_pinned_row() -> None:
    row = _FakeRow(pinned=True, cognitive_category="episodic")
    assert classify_high_signal(row) is True


def test_classify_high_signal_preference_category() -> None:
    row = _FakeRow(cognitive_category="preference")
    assert classify_high_signal(row) is True


def test_classify_high_signal_project_category() -> None:
    row = _FakeRow(cognitive_category="project")
    assert classify_high_signal(row) is True


def test_classify_high_signal_low_value_episodic() -> None:
    row = _FakeRow(cognitive_category="episodic", pinned=False, importance=0.1)
    assert classify_high_signal(row) is False


@pytest.mark.parametrize(
    "category",
    ["semantic", "procedural", "temporal", "relational", "emotional_contextual"],
)
def test_classify_high_signal_non_preserved_categories(category: str) -> None:
    """Only preference + project are preserved at the category level."""
    row = _FakeRow(cognitive_category=category, pinned=False)
    assert classify_high_signal(row) is False


def test_is_compaction_candidate_old_stale_low_importance() -> None:
    now = _now()
    row = _FakeRow(
        importance=0.1,
        created_at=now - timedelta(days=60),
        last_accessed_at=now - timedelta(days=30),
    )
    assert is_compaction_candidate(row, now=now) is True


def test_is_compaction_candidate_recent_row_not_candidate() -> None:
    now = _now()
    row = _FakeRow(
        importance=0.1,
        created_at=now - timedelta(days=5),
        last_accessed_at=now - timedelta(days=1),
    )
    # Row is too young (< 30 days).
    assert is_compaction_candidate(row, now=now) is False


def test_is_compaction_candidate_high_importance_not_candidate() -> None:
    now = _now()
    row = _FakeRow(
        importance=0.9,
        created_at=now - timedelta(days=60),
        last_accessed_at=now - timedelta(days=30),
    )
    assert is_compaction_candidate(row, now=now) is False


def test_is_compaction_candidate_recently_accessed_not_candidate() -> None:
    now = _now()
    row = _FakeRow(
        importance=0.1,
        created_at=now - timedelta(days=60),
        last_accessed_at=now - timedelta(hours=2),
    )
    # Recently accessed → preserved.
    assert is_compaction_candidate(row, now=now) is False


# ---------------------------------------------------------------------------
# 2 — Compaction orchestrator.
# ---------------------------------------------------------------------------


def test_run_compaction_emits_completed_audit() -> None:
    """Compaction writes a memory_compaction_audit row + a MemoryAudit
    row with the COMPLETED kind."""
    db = _RecordingSession(rows=[])
    store = _FakeStore()
    result = run_compaction_in_session(db, store, scope=_operator_scope(), actor="system")
    # Two adds: 1 compaction-audit row + 1 generic audit row.
    assert len(db.added) == 2
    audit_actions = [getattr(r, "action", None) for r in db.added]
    assert "cognitive_memory_compaction_completed" in audit_actions
    assert isinstance(result, CompactionResult)
    assert result.rows_examined == 0
    assert result.rows_forgotten == 0


def test_run_compaction_analyzes_stale_low_importance_rows_without_forgetting() -> None:
    now = _now()
    stale_row = _FakeRow(
        importance=0.1,
        created_at=now - timedelta(days=60),
        last_accessed_at=now - timedelta(days=30),
        cognitive_category="episodic",
    )
    db = _RecordingSession(rows=[stale_row])
    store = _FakeStore()
    result = run_compaction_in_session(db, store, scope=_operator_scope(), actor="system", now=now)
    assert result.rows_examined == 1
    assert result.rows_forgotten == 0
    assert store.forgotten == []
    compaction_audit = next(row for row in db.added if hasattr(row, "summary"))
    assert compaction_audit.summary["candidates_preserved_count"] == 1
    assert compaction_audit.summary["mutation_authorized"] is False


def test_run_compaction_preserves_pinned_rows() -> None:
    """High-signal preservation: pinned rows match criteria but are
    preserved + counted."""
    now = _now()
    pinned_row = _FakeRow(
        importance=0.1,
        created_at=now - timedelta(days=60),
        last_accessed_at=now - timedelta(days=30),
        cognitive_category="episodic",
        pinned=True,
    )
    db = _RecordingSession(rows=[pinned_row])
    store = _FakeStore()
    result = run_compaction_in_session(db, store, scope=_operator_scope(), actor="system", now=now)
    assert result.high_signal_preserved == 1
    assert result.rows_forgotten == 0
    assert store.forgotten == []


def test_run_compaction_preserves_preference_category() -> None:
    now = _now()
    pref_row = _FakeRow(
        importance=0.1,
        created_at=now - timedelta(days=60),
        last_accessed_at=now - timedelta(days=30),
        cognitive_category="preference",
    )
    db = _RecordingSession(rows=[pref_row])
    store = _FakeStore()
    result = run_compaction_in_session(db, store, scope=_operator_scope(), actor="system", now=now)
    assert result.high_signal_preserved == 1
    assert result.rows_forgotten == 0


def test_run_compaction_preserves_project_category() -> None:
    now = _now()
    proj_row = _FakeRow(
        importance=0.1,
        created_at=now - timedelta(days=60),
        last_accessed_at=now - timedelta(days=30),
        cognitive_category="project",
    )
    db = _RecordingSession(rows=[proj_row])
    store = _FakeStore()
    result = run_compaction_in_session(db, store, scope=_operator_scope(), actor="system", now=now)
    assert result.high_signal_preserved == 1
    assert result.rows_forgotten == 0


def test_run_compaction_dry_run_skips_soft_forget() -> None:
    now = _now()
    stale_row = _FakeRow(
        importance=0.1,
        created_at=now - timedelta(days=60),
        last_accessed_at=now - timedelta(days=30),
        cognitive_category="episodic",
    )
    db = _RecordingSession(rows=[stale_row])
    store = _FakeStore()
    result = run_compaction_in_session(
        db, store, scope=_operator_scope(), actor="system", now=now, dry_run=True
    )
    # Dry run still writes audit but does NOT call soft_forget.
    assert result.rows_forgotten == 0
    assert store.forgotten == []
    assert result.dry_run is True


# ---------------------------------------------------------------------------
# 3 — Write-threshold gate (RememberResult contract).
# ---------------------------------------------------------------------------


def test_remember_result_dropped_field_defaults_false() -> None:
    """Backward compat: existing RememberResult callers don't supply
    the new field and get False by default."""
    result = RememberResult(
        ref=MemoryRef(id=uuid.uuid4(), kind=MemoryKind.EPISODIC, tenant_id="t"),
        redaction_state=RedactionState.NONE,
        importance=0.5,
        embedded=True,
    )
    assert result.dropped is False


def test_remember_result_dropped_when_set() -> None:
    """Phase 6.1.8 callers explicitly set dropped=True on drop."""
    result = RememberResult(
        ref=MemoryRef(id=uuid.UUID(int=0), kind=MemoryKind.EPISODIC, tenant_id="t"),
        redaction_state=RedactionState.REFUSED,
        importance=0.1,
        embedded=False,
        dropped=True,
    )
    assert result.dropped is True
    assert result.redaction_state == RedactionState.REFUSED


# ---------------------------------------------------------------------------
# 4 — DecayEvent shape sanity.
# ---------------------------------------------------------------------------


def test_decay_event_carries_compaction_kind() -> None:
    e = DecayEvent(
        event_kind="compaction_completed",
        tenant_id="tenant_a",
        occurred_at=_now(),
        rows_examined=100,
        rows_forgotten=20,
        high_signal_preserved=5,
    )
    assert e.event_kind == "compaction_completed"
    assert e.rows_forgotten == 20


def test_decay_log_default_window_is_7_days() -> None:
    assert DECAY_LOG_DEFAULT_WINDOW_DAYS == 7


def test_compaction_in_progress_exception_carries_tenant() -> None:
    err = CompactionInProgress(tenant_id="tenant_x")
    assert err.tenant_id == "tenant_x"
    assert "tenant_x" in str(err)


# ---------------------------------------------------------------------------
# 5 — Selection-criteria env-var defaults.
# ---------------------------------------------------------------------------


def test_compaction_age_days_default() -> None:
    assert COMPACTION_AGE_DAYS == 30


def test_compaction_stale_days_default() -> None:
    assert COMPACTION_STALE_DAYS == 14


def test_compaction_low_importance_default() -> None:
    assert pytest.approx(0.3) == COMPACTION_LOW_IMPORTANCE
