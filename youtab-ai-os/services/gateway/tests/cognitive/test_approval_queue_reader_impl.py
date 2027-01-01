"""Phase 6.7.2 behavior tests for ApprovalQueueReaderImpl.

Covers §10 verification gate items 2 + 5 + 8 (the read-side gates).
Two defense layers are tested at different fidelity:

* **Candidate-filter defenses** (NOT EXISTS subquery on
  ``approval_decision`` + ``awaiting_approval = TRUE`` predicate on
  the candidate query). Tested against in-memory SQLite via the
  ``db`` fixture. Tests 1–8, 9, 10, 11 prove that the candidate
  filter excludes rows the reader should not even consider for the
  expiry path.

* **Inner race-guard defenses** (the Postgres-dialect
  ``pg_insert(...).from_select(...).where(EXISTS awaiting_approval
  = TRUE).on_conflict_do_nothing(index_where="decision='expired'")``
  statement inside ``_write_expired_decision``). These guard the
  snapshot-vs-commit window the candidate filter cannot cover.
  Validated by tests **9b** and **10b** against the real Postgres
  service container provided by Backend tests' CI job; tests skip
  cleanly when ``DATABASE_URL`` is not a Postgres URL (e.g. local
  pytest runs against SQLite). Additionally validated end-to-end at
  the SQL level by ``scripts/ops/dry_run_0029_on_vps.sh`` steps 4c
  + 4d (VPS-only; belt and suspenders for the runtime).

**Limitation acknowledged (Phase 8 backlog #194):** Backend tests
job currently has ``continue-on-error: true``, so a regression in
tests 9b/10b will NOT block CI until #194 ratchets the job to
blocking. The automated guard test EXISTS as a hard signal in run
output even now; gating on it requires #194 to land first. Strictly
better than the all-manual-VPS-only validation that 0021–0028 ship
with — and #197 (Phase 8 backlog) tracks extending this Postgres-
backed pattern to all prior migration assertions.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.admin.safety_controls.audit_kinds import COGNITIVE_APPROVAL_EXPIRED
from app.cognitive.feature_flags import invalidate_cache
from app.cognitive.loop._approval import (
    ApprovalQueueReaderImpl,
    _has_actionable_effect_binding,
)
from app.cognitive.loop.approval_models import ApprovalDecision
from app.cognitive.protocols.errors import NotImplementedYet
from app.cognitive.protocols.tenant_scope import TenantScope

# Register `cognitive_layer_flags` + `users` tables in Base.metadata so the
# foreign key cognitive_layer_flags.updated_by_user_id -> users.id resolves
# at Base.metadata.create_all() time. Production gets these registrations
# via the auth + admin import chain (e.g. app.main, app.auth.*,
# app.admin.users_routes); this unit test bypasses that chain. Without
# these two side-effect imports the first test pollutes Base.metadata
# mid-run (lazy import in feature_flags.py all_flags_for) and tests 2-N
# then ERROR at fixture setup with sqlalchemy.exc.NoReferencedTableError.
# Mechanical replication of PR #32 / Issue #29 fix pattern. See
# docs/progress/PHASE_C_PR29_COGNITIVE_APPROVAL_FK_METADATA_MINI.md for the
# full forensics and the NEW-6 tracking issue for this file's history.
from app.db.cognitive_loop_models import ApprovalDecisionRow, LoopCheckpointRow
from app.db.cognitive_models import CognitiveLayerFlag
from app.db.database import Base
from app.db.model_registry import register_all_models
from app.db.user_models import User  # noqa: F401
from app.memory.models import MemoryAudit


# ---------------------------------------------------------------------------
# Fixtures.
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_feature_flag_cache():
    """Drop module-level cognitive feature-flag cache before AND after every
    test. Each test seeds its own in-memory SQLite db; the process-global
    _CACHE in app.cognitive.feature_flags would otherwise leak stale flag
    snapshots across test boundaries (layer-2 of the NEW-6 / Issue #29
    defect class; layer-1 was the FK metadata resolution failure handled
    by the two side-effect imports added at module level above).

    For ApprovalQueueReaderImpl the dormant-path symptom is silent (unlike
    ApprovalDeciderImpl's loud ApprovalSubstrateDormant raise):
    list_pending() returns [] silently when the cache says
    cognitive_approval_enabled=False. The failure mode is
    `assert [] == ['cp-open']` in tests that seed a flag row but hit a
    stale cache entry from the prior test's invocation.

    Mirrors tests/cognitive/test_feature_flags.py canonical pattern.

    OWASP A04 (Insecure Design): module-level mutable cache must not bleed
    across test-isolation boundaries.
    """
    invalidate_cache()
    yield
    invalidate_cache()


@pytest.fixture
def db() -> Session:
    register_all_models()
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False)
    s = SessionLocal()
    try:
        yield s
    finally:
        s.close()


@pytest.fixture
def tenant_id() -> str:
    return "t-alpha"


@pytest.fixture
def scope(tenant_id: str) -> TenantScope:
    return TenantScope(
        tenant_id=tenant_id,
        user_id="u-reader",
        session_id="sess-1",
        request_trace_id="trace-1",
    )


def _enable_approval_flag(db: Session, tenant_id: str) -> None:
    row = CognitiveLayerFlag(
        tenant_id=tenant_id,
        flag_name="cognitive_approval_enabled",
        enabled=True,
        updated_at=datetime.now(timezone.utc),
        updated_by_user_id=None,
    )
    db.add(row)
    db.flush()


def _seed_checkpoint(
    db: Session,
    *,
    checkpoint_id: str,
    tenant_id: str,
    awaiting: bool = True,
    captured_at: datetime | None = None,
    approval_timeout_hours: int | None = None,
    effect_digest: str | None = "a" * 64,
    policy_epoch: str | None = "policy-2026-08-19",
    actor_user_id: str | None = "u-requester",
) -> LoopCheckpointRow:
    # Bound approval authority is valid only when its proposer identity exists
    # in the same tenant. Keep the shared SQLite/PostgreSQL fixture honest now
    # that migration 0082 enforces that relationship in PostgreSQL.
    resolved_actor_user_id = actor_user_id
    if resolved_actor_user_id is not None:
        actor = db.get(User, resolved_actor_user_id)
        if actor is not None and actor.org_id != tenant_id:
            # User primary keys are installation-global. A multi-tenant test
            # therefore needs a distinct principal instead of reusing one
            # identity across tenants, which the authority FK must reject.
            resolved_actor_user_id = f"{resolved_actor_user_id}:{tenant_id}"
            actor = db.get(User, resolved_actor_user_id)
        if actor is None:
            db.add(
                User(
                    id=resolved_actor_user_id,
                    org_id=tenant_id,
                    username=resolved_actor_user_id,
                    hashed_password="test-only-not-a-real-password-hash",
                )
            )
            db.flush()
    cp = LoopCheckpointRow(
        checkpoint_id=checkpoint_id,
        tenant_id=tenant_id,
        iteration_id=f"it-{checkpoint_id}",
        current_step="act",
        completed_steps=["prepare_context", "retrieve", "reason", "plan"],
        awaiting_approval=awaiting,
        captured_at=captured_at or datetime.now(timezone.utc),
        approval_timeout_hours=approval_timeout_hours,
        effect_digest=effect_digest,
        policy_epoch=policy_epoch,
        actor_user_id=resolved_actor_user_id,
    )
    db.add(cp)
    db.flush()
    return cp


def _seed_decision(
    db: Session,
    *,
    checkpoint_id: str,
    tenant_id: str,
    decision: str,
    decided_at: datetime | None = None,
) -> ApprovalDecisionRow:
    row = ApprovalDecisionRow(
        decision_id=str(uuid.uuid4()),
        tenant_id=tenant_id,
        checkpoint_id=checkpoint_id,
        decided_at=decided_at or datetime.now(timezone.utc),
        decided_by_role_id=None,
        decision=decision,
        decision_rationale=None,
    )
    db.add(row)
    db.flush()
    return row


# ---------------------------------------------------------------------------
# 1 — Dormant-by-flag short-circuit: returns [], no raise, no writes.
# ---------------------------------------------------------------------------


def test_list_pending_dormant_returns_empty_no_writes(
    db: Session, scope: TenantScope, tenant_id: str
):
    # Flag NOT enabled. Even seed a checkpoint to prove it would
    # otherwise appear in the result.
    _seed_checkpoint(db, checkpoint_id="cp-1", tenant_id=tenant_id)

    reader = ApprovalQueueReaderImpl(db)
    result = reader.list_pending(scope=scope)
    assert result == []

    # No expiry-side-effect writes happened.
    assert db.query(ApprovalDecisionRow).count() == 0
    assert db.query(MemoryAudit).count() == 0


# ---------------------------------------------------------------------------
# 2 — Tenant scoping: rows from other tenants excluded.
# ---------------------------------------------------------------------------


def test_list_pending_tenant_scoped(db: Session, scope: TenantScope, tenant_id: str):
    _enable_approval_flag(db, tenant_id)
    _enable_approval_flag(db, "t-beta")
    _seed_checkpoint(db, checkpoint_id="cp-mine", tenant_id=tenant_id)
    _seed_checkpoint(db, checkpoint_id="cp-theirs", tenant_id="t-beta")

    reader = ApprovalQueueReaderImpl(db)
    result = reader.list_pending(scope=scope)
    assert [v.checkpoint_id for v in result] == ["cp-mine"]


@pytest.mark.parametrize(
    ("effect_digest", "policy_epoch"),
    [(None, None), ("a" * 64, "legacy-unversioned")],
)
def test_list_pending_never_surfaces_unbound_historical_authority(
    db: Session,
    scope: TenantScope,
    tenant_id: str,
    effect_digest: str | None,
    policy_epoch: str | None,
) -> None:
    _enable_approval_flag(db, tenant_id)
    _seed_checkpoint(
        db,
        checkpoint_id="cp-non-authoritative",
        tenant_id=tenant_id,
        effect_digest=effect_digest,
        policy_epoch=policy_epoch,
    )

    assert ApprovalQueueReaderImpl(db).list_pending(scope=scope) == []
    assert db.query(ApprovalDecisionRow).count() == 0


@pytest.mark.parametrize("digest", ["A" * 64, "g" * 64, "a" * 63, "a" * 65])
def test_application_binding_validator_rejects_noncanonical_digest(digest: str) -> None:
    checkpoint = LoopCheckpointRow(
        checkpoint_id="cp-invalid-shape",
        tenant_id="t-alpha",
        iteration_id="it-invalid-shape",
        current_step="act",
        completed_steps=[],
        awaiting_approval=True,
        effect_digest=digest,
        policy_epoch="policy-current",
        actor_user_id="u-requester",
    )

    assert not _has_actionable_effect_binding(checkpoint)


def test_application_binding_validator_rejects_missing_actor() -> None:
    checkpoint = LoopCheckpointRow(
        effect_digest="a" * 64,
        policy_epoch="policy-current",
        actor_user_id=None,
    )
    assert not _has_actionable_effect_binding(checkpoint)


# ---------------------------------------------------------------------------
# 3 — NOT EXISTS filter: checkpoints with any decision are excluded.
# ---------------------------------------------------------------------------


def test_list_pending_filters_out_decided_checkpoints(
    db: Session, scope: TenantScope, tenant_id: str
):
    _enable_approval_flag(db, tenant_id)
    _seed_checkpoint(db, checkpoint_id="cp-open", tenant_id=tenant_id)
    _seed_checkpoint(db, checkpoint_id="cp-decided", tenant_id=tenant_id)
    _seed_decision(db, checkpoint_id="cp-decided", tenant_id=tenant_id, decision="approved")

    reader = ApprovalQueueReaderImpl(db)
    result = reader.list_pending(scope=scope)
    assert [v.checkpoint_id for v in result] == ["cp-open"]


# ---------------------------------------------------------------------------
# 4 — awaiting_approval=FALSE excludes the row.
# ---------------------------------------------------------------------------


def test_list_pending_excludes_not_awaiting(db: Session, scope: TenantScope, tenant_id: str):
    _enable_approval_flag(db, tenant_id)
    _seed_checkpoint(db, checkpoint_id="cp-active", tenant_id=tenant_id, awaiting=True)
    _seed_checkpoint(db, checkpoint_id="cp-inactive", tenant_id=tenant_id, awaiting=False)

    reader = ApprovalQueueReaderImpl(db)
    result = reader.list_pending(scope=scope)
    assert [v.checkpoint_id for v in result] == ["cp-active"]


# ---------------------------------------------------------------------------
# 5 — role_filter is None-only in 6.7.2; non-None raises NotImplementedYet.
# ---------------------------------------------------------------------------


def test_list_pending_role_filter_none_returns_results(
    db: Session, scope: TenantScope, tenant_id: str
):
    _enable_approval_flag(db, tenant_id)
    _seed_checkpoint(db, checkpoint_id="cp-1", tenant_id=tenant_id)

    reader = ApprovalQueueReaderImpl(db)
    result = reader.list_pending(scope=scope, role_filter=None)
    assert len(result) == 1


def test_list_pending_role_filter_non_none_raises_not_implemented(
    db: Session, scope: TenantScope, tenant_id: str
):
    """role_filter is stubbed in 6.7.2; real filtering lands in 6.7.5
    alongside the iteration -> role_id mapping in the capability-layer
    adapter. Non-None must raise loudly so callers can\'t silently
    rely on partial behaviour."""
    _enable_approval_flag(db, tenant_id)
    reader = ApprovalQueueReaderImpl(db)
    with pytest.raises(NotImplementedYet) as exc:
        reader.list_pending(scope=scope, role_filter="r-some-role")
    assert exc.value.phase == "6.7.5"


# ---------------------------------------------------------------------------
# 6 — On-read expiry happy path.
# ---------------------------------------------------------------------------


def test_list_pending_on_read_expiry_writes_decision_and_audit(
    db: Session, scope: TenantScope, tenant_id: str
):
    _enable_approval_flag(db, tenant_id)
    past = datetime.now(timezone.utc) - timedelta(hours=5)
    _seed_checkpoint(
        db,
        checkpoint_id="cp-expired",
        tenant_id=tenant_id,
        captured_at=past,
        approval_timeout_hours=4,  # 4h ago + 5h = past = expired
    )

    reader = ApprovalQueueReaderImpl(db)
    result = reader.list_pending(scope=scope)
    db.commit()

    # Checkpoint dropped from result list.
    assert result == []

    # Exactly one expired decision row + one audit row landed.
    expired_rows = (
        db.query(ApprovalDecisionRow).filter(ApprovalDecisionRow.decision == "expired").all()
    )
    assert len(expired_rows) == 1
    assert expired_rows[0].checkpoint_id == "cp-expired"
    assert expired_rows[0].decided_by_role_id is None  # no human decided

    audits = db.query(MemoryAudit).filter(MemoryAudit.action == COGNITIVE_APPROVAL_EXPIRED).all()
    assert len(audits) == 1
    assert audits[0].target_id == expired_rows[0].decision_id


# ---------------------------------------------------------------------------
# 7 — No expiry when approval_timeout_hours is None.
# ---------------------------------------------------------------------------


def test_list_pending_no_timeout_means_no_expiry(db: Session, scope: TenantScope, tenant_id: str):
    _enable_approval_flag(db, tenant_id)
    very_old = datetime.now(timezone.utc) - timedelta(days=365)
    _seed_checkpoint(
        db,
        checkpoint_id="cp-eternal",
        tenant_id=tenant_id,
        captured_at=very_old,
        approval_timeout_hours=None,
    )

    reader = ApprovalQueueReaderImpl(db)
    result = reader.list_pending(scope=scope)
    assert [v.checkpoint_id for v in result] == ["cp-eternal"]

    # No expiry side effects.
    assert (
        db.query(ApprovalDecisionRow).filter(ApprovalDecisionRow.decision == "expired").count() == 0
    )


# ---------------------------------------------------------------------------
# 8 — Expiry-vs-decide race guard (Q6.b).
# ---------------------------------------------------------------------------


def test_list_pending_expiry_skipped_when_decide_approved_landed_first(
    db: Session, scope: TenantScope, tenant_id: str
):
    """**Candidate-filter defense layer** (NOT the inner race guard).

    Validates that the candidate query's ``awaiting_approval = TRUE``
    predicate excludes checkpoints whose ``awaiting_approval`` was
    flipped to ``FALSE`` (the post-``decide(APPROVED)`` state). The
    expiry path is never entered because the candidate set excludes
    the row before the inner ``pg_insert`` runs.

    The Guard 2 inner race-guard (``WHERE EXISTS (awaiting_approval =
    TRUE)`` inside ``pg_insert.from_select``) covers a DIFFERENT case
    — the snapshot-vs-commit window where the candidate query and
    the concurrent ``decide(APPROVED)`` interleave at near-same
    instant under READ COMMITTED isolation, leaving the row in the
    candidate set but ``awaiting_approval=FALSE`` by write time.
    That race-guard mechanism is validated by ``test_*_pg_race_guard_
    expiry_vs_decide`` (Postgres-only) below + ``dry_run_0029_on_vps.sh``
    step 4d (VPS).
    """
    _enable_approval_flag(db, tenant_id)
    past = datetime.now(timezone.utc) - timedelta(hours=5)
    cp = _seed_checkpoint(
        db,
        checkpoint_id="cp-race",
        tenant_id=tenant_id,
        captured_at=past,
        approval_timeout_hours=4,
    )

    # Race simulation: a concurrent decide(APPROVED) committed first.
    # In real Postgres, the WHERE EXISTS guard inside the expiry INSERT
    # sees awaiting_approval=FALSE and matches 0 rows. On SQLite, the
    # same INSERT-SELECT-WHERE-EXISTS semantics apply.
    cp.awaiting_approval = False
    db.flush()

    reader = ApprovalQueueReaderImpl(db)
    result = reader.list_pending(scope=scope)
    db.commit()

    # The NOT EXISTS candidate filter would have ALREADY excluded cp-race
    # (because we don\'t have a decision row, the candidate filter would
    # actually include it). But the awaiting_approval=FALSE filter ALSO
    # excludes it from the candidate query. So zero candidates, zero expiry.
    #
    # However the deeper safety net is the WHERE EXISTS inside the
    # expiry INSERT. To exercise that layer specifically we\'d need to
    # mock the candidate query to include the row; that\'s done at the
    # dry-run SQL level (step 4f in dry_run_0029_on_vps.sh).
    assert result == []
    assert (
        db.query(ApprovalDecisionRow).filter(ApprovalDecisionRow.decision == "expired").count() == 0
    ), "expired row written despite decide(APPROVED) landing first"
    assert (
        db.query(MemoryAudit).filter(MemoryAudit.action == COGNITIVE_APPROVAL_EXPIRED).count() == 0
    ), "expired audit emitted despite decide(APPROVED) landing first"


# ---------------------------------------------------------------------------
# 9 — Idempotent expiry: a pre-existing expired row exists -> no double-write.
# ---------------------------------------------------------------------------


def test_list_pending_idempotent_when_already_expired(
    db: Session, scope: TenantScope, tenant_id: str
):
    """**Candidate-filter defense layer** (NOT the inner race guard).

    Validates that the candidate query's NOT EXISTS subquery on
    ``approval_decision`` excludes checkpoints that already have any
    decision row. The expiry path is never entered because the
    candidate set excludes the row before the inner ``pg_insert``
    runs.

    The Guard 1 inner race-guard (``ON CONFLICT DO NOTHING`` against
    the partial unique index
    ``ux_approval_decision_one_expired_per_checkpoint``) covers a
    DIFFERENT case — the snapshot-vs-commit window where two
    concurrent ``list_pending`` callers both see no-decision-yet and
    both attempt INSERT. That race-guard mechanism is validated by
    ``test_*_pg_race_guard_expiry_vs_expiry`` (Postgres-only) below +
    ``dry_run_0029_on_vps.sh`` step 4c (VPS).
    """
    _enable_approval_flag(db, tenant_id)
    past = datetime.now(timezone.utc) - timedelta(hours=5)
    _seed_checkpoint(
        db,
        checkpoint_id="cp-expired",
        tenant_id=tenant_id,
        captured_at=past,
        approval_timeout_hours=4,
    )
    _seed_decision(
        db,
        checkpoint_id="cp-expired",
        tenant_id=tenant_id,
        decision="expired",
    )

    audit_count_before = (
        db.query(MemoryAudit).filter(MemoryAudit.action == COGNITIVE_APPROVAL_EXPIRED).count()
    )

    reader = ApprovalQueueReaderImpl(db)
    result = reader.list_pending(scope=scope)
    db.commit()

    assert result == []
    # Still exactly one expired row (the pre-existing one); no second
    # row written.
    assert (
        db.query(ApprovalDecisionRow)
        .filter(
            ApprovalDecisionRow.checkpoint_id == "cp-expired",
            ApprovalDecisionRow.decision == "expired",
        )
        .count()
        == 1
    )
    # Audit count unchanged (no new audit emitted).
    audit_count_after = (
        db.query(MemoryAudit).filter(MemoryAudit.action == COGNITIVE_APPROVAL_EXPIRED).count()
    )
    assert audit_count_before == audit_count_after


# ---------------------------------------------------------------------------
# 10 — ApprovalCheckpointView has the 7 locked fields.
# ---------------------------------------------------------------------------


def test_view_fields_locked_at_seven(db: Session, scope: TenantScope, tenant_id: str):
    _enable_approval_flag(db, tenant_id)
    captured = datetime.now(timezone.utc) - timedelta(hours=1)
    _seed_checkpoint(
        db,
        checkpoint_id="cp-view",
        tenant_id=tenant_id,
        captured_at=captured,
        approval_timeout_hours=24,
    )

    reader = ApprovalQueueReaderImpl(db)
    result = reader.list_pending(scope=scope)
    assert len(result) == 1
    v = result[0]
    assert v.checkpoint_id == "cp-view"
    assert v.tenant_id == tenant_id
    assert v.iteration_id == "it-cp-view"
    assert v.current_step == "act"
    # Compare as int seconds rounding to avoid DB-roundtrip microsecond drift.
    v_cap = v.captured_at if v.captured_at.tzinfo else v.captured_at.replace(tzinfo=timezone.utc)
    assert abs((v_cap - captured).total_seconds()) < 1
    assert v.approval_timeout_hours == 24
    assert v.latest_decision is None


# ===========================================================================
# Postgres-backed race-guard tests (9b + 10b).
#
# These tests exercise the inner pg_insert race guards directly against the
# real Postgres service container provided by Backend tests' CI job. They
# bypass the candidate filter by calling _write_expired_decision directly,
# so the WHERE EXISTS + ON CONFLICT DO NOTHING statement is genuinely run
# against Postgres (the only DB engine that supports the partial-unique-
# index ON CONFLICT WHERE syntax used here).
#
# Skip behaviour: tests are skipped cleanly when DATABASE_URL is not a
# Postgres URL — local pytest runs against SQLite hit the skip; CI Backend
# tests job (DATABASE_URL=postgresql://...) runs them for real.
#
# Phase 8 backlog cross-references:
#   #194: Backend tests is currently continue-on-error: true. A regression
#         here surfaces in run output but does NOT block CI until #194
#         ratchets the job to blocking.
#   #197: Extends this Postgres-backed pattern to dry_run_*_on_vps.sh
#         assertions for all prior migrations (0021–0028).
# ===========================================================================


def _is_postgres_database_url() -> bool:
    """True iff DATABASE_URL points at a Postgres instance.

    Backend tests CI job sets ``DATABASE_URL=postgresql://youtab:youtab
    @localhost:5432/youtab_ai`` via the pgvector/pgvector:pg16 service
    container. Local pytest runs against SQLite leave DATABASE_URL
    unset (or pointing to a non-Postgres URL) and the dependent tests
    are skipped.
    """
    import os

    url = os.environ.get("DATABASE_URL", "")
    return url.startswith("postgresql://") or url.startswith("postgres://")


@pytest.fixture
def pg_db():
    """Real-Postgres session for race-guard integration tests.

    Yields a SQLAlchemy ``Session`` bound to the live Postgres
    service container. The session is rolled back at fixture teardown
    so test writes do not pollute the shared CI database state for
    sibling tests in the same run.

    **Skip semantics with anti-silent-skip CI guard:**

    * Local pytest (no ``GITHUB_ACTIONS`` env var, no Postgres
      ``DATABASE_URL``): ``pytest.skip(...)`` — clean skip.
    * CI Backend tests (``GITHUB_ACTIONS=true`` AND
      ``DATABASE_URL=postgresql://...``): runs for real.
    * CI but ``DATABASE_URL`` missing or not Postgres
      (broken-job config): ``pytest.fail(...)`` — loud, NOT
      silent. This catches the regression class where someone
      removes the service container or rewrites the DATABASE_URL
      env without updating these tests.

    The asymmetry is deliberate: skips are safe locally, but in CI
    these tests MUST run — they are the only automated validation
    of the inner race guards. A silent skip in CI would re-create
    the false-confidence trap the operator caught at 6.7.2 review.
    """
    import os

    in_ci = os.environ.get("GITHUB_ACTIONS", "").lower() == "true"

    if not _is_postgres_database_url():
        if in_ci:
            # Anti-silent-skip CI guard. These tests are the ONLY
            # automated validation of the inner race guards;
            # silently skipping them in CI re-creates the false-
            # confidence trap caught at 6.7.2 review. Fail loudly
            # so a broken CI job config (missing service container,
            # wrong DATABASE_URL) surfaces immediately.
            pytest.fail(
                "Postgres-backed race-guard test was about to silently "
                "skip in CI — DATABASE_URL is not a Postgres URL but "
                "GITHUB_ACTIONS=true. These tests are the only "
                "automated validation of the inner race guards "
                "(test_pg_race_guard_expiry_vs_decide + "
                "test_pg_race_guard_expiry_vs_expiry); skipping them "
                "in CI would create false confidence. Fix the CI job "
                "config (DATABASE_URL must point at the pgvector "
                "service container) or update this guard. Refusing "
                "to silently skip."
            )
        pytest.skip(
            "Postgres-backed race-guard test: DATABASE_URL is not a "
            "Postgres URL. Backend tests CI job provides this; local "
            "pytest runs against in-memory SQLite skip these tests."
        )

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    engine = create_engine(os.environ["DATABASE_URL"])
    SessionLocal = sessionmaker(bind=engine, autoflush=False)
    s = SessionLocal()
    try:
        yield s
    finally:
        # Roll back any uncommitted writes so we don't pollute shared
        # CI DB state for other tests running against the same engine.
        s.rollback()
        s.close()


# ---------------------------------------------------------------------------
# 9b — Postgres race-guard: expiry-vs-decide (Guard 2 / WHERE EXISTS).
# ---------------------------------------------------------------------------


def test_pg_race_guard_expiry_vs_decide(pg_db, tenant_id: str):
    """**Inner race-guard defense layer** (Guard 2 / Q6.b).

    Exercises the ``pg_insert(...).from_select(...).where(EXISTS
    awaiting_approval = TRUE)`` statement directly against real
    Postgres. Bypasses the candidate filter by calling
    ``_write_expired_decision`` on the impl, so the inner SQL runs
    even though the candidate query would have excluded the row.

    Setup simulates a concurrent ``decide(APPROVED)`` that committed
    first (awaiting_approval=FALSE in DB at the time the expiry
    INSERT runs). The WHERE EXISTS predicate matches 0 rows, the
    INSERT inserts 0 rows, RETURNING is empty, the impl returns
    None — no expired decision written, no audit emitted.

    This test would fail on SQLite because the Postgres-dialect
    ``pg_insert(...).on_conflict_do_nothing(index_where=...)``
    syntax does not compile against SQLite. Skipped cleanly when
    DATABASE_URL is not Postgres.
    """
    from app.cognitive.loop._approval import ApprovalQueueReaderImpl
    from datetime import datetime, timezone

    # Enable the flag for the tenant.
    _enable_approval_flag(pg_db, tenant_id)

    # Seed a checkpoint that LOOKS expired but is already decided
    # (awaiting_approval=FALSE in DB).
    past = datetime.now(timezone.utc) - timedelta(hours=5)
    cp = _seed_checkpoint(
        pg_db,
        checkpoint_id="cp-pg-race-decide",
        tenant_id=tenant_id,
        captured_at=past,
        approval_timeout_hours=4,
        awaiting=False,  # simulates decide(APPROVED) committed first
    )
    pg_db.flush()

    # Capture baseline counts BEFORE invoking the guard.
    expired_count_before = (
        pg_db.query(ApprovalDecisionRow)
        .filter(
            ApprovalDecisionRow.checkpoint_id == "cp-pg-race-decide",
            ApprovalDecisionRow.decision == "expired",
        )
        .count()
    )
    audit_count_before = (
        pg_db.query(MemoryAudit).filter(MemoryAudit.action == COGNITIVE_APPROVAL_EXPIRED).count()
    )

    # Call _write_expired_decision DIRECTLY, bypassing list_pending's
    # candidate filter. The inner pg_insert's WHERE EXISTS guard is
    # what we are testing.
    reader = ApprovalQueueReaderImpl(pg_db)
    now = datetime.now(timezone.utc)
    returned = reader._write_expired_decision(checkpoint=cp, now=now)
    pg_db.flush()

    # Guard 2 fired: WHERE EXISTS matched 0 rows -> no INSERT -> None.
    assert returned is None, (
        "Guard 2 should return None when awaiting_approval=FALSE; "
        "the WHERE EXISTS predicate matched 0 rows and the INSERT "
        "inserted nothing."
    )

    # NEGATIVE INVARIANTS: no row inserted, no audit emitted.
    expired_count_after = (
        pg_db.query(ApprovalDecisionRow)
        .filter(
            ApprovalDecisionRow.checkpoint_id == "cp-pg-race-decide",
            ApprovalDecisionRow.decision == "expired",
        )
        .count()
    )
    audit_count_after = (
        pg_db.query(MemoryAudit).filter(MemoryAudit.action == COGNITIVE_APPROVAL_EXPIRED).count()
    )
    assert expired_count_after == expired_count_before, (
        "Guard 2 failed to prevent the expiry INSERT despite " "awaiting_approval=FALSE."
    )
    assert audit_count_after == audit_count_before, (
        "Guard 2 path emitted an audit despite the INSERT not landing; "
        "audit should be gated on RETURNING being non-empty."
    )


# ---------------------------------------------------------------------------
# 10b — Postgres race-guard: expiry-vs-expiry (Guard 1 / ON CONFLICT).
# ---------------------------------------------------------------------------


def test_pg_race_guard_expiry_vs_expiry(pg_db, tenant_id: str):
    """**Inner race-guard defense layer** (Guard 1 / Q6).

    Exercises the ``ON CONFLICT DO NOTHING`` clause against the
    partial unique index ``ux_approval_decision_one_expired_per_
    checkpoint`` (created by migration 0029). Bypasses the candidate
    filter by calling ``_write_expired_decision`` directly with a
    checkpoint that already has an expired decision in the DB.

    Setup pre-inserts an expired ApprovalDecisionRow for the
    checkpoint. The checkpoint stays awaiting_approval=TRUE so
    Guard 2's WHERE EXISTS lets the INSERT proceed; Guard 1's
    ON CONFLICT against the partial unique index catches the
    duplicate and silently no-ops. RETURNING is empty, impl returns
    None, no second audit emitted.

    This test would fail on SQLite because the partial unique index
    + ON CONFLICT WHERE syntax is Postgres-specific. Skipped cleanly
    when DATABASE_URL is not Postgres.
    """
    from app.cognitive.loop._approval import ApprovalQueueReaderImpl
    from datetime import datetime, timezone

    _enable_approval_flag(pg_db, tenant_id)

    # Seed a checkpoint that IS expired AND still awaiting_approval=TRUE
    # (so Guard 2 lets it through and Guard 1 is the one we're testing).
    past = datetime.now(timezone.utc) - timedelta(hours=5)
    cp = _seed_checkpoint(
        pg_db,
        checkpoint_id="cp-pg-race-expiry",
        tenant_id=tenant_id,
        captured_at=past,
        approval_timeout_hours=4,
        awaiting=True,
    )

    # Pre-insert an expired decision row for this checkpoint.
    # The partial unique index now contains this row.
    _seed_decision(
        pg_db,
        checkpoint_id="cp-pg-race-expiry",
        tenant_id=tenant_id,
        decision="expired",
    )
    pg_db.flush()

    audit_count_before = (
        pg_db.query(MemoryAudit).filter(MemoryAudit.action == COGNITIVE_APPROVAL_EXPIRED).count()
    )

    # Call _write_expired_decision DIRECTLY. Guard 1 should fire:
    # the INSERT conflicts on the partial unique index, ON CONFLICT
    # DO NOTHING silently no-ops, RETURNING is empty.
    reader = ApprovalQueueReaderImpl(pg_db)
    now = datetime.now(timezone.utc)
    returned = reader._write_expired_decision(checkpoint=cp, now=now)
    pg_db.flush()

    # Guard 1 fired: ON CONFLICT DO NOTHING -> empty RETURNING -> None.
    assert returned is None, (
        "Guard 1 should return None when a prior expired decision "
        "already exists; ON CONFLICT DO NOTHING fires and RETURNING "
        "is empty."
    )

    # Exactly ONE expired row in the table (the pre-existing one;
    # the duplicate INSERT silently no-opped via Guard 1).
    expired_count = (
        pg_db.query(ApprovalDecisionRow)
        .filter(
            ApprovalDecisionRow.checkpoint_id == "cp-pg-race-expiry",
            ApprovalDecisionRow.decision == "expired",
        )
        .count()
    )
    assert expired_count == 1, (
        f"Guard 1 failed: expected exactly 1 expired row, got "
        f"{expired_count}. Partial unique index "
        f"ux_approval_decision_one_expired_per_checkpoint did not "
        f"prevent the duplicate INSERT."
    )

    # No second audit emitted (gated on RETURNING).
    audit_count_after = (
        pg_db.query(MemoryAudit).filter(MemoryAudit.action == COGNITIVE_APPROVAL_EXPIRED).count()
    )
    assert audit_count_after == audit_count_before, (
        "Guard 1 path emitted an audit despite the INSERT not landing; "
        "audit should be gated on RETURNING being non-empty."
    )
