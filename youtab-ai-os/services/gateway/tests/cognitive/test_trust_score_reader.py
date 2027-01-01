"""Phase 6.3.4 — TrustScoreReader + Bayesian update tests."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from app.cognitive.concepts.trust import (
    SEED_SCORE,
    all_trust_scores_for_user_in_session,
    apply_trust_observation_in_session,
    get_trust_score_in_session,
)
from app.cognitive.protocols.tenant_scope import TenantScope


def _scope(tenant: str = "t-a", user: str = "u-1") -> TenantScope:
    return TenantScope(tenant_id=tenant, user_id=user)


def _existing_row(
    *,
    score: float = 0.5,
    sample_size: int = 0,
    action_class: str = "code_edit",
) -> MagicMock:
    row = MagicMock()
    row.tenant_id = "t-a"
    row.user_id = "u-1"
    row.action_class = action_class
    row.score = score
    row.sample_size = sample_size
    row.last_updated_at = datetime.now(timezone.utc)
    return row


# ---------------------------------------------------------------------------
# Read path.
# ---------------------------------------------------------------------------


def test_get_trust_score_returns_score_when_found() -> None:
    db = MagicMock()
    db.query.return_value.filter.return_value.one_or_none.return_value = _existing_row(
        score=0.8, sample_size=10
    )
    ts = get_trust_score_in_session(db, scope=_scope(), user_id="u-1", action_class="code_edit")
    assert ts is not None
    assert ts.score == 0.8
    assert ts.sample_size == 10


def test_get_trust_score_returns_none_when_missing() -> None:
    db = MagicMock()
    db.query.return_value.filter.return_value.one_or_none.return_value = None
    ts = get_trust_score_in_session(db, scope=_scope(), user_id="u-1", action_class="missing_class")
    assert ts is None


def test_all_trust_scores_returns_list() -> None:
    db = MagicMock()
    rows = [
        _existing_row(action_class="code_edit", score=0.7),
        _existing_row(action_class="outbound_message", score=0.5),
    ]
    db.query.return_value.filter.return_value.order_by.return_value.all.return_value = rows
    scores = all_trust_scores_for_user_in_session(db, scope=_scope(), user_id="u-1")
    assert len(scores) == 2
    assert {s.action_class for s in scores} == {"code_edit", "outbound_message"}


# ---------------------------------------------------------------------------
# Bayesian update — first observation seeds the row.
# ---------------------------------------------------------------------------


def test_apply_observation_seeds_new_row() -> None:
    """First observation: no row exists -> insert with score=outcome."""
    db = MagicMock()
    db.query.return_value.filter.return_value.one_or_none.return_value = None
    result = apply_trust_observation_in_session(
        db,
        scope=_scope(),
        user_id="u-1",
        action_class="code_edit",
        observed_outcome=1.0,
    )
    assert result.score == 1.0
    assert result.sample_size == 1
    # Both row + audit added.
    assert db.add.call_count == 2


def test_apply_observation_seeds_with_zero_outcome() -> None:
    db = MagicMock()
    db.query.return_value.filter.return_value.one_or_none.return_value = None
    result = apply_trust_observation_in_session(
        db,
        scope=_scope(),
        user_id="u-1",
        action_class="code_edit",
        observed_outcome=0.0,
    )
    assert result.score == 0.0
    assert result.sample_size == 1


# ---------------------------------------------------------------------------
# Bayesian update — running average.
# ---------------------------------------------------------------------------


def test_apply_observation_running_average() -> None:
    """Existing row score=0.5 sample_size=2; outcome=1.0 -> new = (0.5*2 + 1.0)/3 = 0.667."""
    db = MagicMock()
    row = _existing_row(score=0.5, sample_size=2)
    db.query.return_value.filter.return_value.one_or_none.return_value = row
    result = apply_trust_observation_in_session(
        db,
        scope=_scope(),
        user_id="u-1",
        action_class="code_edit",
        observed_outcome=1.0,
    )
    assert abs(result.score - (2.0 / 3.0)) < 1e-9
    assert result.sample_size == 3
    # row mutated in place.
    assert row.score == result.score
    assert row.sample_size == 3


def test_apply_observation_clips_outcome_to_unit_interval() -> None:
    """observed_outcome > 1.0 clips to 1.0."""
    db = MagicMock()
    db.query.return_value.filter.return_value.one_or_none.return_value = None
    result = apply_trust_observation_in_session(
        db,
        scope=_scope(),
        user_id="u-1",
        action_class="code_edit",
        observed_outcome=5.0,
    )
    assert result.score == 1.0


def test_apply_observation_emits_audit() -> None:
    """Every update writes a COGNITIVE_CONCEPT_TRUST_SCORE_UPDATED audit row."""
    db = MagicMock()
    db.query.return_value.filter.return_value.one_or_none.return_value = None
    apply_trust_observation_in_session(
        db,
        scope=_scope(),
        user_id="u-1",
        action_class="code_edit",
        observed_outcome=1.0,
    )
    audit_call = db.add.call_args_list[1].args[0]
    assert audit_call.action == "cognitive_concept_trust_score_updated"
    assert audit_call.details["new_score"] == 1.0
    assert audit_call.details["observed_outcome"] == 1.0


# ---------------------------------------------------------------------------
# SEED_SCORE constant.
# ---------------------------------------------------------------------------


def test_seed_score_is_neutral() -> None:
    assert SEED_SCORE == 0.5


# ---------------------------------------------------------------------------
# DefaultTrustScoreReader flag-off short-circuit.
# ---------------------------------------------------------------------------


def test_default_reader_flag_off_returns_none_and_empty() -> None:
    from app.cognitive.concepts.protocols import DefaultTrustScoreReader

    reader = DefaultTrustScoreReader()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=False,
    ):
        with patch("app.db.database.SessionLocal") as mock_session:
            single = reader.get("u-1", "code_edit", _scope())
            all_scores = reader.all_for_user("u-1", _scope())
    assert single is None
    assert all_scores == []
    mock_session.assert_not_called()
