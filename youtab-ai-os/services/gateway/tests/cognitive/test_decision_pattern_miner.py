"""Phase 6.3.4 — DecisionPatternMiner tests."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from app.cognitive.concepts.limits import (
    DecisionPatternMiningHorizonExceeded,
)
from app.cognitive.concepts.patterns import (
    patterns_for_user_in_session,
    refresh_patterns_for_user_in_session,
)
from app.cognitive.protocols.tenant_scope import TenantScope


def _scope() -> TenantScope:
    return TenantScope(tenant_id="t-a", user_id="u-1")


def _existing_pattern_row(
    *,
    dimension: str,
    value: str = "unknown",
    confidence: float = 0.3,
) -> MagicMock:
    row = MagicMock()
    row.pattern_id = f"dp-{dimension}"
    row.tenant_id = "t-a"
    row.user_id = "u-1"
    row.dimension = dimension
    row.value = value
    row.confidence = confidence
    row.sample_size = 0
    row.last_updated_at = datetime.now(timezone.utc)
    return row


# ---------------------------------------------------------------------------
# Read path.
# ---------------------------------------------------------------------------


def test_patterns_for_user_returns_rows() -> None:
    db = MagicMock()
    rows = [
        _existing_pattern_row(dimension="presentation_style"),
        _existing_pattern_row(dimension="risk_appetite"),
    ]
    db.query.return_value.filter.return_value.order_by.return_value.all.return_value = rows
    patterns = patterns_for_user_in_session(db, scope=_scope(), user_id="u-1")
    assert len(patterns) == 2
    assert {p.dimension for p in patterns} == {
        "presentation_style",
        "risk_appetite",
    }


def test_patterns_for_user_empty_returns_empty_list() -> None:
    db = MagicMock()
    db.query.return_value.filter.return_value.order_by.return_value.all.return_value = []
    patterns = patterns_for_user_in_session(db, scope=_scope(), user_id="u-1")
    assert patterns == []


# ---------------------------------------------------------------------------
# Refresh path.
# ---------------------------------------------------------------------------


def test_refresh_inserts_three_new_patterns_when_none_exist() -> None:
    """First refresh: no rows exist, miner inserts 3 dimension rows."""
    db = MagicMock()
    # First query (existence check per dimension) returns None x3.
    db.query.return_value.filter.return_value.one_or_none.return_value = None
    # Second query (post-flush patterns_for_user_in_session read).
    db.query.return_value.filter.return_value.order_by.return_value.all.return_value = []
    refresh_patterns_for_user_in_session(db, scope=_scope(), user_id="u-1", since_days=30)
    # 3 inserts (one per dimension).
    assert db.add.call_count == 3


def test_refresh_horizon_exceeded_raises() -> None:
    db = MagicMock()
    with pytest.raises(DecisionPatternMiningHorizonExceeded):
        refresh_patterns_for_user_in_session(db, scope=_scope(), user_id="u-1", since_days=100)


def test_refresh_horizon_at_limit_allowed() -> None:
    """since_days == MAX_DECISION_PATTERN_MINING_HORIZON_DAYS (30) is allowed."""
    db = MagicMock()
    db.query.return_value.filter.return_value.one_or_none.return_value = None
    db.query.return_value.filter.return_value.order_by.return_value.all.return_value = []
    refresh_patterns_for_user_in_session(db, scope=_scope(), user_id="u-1", since_days=30)


def test_refresh_updates_existing_row() -> None:
    """When dimension row exists, refresh updates in place + does not insert."""
    db = MagicMock()
    existing = _existing_pattern_row(dimension="presentation_style", value="old")

    # First call: one_or_none returns existing for presentation_style,
    # None for the other 2. Use side_effect with a list.
    db.query.return_value.filter.return_value.one_or_none.side_effect = [
        existing,
        None,
        None,
    ]
    db.query.return_value.filter.return_value.order_by.return_value.all.return_value = []

    refresh_patterns_for_user_in_session(db, scope=_scope(), user_id="u-1", since_days=15)
    # 2 new inserts (risk_appetite + review_thoroughness); 1 update (presentation_style).
    assert db.add.call_count == 2
    # The existing row was mutated.
    assert existing.value == "unknown"  # v1 mining returns "unknown"


# ---------------------------------------------------------------------------
# DefaultDecisionPatternMiner flag-off short-circuit.
# ---------------------------------------------------------------------------


def test_default_miner_flag_off_returns_empty() -> None:
    from app.cognitive.concepts.protocols import DefaultDecisionPatternMiner

    miner = DefaultDecisionPatternMiner()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=False,
    ):
        with patch("app.db.database.SessionLocal") as mock_session:
            patterns = miner.patterns_for("u-1", _scope())
            refresh_result = miner.refresh("u-1", _scope(), since_days=10)
    assert patterns == []
    assert refresh_result == []
    mock_session.assert_not_called()
