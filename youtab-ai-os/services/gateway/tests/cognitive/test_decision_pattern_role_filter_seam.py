"""Phase 6.5.5 — DecisionPatternMiner per-role filter seam invariants."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from app.cognitive.concepts.patterns import (
    DecisionPatternMinerImpl,
    patterns_for_user_in_session,
)
from app.cognitive.protocols.tenant_scope import TenantScope


def _scope() -> TenantScope:
    return TenantScope(tenant_id="t-a", user_id="u-1")


def _row(*, dimension: str) -> MagicMock:
    row = MagicMock()
    row.pattern_id = f"dp-{dimension}"
    row.tenant_id = "t-a"
    row.user_id = "u-1"
    row.dimension = dimension
    row.value = "unknown"
    row.confidence = 0.3
    row.sample_size = 0
    row.last_updated_at = datetime.now(timezone.utc)
    return row


# ---------------------------------------------------------------------------
# Session helper accepts role_id kwarg.
# ---------------------------------------------------------------------------


def test_session_helper_accepts_role_id_kwarg() -> None:
    """v1 role_id is accepted but doesn't filter."""
    db = MagicMock()
    db.query.return_value.filter.return_value.order_by.return_value.all.return_value = [
        _row(dimension="presentation_style"),
        _row(dimension="risk_appetite"),
    ]
    # Call WITH role_id.
    patterns_with_role = patterns_for_user_in_session(
        db, scope=_scope(), user_id="u-1", role_id="role_proposer_default"
    )
    assert len(patterns_with_role) == 2


def test_session_helper_role_id_is_noop_v1() -> None:
    """v1 returns the SAME rows whether role_id is passed or not."""
    db1 = MagicMock()
    db2 = MagicMock()
    rows = [
        _row(dimension="presentation_style"),
        _row(dimension="risk_appetite"),
        _row(dimension="review_thoroughness"),
    ]
    db1.query.return_value.filter.return_value.order_by.return_value.all.return_value = rows
    db2.query.return_value.filter.return_value.order_by.return_value.all.return_value = rows

    without_role = patterns_for_user_in_session(db1, scope=_scope(), user_id="u-1")
    with_role = patterns_for_user_in_session(
        db2, scope=_scope(), user_id="u-1", role_id="role_proposer_default"
    )
    assert len(without_role) == len(with_role) == 3
    assert {p.dimension for p in without_role} == {p.dimension for p in with_role}


# ---------------------------------------------------------------------------
# Default protocol delegate accepts role_id.
# ---------------------------------------------------------------------------


def test_default_miner_patterns_for_accepts_role_id() -> None:
    """The DefaultDecisionPatternMiner.patterns_for keyword accepts
    role_id and threads it through."""
    from app.cognitive.concepts.protocols import DefaultDecisionPatternMiner

    miner = DefaultDecisionPatternMiner()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=True,
    ):
        with patch(
            "app.cognitive.concepts.patterns.DecisionPatternMinerImpl.patterns_for",
            return_value=[],
        ) as mock_impl:
            miner.patterns_for("u-1", _scope(), role_id="role_x")
    mock_impl.assert_called_once_with("u-1", _scope(), role_id="role_x")


def test_default_miner_patterns_for_backward_compatible_without_role_id() -> None:
    """Existing callers without role_id continue working unchanged."""
    from app.cognitive.concepts.protocols import DefaultDecisionPatternMiner

    miner = DefaultDecisionPatternMiner()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=True,
    ):
        with patch(
            "app.cognitive.concepts.patterns.DecisionPatternMinerImpl.patterns_for",
            return_value=[],
        ) as mock_impl:
            miner.patterns_for("u-1", _scope())
    # Called with role_id=None (default).
    mock_impl.assert_called_once_with("u-1", _scope(), role_id=None)


# ---------------------------------------------------------------------------
# Impl class accepts role_id.
# ---------------------------------------------------------------------------


def test_impl_patterns_for_accepts_role_id() -> None:
    impl = DecisionPatternMinerImpl()
    with (
        patch(
            "app.cognitive.concepts.patterns.patterns_for_user_in_session",
            return_value=[],
        ) as mock_helper,
        patch("app.db.database.SessionLocal") as mock_session,
        patch(
            # Phase 6.6.3 added a per-role filter path that calls
            # ``_resolve_role_for_pattern_filter`` → ``get_role_in_session`` →
            # ``_row_to_definition`` → ``ToolACL.model_validate(...)``. Against the
            # MagicMock session in this test that resolves to
            # ``ToolACL.model_validate(MagicMock())`` which raises a Pydantic
            # ``model_type`` ValidationError. Patching the resolver to return None
            # exercises the defensive-fallback branch (unresolved role → unfiltered)
            # and keeps the assertion below — that ``patterns_for_user_in_session``
            # received ``role_id="role_x"`` — focused on the seam this test covers.
            "app.cognitive.concepts.patterns._resolve_role_for_pattern_filter",
            return_value=None,
        ),
    ):
        mock_session.return_value.__enter__ = MagicMock(return_value=MagicMock())
        mock_session.return_value.__exit__ = MagicMock(return_value=None)
        impl.patterns_for("u-1", _scope(), role_id="role_x")
    # The helper was called with role_id="role_x".
    args, kwargs = mock_helper.call_args
    assert kwargs.get("role_id") == "role_x"


# ---------------------------------------------------------------------------
# Adapter forwards role_id.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_adapter_patterns_for_forwards_role_id() -> None:
    from app.cognitive.concepts import adapter

    with patch("app.cognitive.concepts.adapter._pattern_miner") as mock_miner:
        mock_miner.return_value.patterns_for.return_value = []
        await adapter.patterns_for(user_id="u-1", scope=_scope(), role_id="role_proposer_default")
    mock_miner.return_value.patterns_for.assert_called_once_with(
        "u-1", _scope(), role_id="role_proposer_default"
    )


@pytest.mark.asyncio
async def test_adapter_patterns_for_backward_compatible() -> None:
    from app.cognitive.concepts import adapter

    with patch("app.cognitive.concepts.adapter._pattern_miner") as mock_miner:
        mock_miner.return_value.patterns_for.return_value = []
        await adapter.patterns_for(user_id="u-1", scope=_scope())
    mock_miner.return_value.patterns_for.assert_called_once_with("u-1", _scope(), role_id=None)
