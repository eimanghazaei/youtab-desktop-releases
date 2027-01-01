from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from app.auth import db_users


def user():
    return SimpleNamespace(id="user-1", org_id="org-1", active=True)


def test_deactivate_commits_state_sessions_and_strict_audit_together(monkeypatch):
    db = MagicMock()
    target = user()
    revoke = MagicMock(return_value=2)
    record = MagicMock()
    monkeypatch.setattr(db_users.sessions, "revoke_all_for_user", revoke)
    monkeypatch.setattr(db_users.audit, "record", record)

    db_users.deactivate_user(db, user=target, actor_user_id="owner")

    assert target.active is False
    revoke.assert_called_once_with(db, user_id="user-1", reason="user_deactivated", commit=False)
    assert record.call_args.kwargs["commit"] is False
    assert record.call_args.kwargs["strict"] is True
    db.commit.assert_called_once_with()


def test_deactivate_never_commits_when_strict_audit_fails(monkeypatch):
    db = MagicMock()
    monkeypatch.setattr(db_users.sessions, "revoke_all_for_user", MagicMock())
    monkeypatch.setattr(
        db_users.audit, "record", MagicMock(side_effect=RuntimeError("audit unavailable"))
    )

    with pytest.raises(RuntimeError, match="audit unavailable"):
        db_users.deactivate_user(db, user=user(), actor_user_id="owner")
    db.commit.assert_not_called()
