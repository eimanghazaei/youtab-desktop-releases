"""Audit log for dashboard-auth events.

Profile-aware location: ``$YOUTAB_AGENT_HOME/logs/dashboard-auth.log``.
Format: one JSON object per line. Token-like kwargs are dropped before
serialisation so we never leak refresh tokens or JWTs to disk.
"""
from __future__ import annotations

import json
import pytest

from youtab_agent_cli.dashboard_auth.audit import audit_log, AuditEvent


@pytest.fixture
def profile_home(tmp_path, monkeypatch):
    """Redirect $YOUTAB_AGENT_HOME and ~ to a tmp dir for the duration of the test."""
    home = tmp_path / ".youtab-agent-runtime"
    home.mkdir()
    monkeypatch.setenv("YOUTAB_AGENT_HOME", str(home))
    # Some code paths fall back to Path.home() — patch that too.
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    return home


def test_audit_rotation(profile_home, monkeypatch):
    from youtab_agent_cli.dashboard_auth import audit
    monkeypatch.setattr(audit, "_MAX_BYTES", 160)
    for i in range(7):
        audit_log(AuditEvent.LOGIN_START, attempt=i, AUTHORIZATION="never-store")
    root = profile_home / "logs"
    assert len(list(root.glob("dashboard-auth.log*"))) == 4
    seen = []
    for i in reversed(range(4)):
        data = (root / ("dashboard-auth.log" + (f".{i}" if i else ""))).read_text()
        assert 0 < len(data.encode()) <= audit._MAX_BYTES
        seen.extend(json.loads(line)["attempt"] for line in data.splitlines())
        assert "never-store" not in data
    assert seen == list(range(7))
    for i in range(7, 15):
        audit_log(AuditEvent.LOGIN_START, attempt=i)
    assert len(list(root.glob("dashboard-auth.log*"))) == 4
    assert json.loads((root / "dashboard-auth.log").read_text().splitlines()[-1])["attempt"] == 14


def test_audit_writes_jsonlines(profile_home):
    audit_log(AuditEvent.LOGIN_START, provider="youtab", ip="1.2.3.4")
    audit_log(
        AuditEvent.LOGIN_SUCCESS,
        provider="youtab", user_id="u1",
        email="a@b.com", ip="1.2.3.4",
    )

    path = profile_home / "logs" / "dashboard-auth.log"
    assert path.exists(), f"audit log not created at {path}"
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2

    second = json.loads(lines[1])
    assert second["event"] == "login_success"
    assert second["provider"] == "youtab"
    assert second["user_id"] == "u1"
    assert second["email"] == "a@b.com"
    assert "ts" in second  # ISO-8601 timestamp


def test_audit_redacts_token_like_fields(profile_home):
    audit_log(
        AuditEvent.LOGIN_SUCCESS,
        provider="youtab", access_token="should-not-appear",
        refresh_token="also-not", code="not-this", state="nope",
    )
    raw = (profile_home / "logs" / "dashboard-auth.log").read_text(encoding="utf-8")
    for forbidden in ("should-not-appear", "also-not", "not-this", "nope"):
        assert forbidden not in raw, f"token-like value leaked into audit log: {forbidden}"




