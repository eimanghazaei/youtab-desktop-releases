"""Test coverage for the LOG_DIR config-driven + deferred-makedirs refactor of
``app/logging/audit.py`` per Phase C Analysis B Option D.

Closes Issue #26 (OWASP A05 + A04 + A09 — the A09 mapping is audit.py-
specific per ADR 0003 Decision item 5 + ``ADR 0003:36`` verbatim:
"Audit logging is mandatory for every state-changing operation. The
memory_audit table will become hash-chained in Phase 8 for tamper
evidence (A09)").

Verifies (parallel to ``test_logger_settings_driven.py`` but A09-focused):

1. Default ``LOG_DIR`` matches production parity (``/app/logs``) when env unset.
2. ``LOG_DIR=<tmp_path>`` override routes audit writes to a test-safe path;
   production ``/app/logs`` never touched.
3. The deferred ``os.makedirs`` sentinel ``_logs_dir_ensured`` ensures
   ``makedirs`` runs exactly once across multiple ``write_audit_log`` calls.
4. Concurrent ``write_audit_log`` calls do not crash on the sentinel race
   (identical safety property to logger.py, but here the no-crash guarantee
   matters more because audit emission failure structurally breaks the A09
   security audit trail per ADR 0003 Decision item 5).
5. **A09 emission integrity**: the written audit log entry contains the
   ``event_type`` + ``user_id`` keys — the audit-trail integrity contract
   per ADR 0003 + ``write_audit_log`` signature. Audit.py-specific because
   logger.py uses a different log_entry shape (``level`` + ``event`` instead
   of ``event_type`` + ``user_id``).

References:
- ``docs/progress/PHASE_C_ANALYSIS_B_LOGDIR_INVESTIGATION.md`` §6 Option D
- ADR 0003 Decision item 5 (audit logging mandatory + A09 hash-chain)
- ADR 0003 Decision item 3 (centralised settings module canonical layer)
- Issue #26 (declared-but-not-installed instance #6, promoted from Task #224)
- PR #24 (the surfacing event that exposed the antipattern in CI)
"""

from __future__ import annotations

import importlib
import json
import sys
import threading


import pytest


def _reset_and_reload_audit():
    """Reset the settings singleton + reload the audit module so module-level
    constants and the ``_logs_dir_ensured`` sentinel re-initialise from the
    current env state. Returns the freshly-loaded audit module."""
    from app.core import settings as settings_mod

    settings_mod.reset_settings()
    from app.logging import audit as audit_mod

    importlib.reload(audit_mod)
    return audit_mod


@pytest.fixture
def fresh_audit(monkeypatch, tmp_path):
    """Provide a freshly-reloaded audit module pointed at a test-safe LOG_DIR.

    Setup: sets ``LOG_DIR=<tmp_path>/logs`` and ``APP_ENV=local`` (the test
    default), resets settings singleton, reloads audit. Teardown:
    monkeypatch undoes env vars; settings + audit are restored to safe
    state via a final reset+reload so subsequent test files do not inherit
    poisoned module state.
    """
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("APP_ENV", "local")
    audit_mod = _reset_and_reload_audit()
    yield audit_mod
    # Cleanup
    monkeypatch.setenv("APP_ENV", "local")
    _reset_and_reload_audit()


# -----------------------------------------------------------------------------
# Test 1 — Default LOG_DIR matches production parity (/app/logs).
# -----------------------------------------------------------------------------
def test_log_dir_defaults_to_production_path_when_env_unset(monkeypatch):
    """When ``LOG_DIR`` is not set, the default resolves to ``/app/logs``
    — matching the pre-refactor hardcoded value. Production parity check.

    This test does NOT call ``write_audit_log``, so the deferred
    ``os.makedirs`` never fires against ``/app/logs``. The test only
    inspects module constants — no filesystem touch on the production path.
    """
    monkeypatch.delenv("LOG_DIR", raising=False)
    monkeypatch.setenv("APP_ENV", "local")

    audit_mod = _reset_and_reload_audit()

    assert audit_mod.LOG_DIR == "/app/logs", (
        "Default LOG_DIR must equal '/app/logs' so production parity is "
        f"preserved when LOG_DIR is unset; got {audit_mod.LOG_DIR!r}"
    )
    assert (
        audit_mod.LOG_FILE == "/app/logs/audit.log"
    ), f"LOG_FILE must derive from LOG_DIR; got {audit_mod.LOG_FILE!r}"
    assert (
        audit_mod._logs_dir_ensured is False
    ), "Sentinel must start False; deferred makedirs has not yet run"


# -----------------------------------------------------------------------------
# Test 2 — LOG_DIR override routes audit writes to tmp_path.
# -----------------------------------------------------------------------------
def test_log_dir_override_via_env_var(fresh_audit, tmp_path):
    """When ``LOG_DIR=<tmp_path>/logs``, ``write_audit_log`` writes to that
    location. Production ``/app/logs`` is never touched."""
    log_dir = tmp_path / "logs"
    log_file = log_dir / "audit.log"  # Path object — used for filesystem ops below
    # LOG_FILE in code is ``f"{LOG_DIR}/audit.log"`` with a literal forward
    # slash; on Windows ``str(log_file)`` yields back-slashes which would not
    # match. Construct the expected string with the same forward-slash format
    # the code actually emits, so the assertion is cross-platform.
    log_file_expected_str = f"{log_dir!s}/audit.log"

    assert fresh_audit.LOG_DIR == str(log_dir)
    assert fresh_audit.LOG_FILE == log_file_expected_str, (
        f"Expected LOG_FILE={log_file_expected_str!r}; " f"got {fresh_audit.LOG_FILE!r}"
    )

    fresh_audit.write_audit_log("test_event", "user-123", {"action": "test"})

    assert log_file.exists(), (
        f"Expected audit log file at {log_file}; first write_audit_log "
        "call should have created the directory via the deferred makedirs"
    )


# -----------------------------------------------------------------------------
# Test 3 — Sentinel ensures makedirs runs exactly once.
# -----------------------------------------------------------------------------
def test_makedirs_sentinel_runs_only_once(fresh_audit, tmp_path):
    """The ``_logs_dir_ensured`` sentinel flips True after the first
    ``write_audit_log`` call and remains True for all subsequent calls."""
    log_dir = tmp_path / "logs"

    assert fresh_audit._logs_dir_ensured is False
    assert not log_dir.exists()

    fresh_audit.write_audit_log("first", "u1", {})
    assert log_dir.exists()
    assert fresh_audit._logs_dir_ensured is True

    fresh_audit.write_audit_log("second", "u2", {})
    fresh_audit.write_audit_log("third", "u3", {})
    assert fresh_audit._logs_dir_ensured is True

    log_file = log_dir / "audit.log"
    lines = log_file.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 3, f"Expected 3 audit log entries; got {len(lines)}"


# -----------------------------------------------------------------------------
# Test 4 — Concurrent write_audit_log calls do not crash.
# -----------------------------------------------------------------------------
@pytest.mark.skipif(
    sys.platform == "win32",
    reason=(
        "Concurrent write_audit_log race relies on POSIX O_APPEND "
        "atomicity for entries under PIPE_BUF (4096 B). Windows file-"
        "append semantics are weaker; this test fails non-deterministically "
        "on Windows. The A09 audit-trail emission surface (per ADR 0003 "
        "Decision item 5) is structurally safe in production because the "
        "production target is Linux only — see services/gateway/Dockerfile "
        "(python:3.11-slim) + docker-compose.production.yml (all services "
        "are Linux images) + ADR 0004 (the native-client surface is "
        "end-user APPS, not gateway runtime). CI runs on ubuntu-latest "
        "(.github/workflows/ci.yml). Phase F follow-up tracked as "
        "Issue #<N7> — Windows-side thread-safety of write_log + "
        "write_audit_log emission (if Windows ever becomes a gateway "
        "runtime target). Per ADR 0018 Lessons learned item 1: "
        "Option-β recovery, not paper-over."
    ),
)
def test_concurrent_write_audit_log_does_not_crash(fresh_audit, tmp_path):
    """Multiple threads calling ``write_audit_log`` simultaneously must
    not raise. Identical sentinel-race safety property to logger.py, but
    here the no-crash guarantee is more severe because audit emission
    failure structurally breaks the A09 security audit trail per ADR 0003
    Decision item 5.
    """
    errors: list[tuple[int, Exception]] = []
    barrier = threading.Barrier(8)

    def worker(idx: int) -> None:
        try:
            barrier.wait()
            fresh_audit.write_audit_log(f"concurrent_{idx}", f"u-{idx}", {"i": idx})
        except Exception as e:  # pragma: no cover — fails the test if raised
            errors.append((idx, e))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert not errors, (
        f"Concurrent write_audit_log raised; the A09 audit-trail emission "
        f"surface is not crash-safe: {errors!r}"
    )

    log_file = tmp_path / "logs" / "audit.log"
    assert log_file.exists()
    lines = log_file.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 8, f"Expected 8 concurrent audit log entries; got {len(lines)}"


# -----------------------------------------------------------------------------
# Test 5 — A09 emission integrity: required keys present in written entry.
# -----------------------------------------------------------------------------
def test_audit_log_emission_integrity_a09(fresh_audit, tmp_path):
    """A09 — Security Logging Failures. Per ADR 0003 Decision item 5
    ("Audit logging is mandatory for every state-changing operation. The
    memory_audit table will become hash-chained in Phase 8 for tamper
    evidence (A09)"), the audit log entry MUST contain ``event_type`` +
    ``user_id`` keys. The audit-trail integrity depends on this shape:

    - ``event_type`` identifies WHAT happened (state-change classification)
    - ``user_id`` identifies WHO did it (attribution for forensic review)
    - ``timestamp`` orders entries (Phase 8 hash-chain prerequisite)
    - ``details`` carries the per-event payload

    Without these four keys, the audit trail is structurally broken even
    if writes succeed. This test pins the contract.
    """
    fresh_audit.write_audit_log(
        "user_login",
        "u-12345",
        {"ip": "192.0.2.1", "method": "totp", "mfa": True},
    )
    log_file = tmp_path / "logs" / "audit.log"
    raw = log_file.read_text(encoding="utf-8").strip()
    entry = json.loads(raw)

    # Required keys per the A09 contract — verbatim shape from
    # audit.py ``write_audit_log`` body.
    assert (
        entry["event_type"] == "user_login"
    ), "A09: event_type must identify the state-change classification"
    assert (
        entry["user_id"] == "u-12345"
    ), "A09: user_id must identify the actor for forensic attribution"
    assert entry["details"] == {
        "ip": "192.0.2.1",
        "method": "totp",
        "mfa": True,
    }, "A09: details must carry the per-event payload faithfully"
    assert "timestamp" in entry, (
        "A09: timestamp must be present so the Phase 8 hash-chain can "
        "order entries per ADR 0003 Decision item 5"
    )

    # Negative assertions: keys that belong to logger.py but NOT to audit.py
    # (so the shape contract is exact, not just a superset).
    assert "level" not in entry, (
        "audit.py log_entry must not carry logger.py's 'level' key — the "
        "two emission surfaces have intentionally different shapes"
    )
    assert "event" not in entry, "audit.py log_entry uses 'event_type', not logger.py's 'event'"
    assert "request_id" not in entry, (
        "audit.py does not import request_context (verified by Phase C "
        "Analysis B investigation §1.2); must not carry request_id"
    )
