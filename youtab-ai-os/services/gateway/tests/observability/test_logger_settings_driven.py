"""Test coverage for the LOG_DIR config-driven + deferred-makedirs refactor of
``app/observability/logger.py`` per Phase C Analysis B Option D.

Closes Issue #26 (OWASP A05 + A04). Verifies:

1. Default ``LOG_DIR`` matches production parity (``/app/logs``) when env unset.
2. ``LOG_DIR=<tmp_path>`` override routes writes to a test-safe location; the
   production ``/app/logs`` path is never created during tests.
3. The deferred ``os.makedirs`` sentinel ``_logs_dir_ensured`` ensures
   ``makedirs`` runs exactly once across multiple ``write_log`` calls.
4. Concurrent ``write_log`` calls do not crash on the sentinel race (the
   guard is not strictly thread-safe, but ``exist_ok=True`` makes the
   makedirs idempotent, so duplicate calls are harmless).
5. Importing logger with ``APP_ENV=local`` does NOT trigger the
   ``assert_production_safe()`` guard (operator-added per Sub-step 1 review).
6. Importing logger with ``APP_ENV=production`` AND insecure ``JWT_SECRET``
   DOES raise ``RuntimeError`` (operator-added — production lockdown
   contract per ADR 0003 + ``settings.py:7`` docstring).

References:
- ``docs/progress/PHASE_C_ANALYSIS_B_LOGDIR_INVESTIGATION.md`` §6 Option D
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


def _reset_and_reload_logger():
    """Reset the settings singleton + reload the logger module so module-level
    constants and the ``_logs_dir_ensured`` sentinel re-initialise from the
    current env state. Returns the freshly-loaded logger module."""
    from app.core import settings as settings_mod

    settings_mod.reset_settings()
    from app.observability import logger as logger_mod

    importlib.reload(logger_mod)
    return logger_mod


@pytest.fixture
def fresh_logger(monkeypatch, tmp_path):
    """Provide a freshly-reloaded logger module pointed at a test-safe LOG_DIR.

    Setup: sets ``LOG_DIR=<tmp_path>/logs`` and ``APP_ENV=local`` (the test
    default), resets the settings singleton, reloads logger. Teardown:
    monkeypatch undoes env vars; settings + logger are restored to safe
    state via a final reset+reload so subsequent test files do not inherit
    poisoned module state from any preceding production-lockdown test.
    """
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("APP_ENV", "local")
    logger_mod = _reset_and_reload_logger()
    yield logger_mod
    # Cleanup: ensure no test leaves logger in a partial state
    monkeypatch.setenv("APP_ENV", "local")
    _reset_and_reload_logger()


# -----------------------------------------------------------------------------
# Test 1 — Default LOG_DIR matches production parity (/app/logs).
# -----------------------------------------------------------------------------
def test_log_dir_defaults_to_production_path_when_env_unset(monkeypatch):
    """When ``LOG_DIR`` is not set in the env, the default resolves to
    ``/app/logs`` — matching the pre-refactor hardcoded value so production
    deployments with no ``LOG_DIR`` env var continue to behave exactly as
    they did before this refactor.

    Critically: this test does NOT call ``write_log``, so the deferred
    ``os.makedirs`` never fires against ``/app/logs``. The test inspects the
    module constant only — no filesystem touch on the production path.
    """
    monkeypatch.delenv("LOG_DIR", raising=False)
    monkeypatch.setenv("APP_ENV", "local")

    logger_mod = _reset_and_reload_logger()

    assert logger_mod.LOG_DIR == "/app/logs", (
        "Default LOG_DIR must equal '/app/logs' so production parity is "
        f"preserved when LOG_DIR is unset; got {logger_mod.LOG_DIR!r}"
    )
    assert (
        logger_mod.LOG_FILE == "/app/logs/platform.log"
    ), f"LOG_FILE must derive from LOG_DIR; got {logger_mod.LOG_FILE!r}"
    # Sentinel must start False after fresh reload
    assert (
        logger_mod._logs_dir_ensured is False
    ), "Sentinel must start False; deferred makedirs has not yet run"


# -----------------------------------------------------------------------------
# Test 2 — LOG_DIR override routes writes to tmp_path; /app/logs untouched.
# -----------------------------------------------------------------------------
def test_log_dir_override_via_env_var(fresh_logger, tmp_path):
    """When ``LOG_DIR=<tmp_path>/logs``, ``write_log`` writes to that
    location. The production ``/app/logs`` path is never touched — the
    test is hermetic against the host filesystem state.
    """
    log_dir = tmp_path / "logs"
    log_file = log_dir / "platform.log"  # Path object — used for filesystem ops below
    # LOG_FILE in code is ``f"{LOG_DIR}/platform.log"`` with a literal forward
    # slash; on Windows ``str(log_file)`` yields back-slashes which would not
    # match. Construct the expected string with the same forward-slash format
    # the code actually emits, so the assertion is cross-platform.
    log_file_expected_str = f"{log_dir!s}/platform.log"

    assert fresh_logger.LOG_DIR == str(
        log_dir
    ), f"Expected LOG_DIR={log_dir!s}; got {fresh_logger.LOG_DIR!r}"
    assert fresh_logger.LOG_FILE == log_file_expected_str, (
        f"Expected LOG_FILE={log_file_expected_str!r}; " f"got {fresh_logger.LOG_FILE!r}"
    )

    fresh_logger.write_log("INFO", "test_event", {"k": "v"})

    assert log_file.exists(), (
        f"Expected log file at {log_file}; first write_log call should have "
        "created the directory via the deferred makedirs sentinel"
    )

    # Verify the log entry shape per the write_log contract
    content = log_file.read_text(encoding="utf-8")
    entry = json.loads(content.strip())
    assert entry["event"] == "test_event"
    assert entry["details"] == {"k": "v"}
    assert entry["level"] == "INFO"
    assert "timestamp" in entry
    assert "request_id" in entry


# -----------------------------------------------------------------------------
# Test 3 — Sentinel ensures makedirs runs exactly once across multiple calls.
# -----------------------------------------------------------------------------
def test_makedirs_sentinel_runs_only_once(fresh_logger, tmp_path):
    """The ``_logs_dir_ensured`` sentinel flips True after the first
    successful ``write_log`` call and remains True for all subsequent calls,
    short-circuiting the deferred ``os.makedirs`` invocation.

    Proof technique (whitebox): the sentinel STATE is the proof — the code
    path ``if not _logs_dir_ensured: makedirs; flip`` only executes when
    sentinel is False, so post-flip-True calls definitively bypass it.
    """
    log_dir = tmp_path / "logs"

    # Pre-conditions: sentinel False, log_dir not yet created
    assert fresh_logger._logs_dir_ensured is False
    assert not log_dir.exists(), (
        "Fresh test should start with log_dir absent — module import is "
        "side-effect-free per Option D's deferred makedirs"
    )

    # First call: makedirs runs (creates log_dir), sentinel flips
    fresh_logger.write_log("INFO", "first", {})
    assert log_dir.exists(), (
        "First write_log call must trigger the deferred makedirs which " "creates LOG_DIR"
    )
    assert (
        fresh_logger._logs_dir_ensured is True
    ), "Sentinel must flip True after first successful write_log call"

    # Subsequent calls: sentinel guards; makedirs path not re-entered
    fresh_logger.write_log("INFO", "second", {})
    fresh_logger.write_log("INFO", "third", {})
    assert fresh_logger._logs_dir_ensured is True, (
        "Sentinel must remain True; subsequent calls must not re-enter " "the makedirs guard branch"
    )

    # Verify all three entries landed in the file (proves write_log
    # continued to function after the sentinel flipped)
    log_file = log_dir / "platform.log"
    lines = log_file.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 3, (
        f"Expected 3 log entries; got {len(lines)} — sentinel-guarded "
        "writes must still emit entries"
    )


# -----------------------------------------------------------------------------
# Test 4 — Concurrent write_log calls do not crash the sentinel race.
# -----------------------------------------------------------------------------
@pytest.mark.skipif(
    sys.platform == "win32",
    reason=(
        "Concurrent write race relies on POSIX O_APPEND atomicity for "
        "entries under PIPE_BUF (4096 B). Windows file-append semantics "
        "are weaker; this test fails non-deterministically on Windows. "
        "Production target is Linux only — see services/gateway/Dockerfile "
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
def test_concurrent_write_log_does_not_crash(fresh_logger, tmp_path):
    """Multiple threads calling ``write_log`` simultaneously must not raise.

    The sentinel pattern is not strictly thread-safe (two threads could both
    pass the ``if not _logs_dir_ensured`` check before either sets True), but
    ``os.makedirs(..., exist_ok=True)`` is idempotent, so duplicate calls
    are harmless — they return None without raising. This test verifies the
    no-crash guarantee under realistic concurrency.
    """
    errors: list[tuple[int, Exception]] = []
    barrier = threading.Barrier(8)  # synchronize start for max race pressure

    def worker(idx: int) -> None:
        try:
            barrier.wait()
            fresh_logger.write_log("INFO", f"concurrent_{idx}", {"i": idx})
        except Exception as e:  # pragma: no cover — fails the test if raised
            errors.append((idx, e))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert not errors, f"Concurrent write_log raised; the sentinel race is not safe: " f"{errors!r}"

    # All 8 entries should be persisted
    log_file = tmp_path / "logs" / "platform.log"
    assert log_file.exists()
    lines = log_file.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 8, f"Expected 8 concurrent log entries; got {len(lines)}"


# -----------------------------------------------------------------------------
# Test 5 — APP_ENV=local does NOT trigger assert_production_safe.
# -----------------------------------------------------------------------------
def test_app_env_local_does_not_trigger_production_safety_check(monkeypatch, tmp_path):
    """Operator-added per Sub-step 1 review.

    When ``APP_ENV='local'`` (the test/dev default), the import-time
    ``_settings = get_settings()`` call returns without invoking
    ``assert_production_safe()`` — even when the JWT secret would be
    insecure in a production context. This verifies the test-safety
    semantics of the module-load-time settings consumption.

    ADR 0003 Decision item 3 + settings.py:130 ``is_production`` property
    + ``assert_production_safe`` body explicitly: the production safety
    check returns early when ``not self.is_production``.
    """
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("APP_ENV", "local")
    # JWT_SECRET set to a known insecure placeholder — would fail under
    # production but must NOT fail under local mode.
    monkeypatch.setenv("JWT_SECRET", "fallback_secret")

    # Must not raise
    logger_mod = _reset_and_reload_logger()

    assert logger_mod.LOG_DIR == str(tmp_path / "logs")
    # Sentinel still in fresh state — no write_log call yet
    assert logger_mod._logs_dir_ensured is False


# -----------------------------------------------------------------------------
# Test 6 — APP_ENV=production + insecure JWT_SECRET DOES raise.
# -----------------------------------------------------------------------------
def test_app_env_production_with_insecure_secret_raises(monkeypatch, tmp_path):
    """Operator-added per Sub-step 1 review.

    When ``APP_ENV='production'`` AND ``JWT_SECRET`` is a known placeholder
    in the ``INSECURE_JWT_PLACEHOLDERS`` frozenset (per ``settings.py:24``),
    importing logger triggers the chain:

        logger import
        → ``_settings = get_settings()``
        → ``Settings()`` constructor
        → ``assert_production_safe()`` (because ``app_env`` is production)
        → ``RuntimeError("Refusing to boot in production with insecure
           defaults: JWT_SECRET is unset or a known placeholder; ...")``

    This is the production lockdown contract per ADR 0003 Decision item 3
    + ``settings.py:7`` docstring ("OWASP A05 (Security Misconfiguration)
    lock-in").

    After the test, settings + logger are restored to a safe state via the
    fixture cleanup so subsequent tests do not inherit a poisoned module.
    """
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET", "fallback_secret")

    from app.core import settings as settings_mod

    settings_mod.reset_settings()

    from app.observability import logger as logger_mod

    with pytest.raises(RuntimeError, match="insecure defaults"):
        importlib.reload(logger_mod)

    # Defensive cleanup — restore safe state for any subsequent test in
    # this file or elsewhere. monkeypatch undoes env vars on teardown, but
    # logger_mod may be in a partial state from the failed reload.
    monkeypatch.setenv("APP_ENV", "local")
    settings_mod.reset_settings()
    importlib.reload(logger_mod)
