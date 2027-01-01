from __future__ import annotations

import pytest
from app.core.settings import Settings, get_settings, reset_settings
from app.db.database import MemoryMaintenanceSessionLocal, SessionLocal
from app.memory.consolidation_engine.jobs import (
    run_episodic_to_semantic,
    run_procedural_learning,
)
from app.memory.outbox_drain import OutboxDrain


def test_production_refuses_privileged_memory_work_without_separate_dsn(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("MEMORY_MAINTENANCE_DATABASE_URL", raising=False)
    settings = Settings()
    with pytest.raises(RuntimeError, match="MEMORY_MAINTENANCE_DATABASE_URL"):
        settings.assert_memory_maintenance_configured()


def test_background_defaults_never_select_request_runtime_factory():
    assert MemoryMaintenanceSessionLocal is not SessionLocal
    assert OutboxDrain.__init__.__kwdefaults__["session_factory"] is MemoryMaintenanceSessionLocal
    assert (
        run_episodic_to_semantic.__kwdefaults__["session_factory"] is MemoryMaintenanceSessionLocal
    )
    assert (
        run_procedural_learning.__kwdefaults__["session_factory"] is MemoryMaintenanceSessionLocal
    )


def test_production_worker_needs_no_gateway_secrets(monkeypatch):
    dsn = "postgresql://worker:maintenance-password-2026@postgres:5432/youtab_ai"
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("YOUTAB_PROCESS_ROLE", "memory-maintenance-worker")
    monkeypatch.setenv("DATABASE_URL", dsn)
    monkeypatch.setenv("MEMORY_MAINTENANCE_DATABASE_URL", dsn)
    for name in (
        "JWT_SECRET",
        "MEMORY_CURSOR_HMAC_KEY",
        "OPENAI_API_KEY",
        "DEEPSEEK_API_KEY",
        "MOONSHOT_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    reset_settings()
    try:
        assert get_settings().process_role == "memory-maintenance-worker"
    finally:
        reset_settings()


def test_production_worker_refuses_gateway_or_provider_credentials(monkeypatch):
    dsn = "postgresql://worker:maintenance-password-2026@postgres:5432/youtab_ai"
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("YOUTAB_PROCESS_ROLE", "memory-maintenance-worker")
    monkeypatch.setenv("DATABASE_URL", dsn)
    monkeypatch.setenv("MEMORY_MAINTENANCE_DATABASE_URL", dsn)
    monkeypatch.setenv("JWT_SECRET", "should-not-enter-worker")
    settings = Settings()
    with pytest.raises(RuntimeError, match="request/provider credentials are forbidden"):
        settings.assert_memory_worker_production_safe()
