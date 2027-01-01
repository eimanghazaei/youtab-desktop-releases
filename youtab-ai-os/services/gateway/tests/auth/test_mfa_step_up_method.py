"""Generic OTP grants cannot masquerade as phishing-resistant WebAuthn."""

import importlib.util
import os
from pathlib import Path

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from app.auth.mfa_models import MfaStepUpGrant
from app.auth.mfa_service import active_phishing_resistant_step_up, grant_step_up
from app.auth.step_up_models import SCOPE_BUSINESS_READ_POLICY
from sqlalchemy import Column, DateTime, Integer, MetaData, String, Table, create_engine, inspect
from sqlalchemy.orm import Session


def test_only_webauthn_method_grants_phishing_resistant_policy():
    engine = create_engine("sqlite:///:memory:")
    MfaStepUpGrant.__table__.create(engine)
    with Session(engine) as db:
        for method in ("totp", "recovery"):
            grant_step_up(db, user_id="owner", org_id="tenant-a",
                          scope=SCOPE_BUSINESS_READ_POLICY, method=method)
        assert active_phishing_resistant_step_up(
            db, user_id="owner", org_id="tenant-a", scope=SCOPE_BUSINESS_READ_POLICY,
        ) is None
        grant = grant_step_up(db, user_id="owner", org_id="tenant-a",
                              scope=SCOPE_BUSINESS_READ_POLICY, method="webauthn")
        assert active_phishing_resistant_step_up(
            db, user_id="owner", org_id="tenant-a", scope=SCOPE_BUSINESS_READ_POLICY,
        ).id == grant.id
        assert active_phishing_resistant_step_up(
            db, user_id="other", org_id="tenant-a", scope=SCOPE_BUSINESS_READ_POLICY,
        ) is None
        assert active_phishing_resistant_step_up(
            db, user_id="owner", org_id="foreign", scope=SCOPE_BUSINESS_READ_POLICY,
        ) is None


def test_method_migration_defaults_old_grants_to_totp_and_blocks_unsafe_downgrade(monkeypatch):
    path = Path(__file__).resolve().parents[2] / "alembic/versions/0122_mfa_step_up_method.py"
    spec = importlib.util.spec_from_file_location("mfa_step_up_method_migration", path)
    assert spec and spec.loader
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    engine = create_engine(os.getenv("MFA_METHOD_MIGRATION_DATABASE_URL", "sqlite:///:memory:"))
    with engine.begin() as conn:
        Table("mfa_step_up_grants", MetaData(),
              Column("id", Integer, primary_key=True),
              Column("scope", String), Column("expires_at", DateTime)).create(conn)
        conn.exec_driver_sql(
            "INSERT INTO mfa_step_up_grants (id, scope, expires_at) "
            "VALUES (1, 'business_read_policy', '2999-01-01 00:00:00')"
        )
        monkeypatch.setattr(migration, "op", Operations(MigrationContext.configure(conn)))
        migration.upgrade()
        assert conn.exec_driver_sql(
            "SELECT method FROM mfa_step_up_grants WHERE id=1"
        ).scalar_one() == "totp"
        conn.exec_driver_sql("UPDATE mfa_step_up_grants SET method='webauthn' WHERE id=1")
        with pytest.raises(RuntimeError, match="expire"):
            migration.downgrade()
        conn.exec_driver_sql("UPDATE mfa_step_up_grants SET method='totp' WHERE id=1")
        migration.downgrade()
        assert "method" not in {
            column["name"] for column in inspect(conn).get_columns("mfa_step_up_grants")
        }
