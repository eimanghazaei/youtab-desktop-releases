"""Durable and truthful Session-to-engine-run association behavior."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from app.agents import session_run_store as store
from app.agents.project_models import AgentProject
from app.agents.session_models import AgentSession
from app.agents.session_run_models import AgentSessionRun
from fastapi import HTTPException
from sqlalchemy import create_engine, event
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker


@pytest.fixture()
def factory(monkeypatch):
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _enable_foreign_keys(connection, _record):
        connection.execute("PRAGMA foreign_keys=ON")

    AgentProject.__table__.create(bind=engine)
    AgentSession.__table__.create(bind=engine)
    AgentSessionRun.__table__.create(bind=engine)
    session_factory = sessionmaker(bind=engine)
    monkeypatch.setattr(store, "SessionLocal", session_factory)
    with session_factory() as db:
        db.add(
            AgentSession(
                id="ses_owned",
                tenant_id="tenant-a",
                owner_user_id="user-a",
                project_id=None,
                title="owned",
                archived=False,
                created_at=datetime.now(UTC),
                updated_at=datetime.now(UTC),
            )
        )
        db.commit()
    yield session_factory
    engine.dispose()


def test_link_is_durable_idempotent_and_owner_scoped(factory):
    values = {
        "tenant_id": "tenant-a",
        "user_id": "user-a",
        "session_id": "ses_owned",
        "run_id": "engine-run-1",
    }
    store.link_run(**values)
    store.link_run(**values)

    with factory() as db:
        rows = db.query(AgentSessionRun).all()
        assert len(rows) == 1
        assert (rows[0].session_id, rows[0].run_id) == ("ses_owned", "engine-run-1")
    assert store.run_ids_for_session(
        tenant_id="tenant-a", user_id="user-a", session_id="ses_owned"
    ) == ["engine-run-1"]
    assert (
        store.run_ids_for_session(tenant_id="tenant-a", user_id="user-b", session_id="ses_owned")
        == []
    )


def test_run_cannot_be_reassociated_and_partial_outcome_is_truthful(factory):
    store.link_run(
        tenant_id="tenant-a",
        user_id="user-a",
        session_id="ses_owned",
        run_id="engine-run-2",
    )
    with pytest.raises(HTTPException) as conflict:
        store.link_run(
            tenant_id="tenant-a",
            user_id="user-b",
            session_id="ses_other",
            run_id="engine-run-2",
        )
    assert conflict.value.status_code == 503
    assert conflict.value.detail["error"]["effect_state"] == "partial_unknown"
    assert conflict.value.detail["error"]["run_id"] == "engine-run-2"


def test_persistence_failure_is_not_swallowed_as_success(monkeypatch):
    class BrokenSession:
        def __enter__(self):
            raise OperationalError("open", {}, RuntimeError("database unavailable"))

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(store, "SessionLocal", BrokenSession)
    with pytest.raises(HTTPException) as unknown:
        store.link_run(
            tenant_id="tenant-a",
            user_id="user-a",
            session_id="ses_owned",
            run_id="engine-run-3",
        )
    assert unknown.value.status_code == 503
    assert unknown.value.detail["error"] == {
        "code": "session_run_association_unknown",
        "message": "run created; durable Session association is not confirmed",
        "effect_state": "partial_unknown",
        "run_id": "engine-run-3",
        "reason": "persistence_unavailable",
    }
