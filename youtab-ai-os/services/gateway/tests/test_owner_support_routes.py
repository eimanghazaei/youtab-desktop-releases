from __future__ import annotations

from app.auth.dependencies import get_current_user
from app.db.database import Base
from app.db.support_models import SupportTicket
from app.db.user_models import ROLE_SUPER_ADMIN
from app.support import routes
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


def test_owner_support_list_is_real_and_status_change_requires_step_up():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    session = factory()
    session.add(
        SupportTicket(
            id="ticket-1",
            user_id="user-1",
            subject="Need help",
            message="Real stored ticket",
            priority="high",
        )
    )
    session.commit()
    session.close()

    app = FastAPI()
    app.include_router(routes.owner_router)
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "owner",
        "username": "owner",
        "role": ROLE_SUPER_ADMIN,
        "tenant_id": "platform",
    }

    def database():
        db = factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[routes.db] = database
    client = TestClient(app, raise_server_exceptions=False)
    response = client.get("/v1/superadmin/support/tickets")
    assert response.status_code == 200
    assert response.json()["tickets"][0]["message"] == "Real stored ticket"

    refused = client.post("/v1/superadmin/support/tickets/ticket-1/status/resolved")
    assert refused.status_code in {401, 403}
    engine.dispose()
