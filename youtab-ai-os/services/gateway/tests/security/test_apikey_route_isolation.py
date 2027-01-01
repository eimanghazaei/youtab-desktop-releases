"""API-key management is scoped to the authenticated principal.

The production defect returned every API key to every authenticated account.
Because that response included key ids, the sibling revoke route then let the
same account deactivate credentials belonging to somebody else.  These tests
use a real SQLAlchemy query over three principals; a mocked query can appear to
carry filters without proving that the filters select the right rows.
"""

from __future__ import annotations

import asyncio

from app.apikeys.routes import list_keys, revoke_key
from app.db.apikey_models import APIKey
from sqlalchemy import create_engine
from sqlalchemy.orm import Session


def _key(key_id: str, org_id: str, user_id: str) -> APIKey:
    return APIKey(
        id=key_id,
        org_id=org_id,
        user_id=user_id,
        name=key_id,
        hashed_key=f"hash-{key_id}",
        scopes="chat:write",
        rate_limit="100/min",
        usage_count=0,
        active=True,
    )


def _database() -> Session:
    engine = create_engine("sqlite://")
    APIKey.__table__.create(engine)
    database = Session(engine)
    database.add_all(
        [
            _key("callers-key", "org-a", "user-a"),
            _key("same-tenant-other-user", "org-a", "user-b"),
            _key("other-tenant", "org-b", "user-c"),
        ]
    )
    database.commit()
    return database


def test_list_returns_only_the_callers_keys() -> None:
    database = _database()
    try:
        response = asyncio.run(
            list_keys(
                user={"tenant_id": "org-a", "user_id": "user-a"},
                database=database,
            )
        )
    finally:
        database.close()

    assert [row["id"] for row in response["keys"]] == ["callers-key"]


def test_revoke_cannot_cross_a_user_boundary_inside_one_tenant() -> None:
    database = _database()
    try:
        response = asyncio.run(
            revoke_key(
                "same-tenant-other-user",
                user={"tenant_id": "org-a", "user_id": "user-a"},
                database=database,
            )
        )
        still_active = database.get(APIKey, "same-tenant-other-user").active
    finally:
        database.close()

    assert response == {"success": False, "detail": "key_not_found"}
    assert still_active is True


def test_revoke_cannot_cross_a_tenant_boundary() -> None:
    database = _database()
    try:
        response = asyncio.run(
            revoke_key(
                "other-tenant",
                user={"tenant_id": "org-a", "user_id": "user-a"},
                database=database,
            )
        )
        still_active = database.get(APIKey, "other-tenant").active
    finally:
        database.close()

    assert response == {"success": False, "detail": "key_not_found"}
    assert still_active is True


def test_revoke_deactivates_the_callers_own_key() -> None:
    database = _database()
    try:
        response = asyncio.run(
            revoke_key(
                "callers-key",
                user={"tenant_id": "org-a", "user_id": "user-a"},
                database=database,
            )
        )
        active = database.get(APIKey, "callers-key").active
    finally:
        database.close()

    assert response == {"success": True, "key_id": "callers-key", "active": False}
    assert active is False
