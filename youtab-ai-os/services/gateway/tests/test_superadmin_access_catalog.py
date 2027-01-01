from __future__ import annotations

import pytest
from app.auth.permissions_catalog import PERMISSION_LABELS, PERMISSIONS, TEMPLATES
from app.superadmin.access_routes import permission_catalog


@pytest.mark.asyncio
async def test_owner_catalog_is_the_authorization_source_of_truth():
    result = await permission_catalog(_actor={"user_id": "owner"})
    assert {row["permission"] for row in result["permissions"]} == set(PERMISSIONS)
    assert {row["permission"]: row["label"] for row in result["permissions"]} == {
        permission: PERMISSION_LABELS[permission] for permission in PERMISSIONS
    }
    assert result["templates"] == {
        name: sorted(permissions) for name, permissions in sorted(TEMPLATES.items())
    }
    assert result["default_policy"] == "deny"
