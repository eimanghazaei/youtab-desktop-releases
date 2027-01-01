"""Closed classification for PostgreSQL enforcement of Memory tables."""

from app.db.database import Base
from app.db.model_registry import register_all_models
from app.ops.db_acl_policy import (
    APPLICATION_PRIVILEGE_OVERRIDES,
    MEMORY_RUNTIME_ISOLATION_DISPOSITIONS,
)


def test_every_memory_table_has_an_explicit_runtime_isolation_disposition():
    register_all_models()
    actual = {name for name in Base.metadata.tables if name.startswith("memory_")}
    assert set(MEMORY_RUNTIME_ISOLATION_DISPOSITIONS) == actual


def test_unscoped_legacy_memory_is_not_granted_to_request_runtime():
    assert APPLICATION_PRIVILEGE_OVERRIDES["memory_records"] == frozenset()
    assert MEMORY_RUNTIME_ISOLATION_DISPOSITIONS["memory_records"] == "runtime_denied"
