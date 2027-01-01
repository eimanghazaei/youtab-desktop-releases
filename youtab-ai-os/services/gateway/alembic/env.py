from __future__ import annotations

import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from app.core.settings import get_settings
from app.db.database import Base

# One canonical manifest, imported through one entry point.
#
# This was 40 hand-maintained `import app.…` lines, and six other places kept
# their own lists. None of the seven was complete: app.auth.step_up_models and
# app.db.oauth_flow_state_models were in none of them and reached Base.metadata
# only by transitive import. See app/db/model_registry.py.
from app.db.model_registry import register_all_models

# Registration happens BEFORE target_metadata is captured, and its result is
# consumed rather than discarded. A call whose value is thrown away can be
# replaced by a stub that registers nothing and no one notices until `alembic
# check` reports "no changes" about tables it cannot see; asserting the result
# makes that failure land here, in Alembic's own process, at import time.
# scripts/ops/model_registration_audit.py enforces both properties structurally.
_REGISTERED_MODULES = register_all_models()
if not _REGISTERED_MODULES:
    raise RuntimeError(
        "app.db.model_registry.register_all_models() registered no modules; "
        "target_metadata would be empty and alembic check would report a clean "
        "schema it never looked at."
    )

config = context.config

# Belt-and-braces: even if alembic.ini's interpolation didn't pick up the
# env var (older Alembic versions), inject the resolved DSN here.
if not config.get_main_option("sqlalchemy.url") or "${" in (
    config.get_main_option("sqlalchemy.url") or ""
):
    config.set_main_option("sqlalchemy.url", os.getenv("DATABASE_URL", get_settings().database_url))

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata

# A functional GIN index — ``to_tsvector('simple', content)`` on
# ``memory_episodic`` (migration 0084) — cannot be represented in ORM metadata,
# so ``alembic check`` autogenerate would perpetually propose dropping it. A
# declarative ``Index`` would not help: a reflected functional-index expression
# does not round-trip through SQLAlchemy metadata, so it would still mismatch.
# The migration owns this index; exclude it (by name) from the drift comparison.
#
# ``uq_claim_assertion_current`` (ADR-0068, migration 0117) is a PARTIAL unique
# index (``WHERE system_valid_to IS NULL``) that enforces "one current version
# per (source, generation, fingerprint) per scope". A partial index does not
# round-trip through ORM metadata cleanly either, so the migration owns it and it
# is excluded from the drift comparison for the same reason as the GIN index.
_AUTOGEN_IGNORED_INDEXES = frozenset(
    {"ix_memory_episodic_content_tsv", "uq_claim_assertion_current"}
)


def _include_object(object_, name, type_, reflected, compare_to):  # noqa: ANN001, ARG001
    if type_ == "index" and name in _AUTOGEN_IGNORED_INDEXES:
        return False
    return True


def run_migrations_offline() -> None:
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_object=_include_object,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            include_object=_include_object,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
