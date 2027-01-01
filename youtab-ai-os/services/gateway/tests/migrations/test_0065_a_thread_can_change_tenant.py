"""A thread's tenant can be changed, and everything hanging off it follows.

Migration 0064 left 727 chat rows in the shared tenant and reported them as
"destination row already exists". That label was wrong: the handler caught
``IntegrityError`` and assumed uniqueness. The live constraints are composite
foreign keys with ``tenant_id`` inside them and no ``ON UPDATE`` clause, so the
real error was ``ForeignKeyViolation`` — moving a thread breaks the reference
from its own messages, and there is no order that avoids it.

The consequence is bigger than one migration: **a thread's tenant was
unchangeable by any means**, which the Workspace Authority of ADR 0039 would
have hit the moment it tried to move a workspace.

PostgreSQL only. The defect is a composite-foreign-key violation and the fix is
``ON UPDATE CASCADE``; SQLite enforces neither the way this needs.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import sqlalchemy as sa
from app.db.database import engine as app_engine

_PG_ONLY = pytest.mark.skipif(
    app_engine.dialect.name != "postgresql",
    reason=(
        "composite foreign keys with ON UPDATE CASCADE; SQLite does not enforce "
        "these the way the defect requires. CI runs PostgreSQL, where these MUST pass."
    ),
)

MIGRATION = (
    Path(__file__).resolve().parents[2] / "alembic/versions/0065_a_thread_can_change_tenant.py"
)

SCHEMA = """
CREATE TABLE youtab_chat_thread (
    id text NOT NULL, tenant_id text NOT NULL, owner_user_id text,
    PRIMARY KEY (id), UNIQUE (id, tenant_id));
CREATE TABLE youtab_chat_message (
    id text NOT NULL, tenant_id text NOT NULL, thread_id text NOT NULL,
    PRIMARY KEY (id), UNIQUE (id, tenant_id),
    CONSTRAINT fk_youtab_chat_message_thread_tenant
      FOREIGN KEY (thread_id, tenant_id)
      REFERENCES youtab_chat_thread(id, tenant_id) ON DELETE CASCADE);
CREATE TABLE youtab_chat_stream_event (
    id serial PRIMARY KEY, tenant_id text NOT NULL, thread_id text NOT NULL,
    CONSTRAINT fk_youtab_chat_stream_event_thread_tenant
      FOREIGN KEY (thread_id, tenant_id)
      REFERENCES youtab_chat_thread(id, tenant_id) ON DELETE CASCADE);
CREATE TABLE youtab_chat_lifecycle_event (
    id serial PRIMARY KEY, tenant_id text NOT NULL, thread_id text NOT NULL,
    CONSTRAINT fk_youtab_chat_lifecycle_event_thread_tenant
      FOREIGN KEY (thread_id, tenant_id)
      REFERENCES youtab_chat_thread(id, tenant_id) ON DELETE CASCADE);
CREATE TABLE youtab_chat_message_file (
    id serial PRIMARY KEY, tenant_id text NOT NULL, message_id text NOT NULL,
    CONSTRAINT fk_youtab_chat_message_file_message_tenant
      FOREIGN KEY (message_id, tenant_id)
      REFERENCES youtab_chat_message(id, tenant_id) ON DELETE CASCADE);
"""

SEED = """
INSERT INTO youtab_chat_thread VALUES ('t1','_public','u1'), ('t2','_public',NULL);
INSERT INTO youtab_chat_message VALUES ('m1','_public','t1'), ('m2','_public','t2');
INSERT INTO youtab_chat_stream_event (tenant_id, thread_id)
  VALUES ('_public','t1'), ('_public','t2');
INSERT INTO youtab_chat_lifecycle_event (tenant_id, thread_id) VALUES ('_public','t1');
INSERT INTO youtab_chat_message_file (tenant_id, message_id) VALUES ('_public','m1');
"""

#: Taken from the migration, never restated. A duplicate here made a control
#: that broke the migration's own SQL change no test result at all.
MOVE_PARAMS = {"prefix": "org_", "shared": "_public"}


def load_migration():
    spec = importlib.util.spec_from_file_location("mig_0065", MIGRATION)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def conn():
    """Production's constraint shape, in temp tables, rolled back afterwards."""
    with app_engine.connect() as connection:
        transaction = connection.begin()
        try:
            for statement in filter(None, (s.strip() for s in SCHEMA.split(";"))):
                connection.execute(sa.text(statement.replace("CREATE TABLE", "CREATE TEMP TABLE")))
            for statement in filter(None, (s.strip() for s in SEED.split(";"))):
                connection.execute(sa.text(statement))
            yield connection
        finally:
            transaction.rollback()


def in_shared(conn, table: str) -> int:
    return conn.execute(
        sa.text(f"SELECT count(*) FROM {table} WHERE tenant_id = '_public'")
    ).scalar()


@_PG_ONLY
def test_without_the_cascade_a_thread_cannot_move_at_all(conn):
    """The positive control, and the correction of 0064's diagnosis.

    Not a unique violation. A foreign key one, from the thread's own messages.
    """
    with pytest.raises(sa.exc.IntegrityError) as caught:
        conn.execute(sa.text("UPDATE youtab_chat_thread SET tenant_id='org_u1' WHERE id='t1'"))

    assert (
        "ForeignKeyViolation" in str(type(caught.value.orig).__name__)
        or "foreign key" in str(caught.value).lower()
    )


@_PG_ONLY
def test_a_thread_takes_its_whole_conversation_with_it(conn):
    mig = load_migration()

    mig._recreate(conn, on_update="CASCADE")
    conn.execute(sa.text(mig.MOVE_THREADS), MOVE_PARAMS)

    assert in_shared(conn, "youtab_chat_thread") == 1, "the owned thread did not move"
    assert in_shared(conn, "youtab_chat_message") == 1
    assert in_shared(conn, "youtab_chat_stream_event") == 1
    assert in_shared(conn, "youtab_chat_lifecycle_event") == 0
    tenant = conn.execute(
        sa.text("SELECT tenant_id FROM youtab_chat_message WHERE id='m1'")
    ).scalar()
    assert tenant == "org_u1", "the message did not follow its thread"


@_PG_ONLY
def test_a_file_two_hops_away_follows_too(conn):
    """file -> message -> thread. The chain that made a single statement work."""
    mig = load_migration()

    mig._recreate(conn, on_update="CASCADE")
    conn.execute(sa.text(mig.MOVE_THREADS), MOVE_PARAMS)

    assert in_shared(conn, "youtab_chat_message_file") == 0
    tenant = conn.execute(sa.text("SELECT tenant_id FROM youtab_chat_message_file")).scalar()
    assert tenant == "org_u1"


@_PG_ONLY
def test_a_thread_with_no_owner_is_left_where_it_is(conn):
    """A transcript belongs to a person. The wrong person is worse than none."""
    mig = load_migration()

    mig._recreate(conn, on_update="CASCADE")
    conn.execute(sa.text(mig.MOVE_THREADS), MOVE_PARAMS)

    orphan = conn.execute(
        sa.text("SELECT tenant_id FROM youtab_chat_thread WHERE id='t2'")
    ).scalar()
    assert orphan == "_public"
    stranded = conn.execute(
        sa.text("SELECT tenant_id FROM youtab_chat_message WHERE id='m2'")
    ).scalar()
    assert stranded == "_public", "a message was moved off a thread that names no owner"


@_PG_ONLY
def test_deleting_a_thread_still_removes_its_messages(conn):
    """ON DELETE CASCADE must survive the rewrite.

    The constraints are dropped and re-added; adding ON UPDATE while quietly
    losing ON DELETE would leave orphaned transcripts behind every deletion,
    and nothing else in the suite would notice.
    """
    mig = load_migration()
    mig._recreate(conn, on_update="CASCADE")

    conn.execute(sa.text("DELETE FROM youtab_chat_thread WHERE id='t1'"))

    left = conn.execute(
        sa.text("SELECT count(*) FROM youtab_chat_message WHERE thread_id='t1'")
    ).scalar()
    assert left == 0, "ON DELETE CASCADE was lost when the constraint was rewritten"


def test_the_models_declare_what_the_migration_did():
    """`alembic check` compares the database against the models, not the
    migration. Changing one without the other is drift: the schema has
    ON UPDATE CASCADE, the models do not, and the next autogenerate proposes
    taking it back out. CI caught exactly this, and no test here could have —
    they exercise the migration, not the agreement between model and database.

    Read as text on purpose. Reflecting the constraint would report what
    SQLAlchemy resolved, and the drift is in what the file declares.
    """
    orm = (Path(__file__).resolve().parents[2] / "app/youtab_chat/orm.py").read_text(
        encoding="utf-8"
    )

    for name in (
        "fk_youtab_chat_stream_event_thread_tenant",
        "fk_youtab_chat_lifecycle_event_thread_tenant",
        "fk_youtab_chat_message_thread_tenant",
        "fk_youtab_chat_message_file_message_tenant",
    ):
        start = orm.index(f'name="{name}"')
        block = orm[start : start + 600]
        assert 'onupdate="CASCADE"' in block, f"{name} does not declare onupdate"
        assert 'ondelete="CASCADE"' in block, f"{name} lost ondelete"
