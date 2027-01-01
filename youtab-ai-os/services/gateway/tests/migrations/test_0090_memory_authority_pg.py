"""Real PostgreSQL transition proof for Memory authority revision 0090.

This suite is intentionally opt-in because it moves the whole target database
between Alembic revisions.  The blocking CI step gives it a dedicated invocation,
sets ``YOUTAB_REQUIRE_MEMORY_AUTHORITY_MIGRATION_PG=1``, and verifies the JUnit
report contains one executed test and zero skips.  That keeps an ordinary backend
run safe without allowing the required migration proof to become a silent green.

Unlike the repository's compatibility bootstrap, this test does not create the
0090 schema with ORM metadata and stamp it as migrated.  It starts from a database
whose revision is 0090, uses Alembic itself to reach the real 0089 schema, inserts
populated legacy rows there, and invokes the 0090 upgrade body through Alembic.
"""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext

_REQUIRED = os.environ.get("YOUTAB_REQUIRE_MEMORY_AUTHORITY_MIGRATION_PG") == "1"
pytestmark = pytest.mark.skipif(
    not _REQUIRED,
    reason=(
        "0090 migration proof moves the complete database between revisions; "
        "the blocking CI invocation must opt in explicitly"
    ),
)

_GATEWAY = Path(__file__).resolve().parents[2]
_REVISION_0089 = "0089_conserved_grants"
_REVISION_0090 = "0090_memory_authority"


def _database_url() -> str:
    url = os.environ.get("MEMORY_AUTHORITY_MIGRATION_TEST_DATABASE_URL", "")
    if not url:
        pytest.fail(
            "MEMORY_AUTHORITY_MIGRATION_TEST_DATABASE_URL is required; "
            "the PostgreSQL migration proof must not skip"
        )
    if not url.startswith(("postgresql://", "postgresql+psycopg://")):
        pytest.fail("0090 migration proof requires a real PostgreSQL URL")
    return url


def _alembic_config(url: str) -> Config:
    config = Config(str(_GATEWAY / "alembic.ini"))
    config.set_main_option("script_location", str(_GATEWAY / "alembic"))
    # ConfigParser treats percent signs as interpolation.  Escaping preserves
    # percent-encoded credentials rather than changing the connection target.
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return config


def _current_revision(engine: sa.Engine) -> str | None:
    with engine.connect() as connection:
        return MigrationContext.configure(connection).get_current_revision()


def _assert_authority_index_parity(engine: sa.Engine) -> None:
    actual = {item["name"] for item in sa.inspect(engine).get_indexes("memory_authority_decisions")}
    required = {
        "ix_memory_authority_decisions_tenant_id",
        "ix_memory_authority_decisions_user_id",
        "ix_memory_authority_decisions_agent_id",
        "ix_memory_authority_decisions_workspace_id",
        "ix_memory_authority_principal_purpose",
    }
    assert required <= actual, f"0090 authority indexes missing: {sorted(required - actual)}"
    short_term_actual = {
        item["name"] for item in sa.inspect(engine).get_indexes("memory_short_term")
    }
    short_term_required = {
        "ix_memory_short_term_user_id",
        "ix_memory_short_term_agent_id",
    }
    assert short_term_required <= short_term_actual, (
        "0090 short-term principal indexes missing: "
        f"{sorted(short_term_required - short_term_actual)}"
    )


def _assert_voice_memory_grant_schema(engine: sa.Engine) -> None:
    inspector = sa.inspect(engine)
    assert inspector.has_table("voice_memory_grants")
    actual = {item["name"] for item in inspector.get_indexes("voice_memory_grants")}
    required = {
        "ix_voice_memory_grants_tenant_id",
        "ix_voice_memory_grants_user_id",
        "ix_voice_memory_grant_principal_epoch",
        "uq_voice_memory_grant_active",
    }
    assert required <= actual, f"0090 Voice grant indexes missing: {sorted(required - actual)}"
    with engine.connect() as connection:
        trigger_count = connection.execute(
            sa.text(
                "SELECT count(*) FROM pg_trigger "
                "WHERE tgname = 'voice_memory_grants_immutable' AND NOT tgisinternal"
            )
        ).scalar_one()
    assert trigger_count == 1, "0090 Voice grant immutability trigger is missing"


def _prove_voice_memory_grant_constraints(
    connection: sa.Connection, suffix: str
) -> tuple[str, str]:
    tenant_id = f"wp12-voice-tenant-{suffix}"
    user_id = f"wp12-voice-user-{suffix}"
    connection.execute(
        sa.text(
            "INSERT INTO users (id, org_id, username, hashed_password, role, permissions, active, "
            "must_change_password, email_verified, locked, failed_login_count, mfa_enabled, "
            "webauthn_policy) VALUES ("
            ":user, :tenant, :username, 'unused', 'viewer', CAST('[]' AS json), true, "
            "false, true, false, 0, false, 'webauthn_optional')"
        ),
        {"user": user_id, "tenant": tenant_id, "username": f"voice-{suffix}"},
    )
    connection.execute(
        sa.text(
            "INSERT INTO voice_memory_grants ("
            "id, tenant_id, user_id, capability, grant_epoch, issued_by_user_id"
            ") VALUES (:id, :tenant, :user, 'long_term_memory', 1, :user)"
        ),
        {"id": f"wp12-voice-grant-1-{suffix}", "tenant": tenant_id, "user": user_id},
    )
    with (
        pytest.raises(sa.exc.IntegrityError) as duplicate_active,
        connection.begin_nested(),
    ):
        connection.execute(
            sa.text(
                "INSERT INTO voice_memory_grants ("
                "id, tenant_id, user_id, capability, grant_epoch, issued_by_user_id"
                ") VALUES (:id, :tenant, :user, 'long_term_memory', 2, :user)"
            ),
            {
                "id": f"wp12-voice-grant-duplicate-{suffix}",
                "tenant": tenant_id,
                "user": user_id,
            },
        )
    assert _sqlstate(duplicate_active.value) == "23505"

    connection.execute(
        sa.text(
            "UPDATE voice_memory_grants SET revoked_at = now(), revoked_by_user_id = :user "
            "WHERE id = :id"
        ),
        {"id": f"wp12-voice-grant-1-{suffix}", "user": user_id},
    )
    connection.execute(
        sa.text(
            "INSERT INTO voice_memory_grants ("
            "id, tenant_id, user_id, capability, grant_epoch, issued_by_user_id"
            ") VALUES (:id, :tenant, :user, 'long_term_memory', 2, :user)"
        ),
        {"id": f"wp12-voice-grant-2-{suffix}", "tenant": tenant_id, "user": user_id},
    )
    assert connection.execute(
        sa.text(
            "SELECT array_agg(grant_epoch ORDER BY grant_epoch) FROM voice_memory_grants "
            "WHERE tenant_id = :tenant AND user_id = :user"
        ),
        {"tenant": tenant_id, "user": user_id},
    ).scalar_one() == [1, 2]
    return tenant_id, user_id


def _prove_voice_memory_grant_immutability(
    connection: sa.Connection, *, tenant_id: str, user_id: str
) -> None:
    """Raw SQL cannot rewrite or erase retained grant history."""

    active_id = connection.execute(
        sa.text(
            "SELECT id FROM voice_memory_grants "
            "WHERE tenant_id = :tenant AND user_id = :user AND revoked_at IS NULL"
        ),
        {"tenant": tenant_id, "user": user_id},
    ).scalar_one()
    revoked_id = connection.execute(
        sa.text(
            "SELECT id FROM voice_memory_grants "
            "WHERE tenant_id = :tenant AND user_id = :user AND revoked_at IS NOT NULL "
            "ORDER BY grant_epoch LIMIT 1"
        ),
        {"tenant": tenant_id, "user": user_id},
    ).scalar_one()
    mutations = (
        ("UPDATE voice_memory_grants SET grant_epoch = grant_epoch + 10 WHERE id = :id", active_id),
        (
            "UPDATE voice_memory_grants SET expires_at = clock_timestamp() + interval '1 day' "
            "WHERE id = :id",
            active_id,
        ),
        ("UPDATE voice_memory_grants SET user_id = user_id || '-other' WHERE id = :id", active_id),
        (
            "UPDATE voice_memory_grants SET capability = 'rewritten' WHERE id = :id",
            active_id,
        ),
        (
            "UPDATE voice_memory_grants SET revoked_at = clock_timestamp(), "
            "revoked_by_user_id = 'not-the-owner' WHERE id = :id",
            active_id,
        ),
        (
            "UPDATE voice_memory_grants SET revoked_at = NULL, revoked_by_user_id = NULL "
            "WHERE id = :id",
            revoked_id,
        ),
        ("DELETE FROM voice_memory_grants WHERE id = :id", active_id),
    )
    for statement, grant_id in mutations:
        with pytest.raises(sa.exc.DBAPIError) as immutable, connection.begin_nested():
            connection.execute(sa.text(statement), {"id": grant_id})
        assert _sqlstate(immutable.value) == "55000"


def _prove_voice_memory_runtime(engine: sa.Engine, *, tenant_id: str, user_id: str) -> None:
    from app.memory.authority import MemoryAuthorityValidationError
    from app.memory.store import MemoryStore, _validate_current_effect_authority
    from app.memory.types import EventSource, MemoryEvent, MemoryKind, MemoryScope, RedactionState
    from app.voice.memory_boundary import DatabaseVoiceMemoryGrantResolver
    from app.voice.memory_boundary import bound_voice_memory_boundary
    from app.voice.memory_grant_service import (
        enable_personal_voice_memory,
        revoke_personal_voice_memory,
    )
    from sqlalchemy.orm import sessionmaker

    factory = sessionmaker(bind=engine, expire_on_commit=False)
    now = datetime.now(UTC)
    with factory() as db:
        enabled = enable_personal_voice_memory(
            db,
            tenant_id=tenant_id,
            user_id=user_id,
            expires_at=now + timedelta(days=30),
            request_id="wp12-real-pg-enable",
            ip_address="127.0.0.1",
            user_agent="wp12-real-pg-proof",
            now=now,
        )
        assert enabled.enabled is True and enabled.grant_epoch == 3

    resolver = DatabaseVoiceMemoryGrantResolver(factory)
    resolved = resolver.resolve_current(tenant_id=tenant_id, user_id=user_id, now=now)
    assert resolved is not None and resolved.grant_epoch == 3

    call_id = f"wp12-stale-grant-{uuid.uuid4().hex}"
    boundary = bound_voice_memory_boundary(
        tenant_id=tenant_id,
        user_id=user_id,
        call_id=call_id,
        resolver=resolver,
    ).resolve_current()
    assert boundary.authority is not None
    event = MemoryEvent(
        scope=MemoryScope(tenant_id=tenant_id, user_id=user_id),
        authority=boundary.authority,
        kind=MemoryKind.EPISODIC,
        source=EventSource.CALL_SEGMENT,
        content="Voice grant transaction proof",
    )

    # The same validator used by MemoryStore holds a row lock until the effect
    # transaction ends. A concurrent revoke cannot cross that admission point.
    with factory() as effect_db:
        _validate_current_effect_authority(
            effect_db,
            scope=event.scope,
            authority=event.authority,
            source=event.source.value,
        )
        with pytest.raises(sa.exc.DBAPIError) as raced_revoke, engine.begin() as revoke_connection:
            revoke_connection.execute(sa.text("SET LOCAL lock_timeout = '100ms'"))
            revoke_connection.execute(
                sa.text(
                    "UPDATE voice_memory_grants SET revoked_at = clock_timestamp(), "
                    "revoked_by_user_id = :user WHERE id = :grant"
                ),
                {"grant": resolved.grant_id, "user": user_id},
            )
        assert _sqlstate(raced_revoke.value) == "55P03"

    store = MemoryStore(session_factory=factory)
    persisted = store.insert_episodic(
        event=event,
        embedding=None,
        importance=0.9,
        redacted_content=event.content,
        redaction_state=RedactionState.NONE,
        pii_flags=[],
    )
    assert persisted.tenant_id == tenant_id

    with factory() as db:
        revoked = revoke_personal_voice_memory(
            db,
            tenant_id=tenant_id,
            user_id=user_id,
            request_id="wp12-real-pg-revoke",
            ip_address="127.0.0.1",
            user_agent="wp12-real-pg-proof",
            now=now + timedelta(seconds=1),
        )
        assert revoked.enabled is False and revoked.changed is True
        assert (
            db.execute(
                sa.text(
                    "SELECT count(*) FROM voice_memory_grants "
                    "WHERE tenant_id = :tenant AND user_id = :user"
                ),
                {"tenant": tenant_id, "user": user_id},
            ).scalar_one()
            == 3
        )
        assert (
            db.execute(
                sa.text(
                    "SELECT count(*) FROM auth_audit_log "
                    "WHERE org_id = :tenant AND user_id = :user "
                    "AND kind IN ('voice_memory_grant_issued','voice_memory_grant_revoked')"
                ),
                {"tenant": tenant_id, "user": user_id},
            ).scalar_one()
            == 3
        )
        authority_count_before_stale_replay = db.execute(
            sa.text(
                "SELECT count(*) FROM memory_authority_decisions " "WHERE correlation_id = :call_id"
            ),
            {"call_id": call_id},
        ).scalar_one()
        assert authority_count_before_stale_replay == 1

    # A streaming-layer snapshot taken before revoke is only a locator. The
    # effect transaction rechecks it and must not append either Memory or a new
    # allow decision after the grant is stale.
    with pytest.raises(MemoryAuthorityValidationError, match="grant is not current"):
        store.insert_episodic(
            event=event.model_copy(update={"content": "stale grant must not persist"}),
            embedding=None,
            importance=0.9,
            redacted_content="stale grant must not persist",
            redaction_state=RedactionState.NONE,
            pii_flags=[],
        )
    with factory() as db:
        assert (
            db.execute(
                sa.text(
                    "SELECT count(*) FROM memory_authority_decisions "
                    "WHERE correlation_id = :call_id"
                ),
                {"call_id": call_id},
            ).scalar_one()
            == 1
        )
    assert resolver.resolve_current(tenant_id=tenant_id, user_id=user_id, now=now) is None


def _sqlstate(error: sa.exc.IntegrityError) -> str | None:
    """Read either psycopg2's or psycopg3's stable SQLSTATE attribute."""

    return getattr(error.orig, "pgcode", None) or getattr(error.orig, "sqlstate", None)


def _insert_legacy_rows(connection: sa.Connection, suffix: str) -> dict[str, str]:
    ids = {
        "episodic": f"wp12-ep-{suffix}",
        "reflective": f"wp12-rf-{suffix}",
        "short_term": f"wp12-st-{suffix}",
        "tenant": f"wp12-tenant-{suffix}",
        "user": f"wp12-user-{suffix}",
        "run": f"wp12-run-{suffix}",
    }
    empty_list = "[]"
    empty_object = "{}"
    # Reproduce a vector written before 0086 introduced embedding-space
    # identity.  Its NOT VALID check intentionally conserves existing rows but
    # rejects new invalid inserts, so temporarily recreate that historical
    # state exactly rather than weakening the production constraint fixture.
    for table in ("memory_episodic", "memory_reflective"):
        connection.execute(
            sa.text(f"ALTER TABLE {table} " f"DROP CONSTRAINT ck_{table}_vector_has_space")
        )
    connection.execute(
        sa.text(
            "INSERT INTO memory_episodic ("
            "id, tenant_id, user_id, run_id, source, content, embedding, occurred_at, "
            "access_count, importance, confidence, tags, entities, pii_flags, "
            "redaction_state, decay_floor, pinned, provenance, reflected_into"
            ") VALUES ("
            ":id, :tenant, :user, :run, 'user_assertion', :content, "
            "CAST('[0.1, 0.2]' AS json), now(), "
            "0, 0.0, 1.0, "
            "CAST(:empty_list AS json), CAST(:empty_list AS json), "
            "CAST(:empty_list AS json), 'none', 0.0, false, "
            "CAST(:empty_object AS json), "
            "CAST(:empty_list AS json))"
        ),
        {
            "id": ids["episodic"],
            "tenant": ids["tenant"],
            "user": ids["user"],
            "run": ids["run"],
            "content": "legacy episodic content must survive 0089 to 0090",
            "empty_list": empty_list,
            "empty_object": empty_object,
        },
    )
    connection.execute(
        sa.text(
            "INSERT INTO memory_reflective ("
            "id, tenant_id, user_id, question, insight, source_ids, embedding, "
            "importance, confidence, horizon_hours, access_count"
            ") VALUES ("
            ":id, :tenant, :user, :question, :insight, CAST(:sources AS json), "
            "CAST('[0.3, 0.4]' AS json), 0.7, 0.7, 168, 0)"
        ),
        {
            "id": ids["reflective"],
            "tenant": ids["tenant"],
            "user": ids["user"],
            "question": "What evidence survived?",
            "insight": "legacy reflection content must survive 0089 to 0090",
            "sources": f'["{ids["episodic"]}"]',
        },
    )
    for table in ("memory_episodic", "memory_reflective"):
        connection.execute(
            sa.text(
                f"ALTER TABLE {table} "
                f"ADD CONSTRAINT ck_{table}_vector_has_space "
                "CHECK (embedding IS NULL OR embedding_space_id IS NOT NULL) NOT VALID"
            )
        )
    connection.execute(
        sa.text(
            "INSERT INTO memory_short_term (id, tenant_id, run_id, seq, role, content) "
            "VALUES (:id, :tenant, :run, 1, 'user', :content)"
        ),
        {
            "id": ids["short_term"],
            "tenant": ids["tenant"],
            "run": ids["run"],
            "content": "legacy short-term content must survive 0089 to 0090",
        },
    )
    connection.execute(
        sa.text(
            "INSERT INTO memory_audit "
            "(tenant_id, actor, action, target_kind, target_id, details) VALUES "
            "(:tenant, :user, 'remember', 'episodic', :episodic, CAST('{}' AS json)), "
            "(:tenant, :user, 'reflect', 'reflective', :reflective, CAST('{}' AS json))"
        ),
        ids,
    )
    connection.execute(
        sa.text(
            "INSERT INTO memory_outbox "
            "(tenant_id, kind, target_id, operation, payload, attempts) VALUES "
            "(:tenant, 'episodic', :episodic, 'upsert', CAST('{}' AS json), 0)"
        ),
        ids,
    )
    return ids


def _insert_allow_decision(
    connection: sa.Connection,
    *,
    decision_id: str,
    tenant_id: str,
    user_id: str | None,
    agent_id: str | None = None,
    correlation_id: str,
) -> None:
    actor_id = user_id or agent_id
    assert actor_id is not None
    connection.execute(
        sa.text(
            "INSERT INTO memory_authority_decisions ("
            "id, tenant_id, user_id, agent_id, operation, purpose, consent_basis, "
            "retention_class, source_surface, grant_reference, actor_id, correlation_id, "
            "policy_epoch, consent_epoch, decision"
            ") VALUES ("
            ":id, :tenant, :user, :agent, 'write', 'personal_continuity', "
            "'explicit_user_action', 'user_managed', 'wp12_migration_proof', "
            "'user-action:wp12-migration-proof', "
            ":actor, :correlation, 'wp12-memory-authority-v1', 1, 'allow')"
        ),
        {
            "id": decision_id,
            "tenant": tenant_id,
            "user": user_id,
            "agent": agent_id,
            "actor": actor_id,
            "correlation": correlation_id,
        },
    )


def _insert_authorized_episodic(
    connection: sa.Connection,
    *,
    memory_id: str,
    tenant_id: str,
    user_id: str,
    agent_id: str | None = None,
    authority_id: str | None,
) -> None:
    connection.execute(
        sa.text(
            "INSERT INTO memory_episodic ("
            "id, tenant_id, user_id, agent_id, authority_decision_id, source, content, "
            "occurred_at, access_count, importance, confidence, tags, entities, "
            "pii_flags, redaction_state, decay_floor, pinned, provenance, reflected_into"
            ") VALUES ("
            ":id, :tenant, :user, :agent, :authority, 'user_assertion', :content, now(), "
            "0, 0.0, 1.0, CAST('[]' AS json), CAST('[]' AS json), CAST('[]' AS json), "
            "'none', 0.0, false, "
            "CAST('{}' AS json), CAST('[]' AS json))"
        ),
        {
            "id": memory_id,
            "tenant": tenant_id,
            "user": user_id,
            "agent": agent_id,
            "authority": authority_id,
            "content": f"durable authority proof {memory_id}",
        },
    )


def _assert_legacy_backfill(connection: sa.Connection, ids: dict[str, str]) -> None:
    expected = {
        ids["episodic"]: ("write", ids["user"], ids["run"]),
        ids["reflective"]: ("reflect", ids["user"], ids["reflective"]),
        ids["short_term"]: ("write", "legacy-system", ids["run"]),
    }
    rows = connection.execute(
        sa.text(
            "SELECT source.id, authority.operation, authority.actor_id, "
            "authority.correlation_id, authority.decision, authority.purpose, "
            "authority.consent_basis, authority.retention_class, "
            "authority.consent_epoch, authority.policy_epoch "
            "FROM ("
            "SELECT id, tenant_id, authority_decision_id FROM memory_episodic "
            "UNION ALL SELECT id, tenant_id, authority_decision_id FROM memory_reflective "
            "UNION ALL SELECT id, tenant_id, authority_decision_id FROM memory_short_term"
            ") AS source JOIN memory_authority_decisions AS authority "
            "ON authority.id = source.authority_decision_id "
            "AND authority.tenant_id = source.tenant_id "
            "WHERE source.id IN (:episodic, :reflective, :short_term)"
        ),
        ids,
    ).all()
    assert len(rows) == 3
    for row in rows:
        operation, actor, correlation = expected[row.id]
        assert (row.operation, row.actor_id, row.correlation_id) == (
            operation,
            actor,
            correlation,
        )
        assert row.decision == "legacy_unresolved"
        assert row.purpose == "legacy_unresolved"
        assert row.consent_basis == "legacy_unresolved"
        assert row.retention_class == "legacy_unresolved"
        assert row.consent_epoch == 0
        assert row.policy_epoch == "legacy-unresolved"

    content = connection.execute(
        sa.text("SELECT content FROM memory_episodic WHERE id = :episodic"), ids
    ).scalar_one()
    assert content == "legacy episodic content must survive 0089 to 0090"
    conserved_vector = connection.execute(
        sa.text(
            "SELECT embedding, embedding_space_id FROM memory_episodic " "WHERE id = :episodic"
        ),
        ids,
    ).one()
    assert conserved_vector.embedding == [0.1, 0.2]
    assert conserved_vector.embedding_space_id is None
    insight = connection.execute(
        sa.text("SELECT insight FROM memory_reflective WHERE id = :reflective"), ids
    ).scalar_one()
    assert insight == "legacy reflection content must survive 0089 to 0090"
    conserved_reflection_vector = connection.execute(
        sa.text(
            "SELECT embedding, embedding_space_id FROM memory_reflective " "WHERE id = :reflective"
        ),
        ids,
    ).one()
    assert conserved_reflection_vector.embedding == [0.3, 0.4]
    assert conserved_reflection_vector.embedding_space_id is None
    constraints = connection.execute(
        sa.text(
            "SELECT conname, convalidated FROM pg_constraint "
            "WHERE conname IN ('ck_memory_episodic_vector_has_space', "
            "'ck_memory_reflective_vector_has_space')"
        )
    ).all()
    assert {row.conname: row.convalidated for row in constraints} == {
        "ck_memory_episodic_vector_has_space": False,
        "ck_memory_reflective_vector_has_space": False,
    }
    for table, memory_id in (
        ("memory_episodic", ids["episodic"]),
        ("memory_reflective", ids["reflective"]),
    ):
        with pytest.raises(sa.exc.IntegrityError) as still_enforced, connection.begin_nested():
            connection.execute(
                sa.text(f"UPDATE {table} SET embedding = embedding WHERE id = :id"),
                {"id": memory_id},
            )
        assert _sqlstate(still_enforced.value) == "23514"
    short_content = connection.execute(
        sa.text("SELECT content FROM memory_short_term WHERE id = :short_term"), ids
    ).scalar_one()
    assert short_content == "legacy short-term content must survive 0089 to 0090"

    linked_audits = connection.execute(
        sa.text(
            "SELECT target_id, authority_decision_id FROM memory_audit "
            "WHERE tenant_id = :tenant AND target_id IN (:episodic, :reflective)"
        ),
        ids,
    ).all()
    assert {row.target_id for row in linked_audits} == {
        ids["episodic"],
        ids["reflective"],
    }
    assert all(row.authority_decision_id for row in linked_audits)
    outbox_authority = connection.execute(
        sa.text(
            "SELECT authority_decision_id FROM memory_outbox "
            "WHERE tenant_id = :tenant AND target_id = :episodic"
        ),
        ids,
    ).scalar_one()
    assert outbox_authority is not None


def test_0089_to_0090_security_contract_on_real_postgresql() -> None:
    """Execute and prove the populated, constrained, reversible 0090 transition."""

    url = _database_url()
    config = _alembic_config(url)
    engine = sa.create_engine(url, future=True)
    suffix = uuid.uuid4().hex[:12]
    legacy_ids: dict[str, str] = {}

    assert engine.dialect.name == "postgresql"
    assert _current_revision(engine) == _REVISION_0090
    _assert_authority_index_parity(engine)
    _assert_voice_memory_grant_schema(engine)
    with engine.connect() as connection:
        assert (
            connection.execute(
                sa.text("SELECT to_regprocedure('refuse_memory_authority_mutation()')")
            ).scalar_one()
            is not None
        ), "0090 was stamped without executing its append-only function"
        assert (
            connection.execute(
                sa.text(
                    "SELECT count(*) FROM pg_trigger "
                    "WHERE tgname = 'memory_authority_decisions_append_only' "
                    "AND NOT tgisinternal"
                )
            ).scalar_one()
            == 1
        ), "0090 was stamped without executing its append-only trigger"
        assert (
            connection.execute(
                sa.text(
                    "SELECT count(*) FROM pg_trigger "
                    "WHERE tgname IN ("
                    "'memory_episodic_authority_principal', "
                    "'memory_reflective_authority_principal', "
                    "'memory_short_term_authority_principal') "
                    "AND NOT tgisinternal"
                )
            ).scalar_one()
            == 3
        ), "0090 was stamped without all durable principal-binding triggers"

    try:
        # Build a genuine 0089 schema through Alembic, populate it, then execute
        # the real 0090 upgrade body.  No create_all/stamp shortcut occurs here.
        command.downgrade(config, _REVISION_0089)
        assert _current_revision(engine) == _REVISION_0089
        assert not sa.inspect(engine).has_table("memory_authority_decisions")
        with engine.begin() as connection:
            legacy_ids = _insert_legacy_rows(connection, suffix)

        command.upgrade(config, _REVISION_0090)
        assert _current_revision(engine) == _REVISION_0090
        _assert_authority_index_parity(engine)
        _assert_voice_memory_grant_schema(engine)
        with engine.connect() as connection:
            _assert_legacy_backfill(connection, legacy_ids)
        # Before governed allow evidence exists, downgrade is safe; a second
        # real upgrade must recreate truthful legacy evidence without losing data.
        command.downgrade(config, _REVISION_0089)
        assert _current_revision(engine) == _REVISION_0089
        with engine.connect() as connection:
            assert (
                connection.execute(
                    sa.text("SELECT content FROM memory_episodic WHERE id = :episodic"),
                    legacy_ids,
                ).scalar_one()
                == "legacy episodic content must survive 0089 to 0090"
            )
        command.upgrade(config, _REVISION_0090)
        _assert_authority_index_parity(engine)
        _assert_voice_memory_grant_schema(engine)
        with engine.connect() as connection:
            _assert_legacy_backfill(connection, legacy_ids)
        with engine.begin() as connection:
            voice_tenant, voice_user = _prove_voice_memory_grant_constraints(connection, suffix)
            _prove_voice_memory_grant_immutability(
                connection,
                tenant_id=voice_tenant,
                user_id=voice_user,
            )

        tenant = f"wp12-tenant-security-{suffix}"
        user = f"wp12-user-security-{suffix}"
        authority = f"wp12-auth-{suffix}"

        # Durable Memory cannot be inserted without authority, with a missing
        # authority, or by reusing another tenant's authority decision.
        with (
            pytest.raises(sa.exc.IntegrityError) as missing_required,
            engine.begin() as connection,
        ):
            _insert_authorized_episodic(
                connection,
                memory_id=f"wp12-null-{suffix}",
                tenant_id=tenant,
                user_id=user,
                authority_id=None,
            )
        assert _sqlstate(missing_required.value) == "23502"

        with (
            pytest.raises(sa.exc.IntegrityError) as missing_fk,
            engine.begin() as connection,
        ):
            _insert_authorized_episodic(
                connection,
                memory_id=f"wp12-missing-fk-{suffix}",
                tenant_id=tenant,
                user_id=user,
                authority_id=f"wp12-no-authority-{suffix}",
            )
        assert _sqlstate(missing_fk.value) == "23503"

        with engine.begin() as connection:
            _insert_allow_decision(
                connection,
                decision_id=authority,
                tenant_id=tenant,
                user_id=user,
                correlation_id=f"wp12-cross-tenant-{suffix}",
            )
        with (
            pytest.raises(sa.exc.IntegrityError) as cross_tenant,
            engine.begin() as connection,
        ):
            _insert_authorized_episodic(
                connection,
                memory_id=f"wp12-cross-{suffix}",
                tenant_id=f"wp12-other-tenant-{suffix}",
                user_id=user,
                authority_id=authority,
            )
        assert _sqlstate(cross_tenant.value) == "23503"

        # The database, not only the application validator, binds an authority
        # to the exact nullable principal tuple.  Same-tenant reuse by another
        # user or agent must fail, and NULL is an exact value rather than a FK
        # wildcard.
        with (
            pytest.raises(sa.exc.IntegrityError) as cross_user,
            engine.begin() as connection,
        ):
            _insert_authorized_episodic(
                connection,
                memory_id=f"wp12-cross-user-{suffix}",
                tenant_id=tenant,
                user_id=f"wp12-other-user-{suffix}",
                authority_id=authority,
            )
        assert _sqlstate(cross_user.value) == "23503"

        agent_authority = f"wp12-agent-auth-{suffix}"
        agent_a = f"wp12-agent-a-{suffix}"
        with engine.begin() as connection:
            _insert_allow_decision(
                connection,
                decision_id=agent_authority,
                tenant_id=tenant,
                user_id=user,
                agent_id=agent_a,
                correlation_id=f"wp12-agent-{suffix}",
            )
        for memory_id, row_agent in (
            (f"wp12-cross-agent-{suffix}", f"wp12-agent-b-{suffix}"),
            (f"wp12-null-agent-{suffix}", None),
        ):
            with (
                pytest.raises(sa.exc.IntegrityError) as cross_agent,
                engine.begin() as connection,
            ):
                _insert_authorized_episodic(
                    connection,
                    memory_id=memory_id,
                    tenant_id=tenant,
                    user_id=user,
                    agent_id=row_agent,
                    authority_id=agent_authority,
                )
            assert _sqlstate(cross_agent.value) == "23503"

        with (
            pytest.raises(sa.exc.IntegrityError) as null_authority_agent,
            engine.begin() as connection,
        ):
            _insert_authorized_episodic(
                connection,
                memory_id=f"wp12-authority-null-agent-{suffix}",
                tenant_id=tenant,
                user_id=user,
                agent_id=agent_a,
                authority_id=authority,
            )
        assert _sqlstate(null_authority_agent.value) == "23503"

        # A failure after authority admission rolls back both the decision and
        # the durable Memory row.  A separate connection proves no partial
        # authority/effect pair escaped the failed transaction.
        rollback_authority = f"wp12-rollback-auth-{suffix}"
        rollback_memory = f"wp12-rollback-memory-{suffix}"
        with pytest.raises(sa.exc.IntegrityError), engine.begin() as connection:
            _insert_allow_decision(
                connection,
                decision_id=rollback_authority,
                tenant_id=tenant,
                user_id=user,
                correlation_id=f"wp12-rollback-{suffix}",
            )
            _insert_authorized_episodic(
                connection,
                memory_id=rollback_memory,
                tenant_id=tenant,
                user_id=user,
                authority_id=rollback_authority,
            )
            connection.execute(
                sa.text(
                    "INSERT INTO memory_short_term "
                    "(id, tenant_id, run_id, seq, role, content, authority_decision_id) "
                    "VALUES (:id, :tenant, :run, 1, 'user', 'force rollback', NULL)"
                ),
                {
                    "id": f"wp12-rollback-trigger-{suffix}",
                    "tenant": tenant,
                    "run": f"wp12-rollback-run-{suffix}",
                },
            )
        with engine.connect() as new_session:
            assert (
                new_session.execute(
                    sa.text("SELECT count(*) FROM memory_authority_decisions WHERE id = :id"),
                    {"id": rollback_authority},
                ).scalar_one()
                == 0
            )
            assert (
                new_session.execute(
                    sa.text("SELECT count(*) FROM memory_episodic WHERE id = :id"),
                    {"id": rollback_memory},
                ).scalar_one()
                == 0
            )

        # A successful authority+Memory transaction remains durable after the
        # original connection is gone and a new physical DB connection opens.
        durable_authority = f"wp12-durable-auth-{suffix}"
        durable_memory = f"wp12-durable-memory-{suffix}"
        with engine.begin() as connection:
            _insert_allow_decision(
                connection,
                decision_id=durable_authority,
                tenant_id=tenant,
                user_id=user,
                correlation_id=f"wp12-durable-{suffix}",
            )
            _insert_authorized_episodic(
                connection,
                memory_id=durable_memory,
                tenant_id=tenant,
                user_id=user,
                authority_id=durable_authority,
            )
        engine.dispose()
        with engine.connect() as new_session:
            assert (
                new_session.execute(
                    sa.text(
                        "SELECT content FROM memory_episodic "
                        "WHERE id = :memory AND authority_decision_id = :authority"
                    ),
                    {"memory": durable_memory, "authority": durable_authority},
                ).scalar_one()
                == f"durable authority proof {durable_memory}"
            )

        replacement_authority = f"wp12-replacement-auth-{suffix}"
        with engine.begin() as connection:
            _insert_allow_decision(
                connection,
                decision_id=replacement_authority,
                tenant_id=tenant,
                user_id=user,
                correlation_id=f"wp12-replacement-{suffix}",
            )
        with pytest.raises(sa.exc.DBAPIError) as rebound, engine.begin() as connection:
            connection.execute(
                sa.text(
                    "UPDATE memory_episodic SET authority_decision_id = :replacement "
                    "WHERE id = :memory"
                ),
                {"replacement": replacement_authority, "memory": durable_memory},
            )
        assert (
            getattr(rebound.value.orig, "pgcode", None)
            or getattr(rebound.value.orig, "sqlstate", None)
        ) == "55000"

        for statement in (
            "UPDATE memory_authority_decisions SET correlation_id = 'rewritten' WHERE id = :id",
            "DELETE FROM memory_authority_decisions WHERE id = :id",
        ):
            with pytest.raises(sa.exc.DBAPIError) as immutable, engine.begin() as connection:
                connection.execute(sa.text(statement), {"id": durable_authority})
            assert (
                getattr(immutable.value.orig, "pgcode", None)
                or getattr(immutable.value.orig, "sqlstate", None)
            ) == "55000"

        # Once any governed allow evidence exists, the migration must refuse
        # downgrade and leave both revision and evidence intact.
        with pytest.raises(RuntimeError, match="governed Memory authority evidence exists"):
            command.downgrade(config, _REVISION_0089)
        assert _current_revision(engine) == _REVISION_0090
        with engine.connect() as connection:
            assert (
                connection.execute(
                    sa.text(
                        "SELECT count(*) FROM memory_authority_decisions "
                        "WHERE id = :authority AND decision = 'allow'"
                    ),
                    {"authority": durable_authority},
                ).scalar_one()
                == 1
            )

        # Everything above is the historical 0090 schema contract. Runtime
        # code, however, is allowed to use columns introduced after 0090 and
        # must be exercised only against its matching current-head schema.
        # Upgrade the disposable clone through the real later migration bodies
        # before proving the current Voice-to-Memory path; never make an old
        # schema appear compatible by adding ad-hoc columns or weakening ORM
        # checks.
        command.upgrade(config, "head")
        _prove_voice_memory_runtime(engine, tenant_id=voice_tenant, user_id=voice_user)
    finally:
        # Preserve the dedicated proof database at head even when an assertion
        # fails.  Governed authority evidence is append-only by design, so this
        # disposable CI database is intentionally not scrubbed after the proof.
        if _current_revision(engine) == _REVISION_0089:
            command.upgrade(config, _REVISION_0090)
        engine.dispose()
