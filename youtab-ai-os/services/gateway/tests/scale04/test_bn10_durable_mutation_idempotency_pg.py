"""BN-10 — the per-replica replay nonce is backstopped by DURABLE idempotency.

The learning-authority internal transport carries a per-process replay guard: a
``request_id`` is remembered in ``_consumed_request_ids`` (a module-level dict in
``app.learning_authority.internal_service``) so a replayed signed envelope is
rejected with 409. That guard is *process-local*: on more than one replica each
process has its own dict, so a replay that lands on a different replica than the
original — or on a restarted process — sails past the nonce check.

BN-10 asks: what stops that surviving replay from double-applying the mutation?
The answer is a DURABLE backstop that owes nothing to process memory — the
learning-authority service's own idempotency on ``(binding, idempotency_key)``.
``LearningAuthorityService._replay`` queries the durable ``learning_adoption_events``
table; a repeated adoption with the same binding and idempotency key returns the
historical event instead of appending a second one, regardless of which process
issues it.

This test proves that backstop WITHOUT touching ``internal_service.py`` or any
runtime: it drives the real ``LearningAuthorityService.adopt`` against real
PostgreSQL, then re-issues the SAME adoption request — same ``(binding,
idempotency_key)`` — through a second ``LearningAuthorityService`` bound to a
SEPARATE connection/session, and asserts no second event was appended, the stream
generation did not advance, and the same durable event id came back.

SCOPE / what this does NOT exercise. Both calls invoke ``LearningAuthorityService
.adopt`` DIRECTLY. They do not go through the signed internal transport, so the
signed-envelope verification and its process-local ``_consumed_request_ids`` nonce
guard in ``internal_service.py`` never run here — that transport boundary is a
separate concern proved elsewhere. What this test genuinely proves is the DURABLE,
service-level idempotency on ``(binding, idempotency_key)``: replaying the same
adoption across two INDEPENDENT DB sessions/connections (the case the per-process
nonce cannot catch across replicas, since a distinct process has an empty nonce
dict) returns the historical event instead of double-applying. It is deliberately
NOT a test of the signed replay/nonce transport path.

The full authorized-candidate scaffolding (candidate registration, signed
evidence, independent evaluation, eligibility receipt, and the 0110 migration)
is reused verbatim from the WP-13 learning-adoption harness so this proof
exercises exactly the production adoption path.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy.orm import Session

# Plain helpers/objects from the WP-13 harness (no fixtures imported): the
# migration module, the ORM model bundle, and the request/seed builders.
from tests.learning_adoption.conftest import (
    MIGRATION,
    adopt_request,
    evaluate_and_authorize,
    registration,
    service,
)
from tests.learning_adoption.conftest import policy as _policy


def _resolve_url() -> str:
    url = os.getenv("TEST_DATABASE_URL", "")
    return url if url.startswith(("postgresql://", "postgresql+psycopg://")) else ""


URL = _resolve_url()

pytestmark = pytest.mark.skipif(
    not URL,
    reason="BN-10 durable-idempotency backstop is PostgreSQL-only; set a "
    "postgresql:// TEST_DATABASE_URL",
)


@pytest.fixture()
def adoption_db() -> Iterator[tuple[sa.Engine, str]]:
    """A throwaway schema with the 0110 learning-adoption tables migrated in.

    Mirrors the WP-13 ``learning_db`` fixture but yields the engine and schema so
    this test can open SEPARATE connections (distinct replicas) against it.
    """
    engine = sa.create_engine(URL, pool_pre_ping=True, future=True)
    schema = f"scale04_bn10_{uuid.uuid4().hex[:12]}"
    with engine.connect() as conn:
        conn.execute(sa.text(f'CREATE SCHEMA "{schema}"'))
        conn.commit()
        conn.execute(sa.text(f'SET search_path TO "{schema}", public'))
        context = MigrationContext.configure(conn)
        previous = MIGRATION.op
        MIGRATION.op = Operations(context)
        try:
            MIGRATION.upgrade()
            conn.commit()
        finally:
            MIGRATION.op = previous
    try:
        yield engine, schema
    finally:
        with engine.connect() as conn:
            conn.execute(sa.text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
            conn.commit()
        engine.dispose()


def _open_replica(engine: sa.Engine, schema: str) -> Session:
    """A Session on its OWN connection with the test schema on the search path."""
    conn = engine.connect()
    conn.execute(sa.text(f'SET search_path TO "{schema}", public'))
    conn.commit()
    return Session(bind=conn)


def _count_events(engine: sa.Engine, schema: str) -> int:
    with engine.connect() as conn:
        conn.execute(sa.text(f'SET search_path TO "{schema}", public'))
        return int(conn.scalar(sa.text("SELECT count(*) FROM learning_adoption_events")))


def _generation(engine: sa.Engine, schema: str) -> int:
    with engine.connect() as conn:
        conn.execute(sa.text(f'SET search_path TO "{schema}", public'))
        return int(conn.scalar(sa.text("SELECT generation FROM learning_adoption_streams")))


@pytest.mark.integration
def test_replayed_mutation_from_a_second_session_does_not_double_apply(
    adoption_db: tuple[sa.Engine, str],
) -> None:
    """A durable backstop stops a re-issued adoption from applying twice.

    Session 1 authorizes a candidate and adopts it. Session 2 — a fresh
    connection whose ``LearningAuthorityService`` shares no in-process state with
    the first, i.e. exactly the case the per-process nonce cannot catch across
    replicas — re-issues the SAME adoption request. The durable
    ``(binding, idempotency_key)`` idempotency returns the historical event; no
    second event is appended and the stream generation does not advance.

    Scope: both calls invoke ``LearningAuthorityService.adopt`` directly, so this
    proves the durable service-level idempotency across independent DB
    sessions/connections. It does NOT drive the signed internal transport or its
    process-local nonce guard — that boundary is separate and out of scope here.
    """
    engine, schema = adoption_db
    request = adopt_request("candidate-a", "eligibility-candidate-a", event_id="event-bn10")

    # Replica 1: seed the authorized candidate and perform the adoption.
    replica1 = _open_replica(engine, schema)
    try:
        authority1 = service(replica1)
        authority1.register_candidate(registration())
        evaluate_and_authorize(replica1, "candidate-a")
        first = authority1.adopt(request, _policy())
        replica1.commit()
        first_event_id = first.event_id
    finally:
        replica1.close()

    assert _count_events(engine, schema) == 1
    assert _generation(engine, schema) == 1

    # Replica 2: a distinct connection/session re-issues the identical request
    # through a fresh service instance. A distinct process's in-process nonce dict
    # would be empty, so the process-local guard could not catch this across
    # replicas — the durable idempotency is the only thing standing between a
    # re-issued adoption and a double application. (This calls adopt() directly;
    # it does not exercise the signed transport's nonce path.)
    replica2 = _open_replica(engine, schema)
    try:
        authority2 = service(replica2)
        replayed = authority2.adopt(request, _policy())
        replica2.commit()
        replayed_event_id = replayed.event_id
    finally:
        replica2.close()

    # The re-issued adoption recovered the historical event, applied nothing new.
    assert replayed_event_id == first_event_id
    assert _count_events(engine, schema) == 1
    assert _generation(engine, schema) == 1
