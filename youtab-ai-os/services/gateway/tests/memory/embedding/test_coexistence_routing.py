"""Coexistence + read routing: never compare across spaces (ADR-0052).

This is the load-bearing suite. Two embedding spaces coexist in one store and a
query in one space must never score against a vector from the other, even when
the foreign vector is numerically closer.

ND mapping:
* ND-01 — reasoning consumes only same-space recall (routing returns same-space
  hits only, so the Brain is never fed cross-space candidates).
* ND-04 — an authorised query recalls every same-space row it is entitled to.
* ND-08 — all-foreign recall is DEGRADED with a named reason; a dimension
  inconsistency is an explicit FAILED.
* ND-09 — the space filter composes with tenant/user scope and never truncates
  a rightful same-space row (foreign rows cannot evict before LIMIT).
* ND-11 — the space predicate runs before LIMIT; recency of foreign rows cannot
  make a comparable row unreachable.
"""

from __future__ import annotations

import uuid

from app.memory.embedding.engine import DeterministicEngine
from app.memory.embedding.identity import EngineDescriptor
from app.memory.embedding.persistence import identity_for, write_identity_row
from app.memory.embedding.routing import (
    MEMORY_SPACE_DIM_INCONSISTENT,
    MEMORY_SPACE_MISMATCH,
    RouteStatus,
    route_similarity,
)

from .conftest import POSTGRES_ONLY

pytestmark = POSTGRES_ONLY

# Two distinct semantic spaces, both deterministic, both dim 4.
SPACE_A = DeterministicEngine(model="engine-A", dim=4).descriptor
SPACE_B = DeterministicEngine(model="engine-B", dim=4).descriptor


def _put(db, *, descriptor: EngineDescriptor, tenant: str, vector, user="u-1", kind="episodic"):
    oid = uuid.uuid4().hex
    ident = identity_for(descriptor, text=f"text-{oid}", tenant_id=tenant, user_id=user)
    write_identity_row(db, object_kind=kind, object_id=oid, identity=ident, vector=vector)
    return oid


def test_a_query_in_space_B_never_scores_a_space_A_vector(db, tenant):
    """THE invariant: identity gates comparability, not distance.

    The space-A vector is a *perfect* cosine match for the query; the space-B
    vector is a worse match. A query in space B must still return only the
    space-B object — proving the filter is by space id, not by number.
    """

    query = [1.0, 0.0, 0.0, 0.0]
    a_id = _put(db, descriptor=SPACE_A, tenant=tenant, vector=[1.0, 0.0, 0.0, 0.0])  # cos 1.0
    b_id = _put(db, descriptor=SPACE_B, tenant=tenant, vector=[0.6, 0.8, 0.0, 0.0])  # cos 0.6
    db.commit()

    result = route_similarity(
        db,
        active_space_id=SPACE_B.space_id,
        query_vector=query,
        tenant_id=tenant,
        limit=8,
    )

    assert result.status is RouteStatus.COMPLETED
    returned = {h.object_id for h in result.hits}
    # positive control: the same-space object IS returned
    assert b_id in returned
    # negative: the closer, foreign-space object is NOT returned
    assert a_id not in returned
    # and it was accounted as an excluded foreign candidate, under space B
    assert result.excluded_foreign == 1
    assert result.active_space_id == SPACE_B.space_id
    assert all(h.space_id == SPACE_B.space_id for h in result.hits)


def test_all_foreign_space_recall_is_degraded_not_empty(db, tenant):
    """ND-08: memories exist but only in another space → DEGRADED, not empty."""

    _put(db, descriptor=SPACE_A, tenant=tenant, vector=[1.0, 0.0, 0.0, 0.0])
    db.commit()

    result = route_similarity(
        db,
        active_space_id=SPACE_B.space_id,
        query_vector=[1.0, 0.0, 0.0, 0.0],
        tenant_id=tenant,
        limit=8,
    )
    assert result.status is RouteStatus.DEGRADED
    assert result.reason == MEMORY_SPACE_MISMATCH
    assert result.excluded_foreign == 1
    assert result.hits == []


def test_genuinely_empty_recall_is_completed_not_degraded(db, tenant):
    """The DEGRADED signal is meaningful only if 'no memory' stays COMPLETED."""

    result = route_similarity(
        db,
        active_space_id=SPACE_B.space_id,
        query_vector=[1.0, 0.0, 0.0, 0.0],
        tenant_id=tenant,
        limit=8,
    )
    assert result.status is RouteStatus.COMPLETED
    assert result.reason is None
    assert result.excluded_foreign == 0
    assert result.hits == []


def test_many_recent_foreign_rows_cannot_evict_one_older_same_space_row(db, tenant):
    """ND-09 / ND-11: the space predicate runs before LIMIT.

    One same-space row and twenty foreign-space rows, LIMIT 5. The single
    comparable row must survive — foreign rows never occupy a limit slot.
    """

    keeper = _put(db, descriptor=SPACE_B, tenant=tenant, vector=[0.2, 0.9, 0.1, 0.0])
    for _ in range(20):
        _put(db, descriptor=SPACE_A, tenant=tenant, vector=[1.0, 0.0, 0.0, 0.0])
    db.commit()

    result = route_similarity(
        db,
        active_space_id=SPACE_B.space_id,
        query_vector=[1.0, 0.0, 0.0, 0.0],
        tenant_id=tenant,
        limit=5,
    )
    assert result.status is RouteStatus.COMPLETED
    assert result.considered_same_space == 1
    assert result.excluded_foreign == 20
    assert [h.object_id for h in result.hits] == [keeper]


def test_dimension_inconsistency_is_an_explicit_failure(db, tenant):
    """ND-08: a row whose vector length disagrees with its declared dim → FAILED."""

    oid = uuid.uuid4().hex
    # Descriptor says dim 4, but we store a length-3 vector: self-inconsistent.
    ident = identity_for(SPACE_B, text="bad", tenant_id=tenant, user_id="u-1")
    assert ident.dim == 4
    write_identity_row(
        db, object_kind="episodic", object_id=oid, identity=ident, vector=[0.1, 0.2, 0.3]
    )
    db.commit()

    result = route_similarity(
        db,
        active_space_id=SPACE_B.space_id,
        query_vector=[1.0, 0.0, 0.0, 0.0],
        tenant_id=tenant,
        limit=8,
    )
    assert result.status is RouteStatus.FAILED
    assert result.reason == MEMORY_SPACE_DIM_INCONSISTENT


def test_authorised_recall_returns_every_same_space_row(db, tenant):
    """ND-04: the space filter adds no ceiling beyond comparability."""

    ids = {
        _put(db, descriptor=SPACE_B, tenant=tenant, vector=[1.0, 0.0, 0.0, 0.0]),
        _put(db, descriptor=SPACE_B, tenant=tenant, vector=[0.0, 1.0, 0.0, 0.0]),
        _put(db, descriptor=SPACE_B, tenant=tenant, vector=[0.0, 0.0, 1.0, 0.0]),
    }
    db.commit()

    result = route_similarity(
        db,
        active_space_id=SPACE_B.space_id,
        query_vector=[1.0, 1.0, 1.0, 0.0],
        tenant_id=tenant,
        limit=8,
    )
    assert result.status is RouteStatus.COMPLETED
    assert {h.object_id for h in result.hits} == ids


def test_space_filter_composes_with_user_scope(db, tenant):
    """ND-09: a same-space row of another user is never returned cross-user."""

    mine = _put(db, descriptor=SPACE_B, tenant=tenant, vector=[1.0, 0.0, 0.0, 0.0], user="u-1")
    _put(db, descriptor=SPACE_B, tenant=tenant, vector=[1.0, 0.0, 0.0, 0.0], user="u-2")
    db.commit()

    result = route_similarity(
        db,
        active_space_id=SPACE_B.space_id,
        query_vector=[1.0, 0.0, 0.0, 0.0],
        tenant_id=tenant,
        user_id="u-1",
        limit=8,
    )
    assert {h.object_id for h in result.hits} == {mine}
