"""Deletion propagates across every version of an object (ADR-0052).

A forgotten object must not leave a stale vector recallable in some other
space. ``delete_all_versions`` removes every space's row for one object, and
only that object.
"""

from __future__ import annotations

from app.memory.embedding.engine import DeterministicEngine
from app.memory.embedding.persistence import (
    count_in_space,
    delete_all_versions,
    fetch_identity_rows,
    identity_for,
    write_identity_row,
)

from .conftest import POSTGRES_ONLY

pytestmark = POSTGRES_ONLY

SPACE_A = DeterministicEngine(model="del-A", dim=4).descriptor
SPACE_B = DeterministicEngine(model="del-B", dim=4).descriptor
SPACE_C = DeterministicEngine(model="del-C", dim=4).descriptor


def _put(db, *, descriptor, tenant, object_id, vector):
    ident = identity_for(descriptor, text=f"t-{object_id}", tenant_id=tenant, user_id="u-1")
    write_identity_row(
        db, object_kind="episodic", object_id=object_id, identity=ident, vector=vector
    )


def test_deletion_removes_all_versions_of_the_object_only(db, tenant):
    target = "obj-target"
    other = "obj-other"

    # The target coexists in three spaces; the other object shares two of them.
    _put(db, descriptor=SPACE_A, tenant=tenant, object_id=target, vector=[1, 0, 0, 0])
    _put(db, descriptor=SPACE_B, tenant=tenant, object_id=target, vector=[0, 1, 0, 0])
    _put(db, descriptor=SPACE_C, tenant=tenant, object_id=target, vector=[0, 0, 1, 0])
    _put(db, descriptor=SPACE_A, tenant=tenant, object_id=other, vector=[1, 0, 0, 0])
    _put(db, descriptor=SPACE_B, tenant=tenant, object_id=other, vector=[0, 1, 0, 0])
    db.commit()

    assert len(fetch_identity_rows(db, object_kind="episodic", object_id=target)) == 3

    removed = delete_all_versions(db, object_kind="episodic", object_id=target)
    db.commit()

    assert removed == 3
    # Every version of the target is gone, in every space.
    assert fetch_identity_rows(db, object_kind="episodic", object_id=target) == []
    for space in (SPACE_A, SPACE_B, SPACE_C):
        rows = [
            r
            for r in fetch_identity_rows(db, object_kind="episodic", object_id=target)
            if r.embedding_space_id == space.space_id
        ]
        assert rows == []

    # The other object is untouched in the spaces it occupied.
    assert count_in_space(db, embedding_space_id=SPACE_A.space_id, tenant_id=tenant) == 1
    assert count_in_space(db, embedding_space_id=SPACE_B.space_id, tenant_id=tenant) == 1
    assert count_in_space(db, embedding_space_id=SPACE_C.space_id, tenant_id=tenant) == 0
