"""Cognitive Ledger — versioned tamper-evident hash chain (write-side).

Simorgh V2, Cognitive Fabric primitive #1, write-side increment. Slice 1
(``app/brain/ledger.py``) proved *structural* integrity and documented, in
``test_content_mutation_is_not_structurally_detectable``, that it could not
detect an in-place content edit. This module closes that gap: every
``brain_trace_event`` row now carries a cryptographic hash that chains to its
predecessor, so mutation, deletion, insertion, reordering and cross-run
splicing are all *detectable* after the fact — and the write path computes the
chain as it appends, so the evidence is created atomically with the event, not
reconstructed during a read (a read-time hash would prove nothing about the
past).

Design (all bound into every event hash, so tampering with any of them shows):

* ``hash_version`` — lets the algorithm evolve without silent ambiguity.
* ``brain_run_id`` — an event moved to another run recomputes to a different
  hash *and* breaks that run's genesis link, so cross-run splicing is caught.
* ``step_index`` — reordering two events changes each one's position input.
* ``step`` + ``detail`` — the payload; an in-place edit changes the hash.
* ``prev_hash`` — the previous event's hash (or the run's genesis root for the
  first event), so deletion/insertion break the linkage.

``occurred_at`` is deliberately **not** hashed: it is a server-set timestamp
(``func.now()``) whose stored representation does not round-trip identically
across PostgreSQL and SQLite, and the row is UPDATE-blocked anyway, so binding
it would buy fragility for no real tamper coverage.

The **genesis root** is derived from the run id, so the first event of a run is
anchored to *that* run and cannot be re-parented to another.

Row-level immutability (a ``BEFORE UPDATE`` trigger on ``brain_trace_event``,
installed by migration 0098 and mirrored in ``create_all``) makes in-place
edits fail closed at the database; deletion is still physically possible
(teardown and retention need it) but is *detected* here by the broken chain.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from app.db.brain_models import BrainTraceEventRow
from app.db.database import SessionLocal

#: Bump only with a migration that can recompute or version-tag existing rows.
HASH_VERSION = 1

#: Domain separation so a Simorgh ledger hash can never collide with an
#: unrelated SHA-256 of the same bytes elsewhere in the system.
_DOMAIN = "simorgh-brain-ledger"


def genesis_root(brain_run_id: str, *, hash_version: int = HASH_VERSION) -> str:
    """The trusted chain root for a run, bound to the run id.

    The first event's ``prev_hash`` is this value. Because it embeds the run
    id, an event spliced in as the "first" event of another run cannot present
    a valid genesis link.
    """

    material = f"{_DOMAIN}|v{hash_version}|genesis|{brain_run_id}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _canonical_payload(
    *,
    brain_run_id: str,
    step_index: int,
    step: str,
    detail: object,
    prev_hash: str,
    hash_version: int,
) -> str:
    """Deterministic, key-sorted serialization of one event's hashed fields.

    ``default=str`` keeps any exotic ``detail`` value serializable rather than
    letting a hash silently fail.
    """

    return json.dumps(
        {
            "v": hash_version,
            "run": brain_run_id,
            "i": step_index,
            "step": step,
            "detail": detail,
            "prev": prev_hash,
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
        ensure_ascii=False,
    )


def event_hash(
    *,
    brain_run_id: str,
    step_index: int,
    step: str,
    detail: object,
    prev_hash: str,
    hash_version: int = HASH_VERSION,
) -> str:
    """The SHA-256 of an event's canonical payload. Pure and deterministic."""

    payload = _canonical_payload(
        brain_run_id=brain_run_id,
        step_index=step_index,
        step=step,
        detail=detail,
        prev_hash=prev_hash,
        hash_version=hash_version,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ChainVerification:
    """The result of recomputing a run's hash chain from its stored rows."""

    brain_run_id: str
    intact: bool
    event_count: int
    #: The ``step_index`` at which verification first failed, or ``None`` when
    #: the whole chain verifies.
    broken_at_index: int | None
    #: A machine-stable reason token when broken, else ``None``. One of:
    #: ``"missing_hash"``, ``"hash_mismatch"``, ``"prev_link_mismatch"``,
    #: ``"non_contiguous_index"``.
    reason: str | None


def verify_hash_chain_rows(brain_run_id: str, rows) -> ChainVerification:
    """Verify already-loaded rows inside the caller's database transaction."""

    events = [
        {
            "step_index": r.step_index,
            "step": r.step,
            "detail": dict(r.detail or {}),
            "event_hash": r.event_hash,
            "prev_hash": r.prev_hash,
            "hash_version": r.hash_version,
        }
        for r in rows
    ]
    expected_prev = genesis_root(brain_run_id)
    for position, ev in enumerate(events):
        if ev["step_index"] != position:
            return ChainVerification(brain_run_id, False, len(events), ev["step_index"], "non_contiguous_index")
        if not ev["event_hash"] or ev["prev_hash"] is None:
            return ChainVerification(brain_run_id, False, len(events), ev["step_index"], "missing_hash")
        if ev["prev_hash"] != expected_prev:
            return ChainVerification(brain_run_id, False, len(events), ev["step_index"], "prev_link_mismatch")
        recomputed = event_hash(
            brain_run_id=brain_run_id, step_index=ev["step_index"], step=ev["step"],
            detail=ev["detail"], prev_hash=ev["prev_hash"],
            hash_version=ev["hash_version"] or HASH_VERSION,
        )
        if recomputed != ev["event_hash"]:
            return ChainVerification(brain_run_id, False, len(events), ev["step_index"], "hash_mismatch")
        expected_prev = ev["event_hash"]
    return ChainVerification(brain_run_id, True, len(events), None, None)


def verify_hash_chain(brain_run_id: str, *, session_factory=SessionLocal) -> ChainVerification:
    """Recompute a run's chain from storage and report the first break.

    Read-only. Walks the run's events in ``step_index`` order, recomputes each
    hash from the stored fields, and checks (a) indices are contiguous from 0,
    (b) each ``prev_hash`` links to the genesis root (first) or the prior
    event's hash, and (c) the stored ``event_hash`` matches the recomputation.
    Any deviation — content edit, deletion, insertion, reordering, splice —
    surfaces as the first failing index.
    """

    with session_factory() as db:
        rows = (
            db.query(BrainTraceEventRow)
            .filter(BrainTraceEventRow.brain_run_id == brain_run_id)
            .order_by(BrainTraceEventRow.step_index.asc())
            .all()
        )
        return verify_hash_chain_rows(brain_run_id, rows)


__all__ = [
    "HASH_VERSION",
    "ChainVerification",
    "event_hash",
    "genesis_root",
    "verify_hash_chain",
    "verify_hash_chain_rows",
]
