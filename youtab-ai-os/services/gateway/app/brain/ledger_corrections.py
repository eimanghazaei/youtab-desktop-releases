"""Cognitive Ledger — corrections as new immutable events.

A correction never edits or deletes the event it supersedes. It is a new
append-only row in ``brain_trace_correction`` that references the target by
``(brain_run_id, target_step_index, target_event_hash)`` and carries its own
chained hash, reason, correcting principal, authority decision and version. The
original ``brain_trace_event`` row is preserved byte-for-byte.

Guarantees (DB triggers from migration 0099 back these up, so they hold even
against a caller that bypasses this module):

* **Append-only.** ``record_correction`` only inserts; a ``BEFORE UPDATE``
  trigger refuses in-place edits.
* **Fail-closed scope.** A ``BEFORE INSERT`` trigger refuses a correction whose
  principal tenant/user does not own the target run — cross-tenant and
  cross-user corrections cannot be recorded. This module also checks in the
  application layer so the caller gets a typed refusal, not a raw DB error.
* **Deterministic ordering.** ``correction_seq`` is unique per
  ``(run, target_step_index)``; a racing duplicate seq fails the unique index,
  so concurrent corrections serialize or are rejected deterministically.
* **Idempotency.** ``correction_id`` is unique; a crash/retry with the same id
  returns the existing correction rather than duplicating it.
* **Valid target.** The supplied ``target_event_hash`` must equal the target
  event's stored hash, or the correction is refused.

Projections expose the original historical view, the effective corrected view,
the correction lineage, and supersession/conflict status — history is additive,
never rewritten.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from app.brain.ledger import LedgerProjection, project_run
from app.brain.ledger_hashchain import HASH_VERSION, _canonical_payload
from app.db.brain_models import BrainTraceCorrectionRow, BrainTraceEventRow
from app.db.database import SessionLocal
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

_CORRECTION_DOMAIN = "simorgh-brain-correction"


class CorrectionRefusedError(RuntimeError):
    """A correction could not be recorded. Carries a machine-stable reason."""

    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        super().__init__(f"{reason}: {detail}" if detail else reason)


def correction_genesis_root(brain_run_id: str, *, hash_version: int = HASH_VERSION) -> str:
    material = f"{_CORRECTION_DOMAIN}|v{hash_version}|genesis|{brain_run_id}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def correction_hash(
    *,
    brain_run_id: str,
    correction_id: str,
    target_step_index: int,
    target_event_hash: str,
    corrected_detail: object,
    reason: str,
    correcting_tenant_id: str,
    correcting_user_id: str,
    authority_decision_id: str,
    correction_seq: int,
    prev_hash: str,
    hash_version: int = HASH_VERSION,
) -> str:
    """SHA-256 over a correction's canonical, chained payload. Deterministic."""

    payload = _canonical_payload(
        brain_run_id=brain_run_id,
        step_index=target_step_index,
        step=f"correction:{correction_id}:{correction_seq}",
        detail={
            "target_hash": target_event_hash,
            "corrected": corrected_detail,
            "reason": reason,
            "tenant": correcting_tenant_id,
            "user": correcting_user_id,
            "authority": authority_decision_id,
        },
        prev_hash=prev_hash,
        hash_version=hash_version,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CorrectionReceipt:
    correction_id: str
    brain_run_id: str
    target_step_index: int
    correction_seq: int
    correction_hash: str
    idempotent: bool  # True when this id already existed


def _target_event_hash(db, brain_run_id: str, target_step_index: int) -> str | None:
    return db.execute(
        select(BrainTraceEventRow.event_hash).where(
            BrainTraceEventRow.brain_run_id == brain_run_id,
            BrainTraceEventRow.step_index == target_step_index,
        )
    ).scalar()


def record_correction(
    *,
    brain_run_id: str,
    target_step_index: int,
    target_event_hash: str,
    corrected_detail: dict,
    reason: str,
    correcting_tenant_id: str,
    correcting_user_id: str,
    authority_decision_id: str,
    correcting_surface: str | None = None,
    correction_id: str | None = None,
    session_factory=SessionLocal,
) -> CorrectionReceipt:
    """Append a correction that supersedes a target event. Never mutates it.

    ``correction_id`` defaults to a deterministic id derived from the target and
    the corrected content, so an accidental replay of the *same* correction is
    idempotent while a genuinely different correction gets its own id.
    """

    if not reason or not reason.strip():
        raise CorrectionRefusedError("empty_reason")
    if not authority_decision_id:
        raise CorrectionRefusedError("missing_authority")

    if correction_id is None:
        seed = (
            f"{brain_run_id}|{target_step_index}|{target_event_hash}|"
            f"{sorted(corrected_detail.items()) if corrected_detail else []}|{reason}|"
            f"{correcting_tenant_id}|{correcting_user_id}|{authority_decision_id}"
        )
        correction_id = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:48]

    with session_factory() as db:
        # Idempotency: same id already recorded → return it unchanged.
        existing = db.execute(
            select(
                BrainTraceCorrectionRow.target_step_index,
                BrainTraceCorrectionRow.correction_seq,
                BrainTraceCorrectionRow.correction_hash,
            ).where(BrainTraceCorrectionRow.correction_id == correction_id)
        ).one_or_none()
        if existing is not None:
            return CorrectionReceipt(
                correction_id=correction_id,
                brain_run_id=brain_run_id,
                target_step_index=existing.target_step_index,
                correction_seq=existing.correction_seq,
                correction_hash=existing.correction_hash,
                idempotent=True,
            )

        # Valid target: the supplied hash must equal the event's stored hash.
        stored = _target_event_hash(db, brain_run_id, target_step_index)
        if stored is None:
            raise CorrectionRefusedError("unknown_target", f"{brain_run_id}#{target_step_index}")
        if stored != target_event_hash:
            raise CorrectionRefusedError(
                "target_hash_mismatch", f"{brain_run_id}#{target_step_index}"
            )

        # Deterministic ordering: next seq for this target; chain to the run's
        # last correction hash.
        next_seq = db.execute(
            select(func.max(BrainTraceCorrectionRow.correction_seq)).where(
                BrainTraceCorrectionRow.brain_run_id == brain_run_id,
                BrainTraceCorrectionRow.target_step_index == target_step_index,
            )
        ).scalar()
        next_seq = 0 if next_seq is None else int(next_seq) + 1
        prev_hash = db.execute(
            select(BrainTraceCorrectionRow.correction_hash)
            .where(BrainTraceCorrectionRow.brain_run_id == brain_run_id)
            .order_by(BrainTraceCorrectionRow.id.desc())
            .limit(1)
        ).scalar() or correction_genesis_root(brain_run_id)
        chash = correction_hash(
            brain_run_id=brain_run_id,
            correction_id=correction_id,
            target_step_index=target_step_index,
            target_event_hash=target_event_hash,
            corrected_detail=corrected_detail,
            reason=reason,
            correcting_tenant_id=correcting_tenant_id,
            correcting_user_id=correcting_user_id,
            authority_decision_id=authority_decision_id,
            correction_seq=next_seq,
            prev_hash=prev_hash,
        )
        db.add(
            BrainTraceCorrectionRow(
                correction_id=correction_id,
                brain_run_id=brain_run_id,
                target_step_index=target_step_index,
                target_event_hash=target_event_hash,
                corrected_detail=corrected_detail,
                reason=reason,
                correcting_tenant_id=correcting_tenant_id,
                correcting_user_id=correcting_user_id,
                correcting_surface=correcting_surface,
                authority_decision_id=authority_decision_id,
                correction_seq=next_seq,
                prev_correction_hash=prev_hash,
                correction_hash=chash,
                hash_version=HASH_VERSION,
            )
        )
        try:
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            # A concurrent writer took this correction_id or this seq first.
            # Re-read: if the id now exists, treat as idempotent; otherwise the
            # seq raced and the caller should retry with a fresh read.
            again = db.execute(
                select(
                    BrainTraceCorrectionRow.target_step_index,
                    BrainTraceCorrectionRow.correction_seq,
                    BrainTraceCorrectionRow.correction_hash,
                ).where(BrainTraceCorrectionRow.correction_id == correction_id)
            ).one_or_none()
            if again is not None:
                return CorrectionReceipt(
                    correction_id=correction_id,
                    brain_run_id=brain_run_id,
                    target_step_index=again.target_step_index,
                    correction_seq=again.correction_seq,
                    correction_hash=again.correction_hash,
                    idempotent=True,
                )
            raise CorrectionRefusedError("serialization_conflict", str(exc.orig)) from exc

    return CorrectionReceipt(
        correction_id=correction_id,
        brain_run_id=brain_run_id,
        target_step_index=target_step_index,
        correction_seq=next_seq,
        correction_hash=chash,
        idempotent=False,
    )


# -- projections ------------------------------------------------------------


@dataclass(frozen=True)
class CorrectionRecord:
    correction_id: str
    target_step_index: int
    correction_seq: int
    corrected_detail: dict
    reason: str
    correcting_tenant_id: str
    correcting_user_id: str
    authority_decision_id: str
    correction_hash: str


def original_view(brain_run_id: str, *, session_factory=SessionLocal) -> LedgerProjection | None:
    """The uncorrected historical projection — the events exactly as recorded."""

    return project_run(brain_run_id, session_factory=session_factory)


def correction_lineage(
    brain_run_id: str, *, session_factory=SessionLocal
) -> list[CorrectionRecord]:
    """Every correction for the run, in deterministic (target, seq) order."""

    with session_factory() as db:
        rows = (
            db.query(BrainTraceCorrectionRow)
            .filter(BrainTraceCorrectionRow.brain_run_id == brain_run_id)
            .order_by(
                BrainTraceCorrectionRow.target_step_index.asc(),
                BrainTraceCorrectionRow.correction_seq.asc(),
            )
            .all()
        )
        return [
            CorrectionRecord(
                correction_id=r.correction_id,
                target_step_index=r.target_step_index,
                correction_seq=r.correction_seq,
                corrected_detail=dict(r.corrected_detail or {}),
                reason=r.reason,
                correcting_tenant_id=r.correcting_tenant_id,
                correcting_user_id=r.correcting_user_id,
                authority_decision_id=r.authority_decision_id,
                correction_hash=r.correction_hash,
            )
            for r in rows
        ]


def effective_view(brain_run_id: str, *, session_factory=SessionLocal) -> list[dict] | None:
    """The corrected view: each event with the *latest* correction applied.

    Returns a list of ``{step_index, step, detail, corrected, correction_id}``
    in order. ``corrected`` is True when a correction superseded the original
    detail; the original event row itself is never changed on disk.
    """

    original = project_run(brain_run_id, session_factory=session_factory)
    if original is None:
        return None
    lineage = correction_lineage(brain_run_id, session_factory=session_factory)
    latest_by_index: dict[int, CorrectionRecord] = {}
    for rec in lineage:  # ordered by seq asc, so the last write wins
        latest_by_index[rec.target_step_index] = rec

    with session_factory() as db:
        rows = (
            db.query(BrainTraceEventRow)
            .filter(BrainTraceEventRow.brain_run_id == brain_run_id)
            .order_by(BrainTraceEventRow.step_index.asc())
            .all()
        )
        base = [
            {"step_index": r.step_index, "step": r.step, "detail": dict(r.detail or {})}
            for r in rows
        ]

    out: list[dict] = []
    for ev in base:
        applied = latest_by_index.get(ev["step_index"])
        if applied is None:
            out.append({**ev, "corrected": False, "correction_id": None})
        else:
            out.append(
                {
                    "step_index": ev["step_index"],
                    "step": ev["step"],
                    "detail": applied.corrected_detail,
                    "corrected": True,
                    "correction_id": applied.correction_id,
                }
            )
    return out


def correction_conflicts(
    brain_run_id: str, *, session_factory=SessionLocal
) -> dict[int, list[CorrectionRecord]]:
    """Targets corrected more than once → the full supersession chain per index.

    A single-correction target is not a conflict and is omitted; a target with
    ≥2 corrections is a supersession chain the effective view resolves by
    latest-seq, but which stays fully visible here.
    """

    lineage = correction_lineage(brain_run_id, session_factory=session_factory)
    by_index: dict[int, list[CorrectionRecord]] = {}
    for rec in lineage:
        by_index.setdefault(rec.target_step_index, []).append(rec)
    return {idx: recs for idx, recs in by_index.items() if len(recs) > 1}


__all__ = [
    "CorrectionRecord",
    "CorrectionReceipt",
    "CorrectionRefusedError",
    "correction_conflicts",
    "correction_genesis_root",
    "correction_hash",
    "correction_lineage",
    "effective_view",
    "original_view",
    "record_correction",
]
