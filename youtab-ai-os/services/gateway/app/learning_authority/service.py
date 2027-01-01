"""Transactional append-only runtime authority; no execution or synthetic receipts."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from .contracts import (
    AdoptionRequest,
    BindingKey,
    CandidateRegistration,
    EligibilityRequest,
    EvaluationDecision,
    EvaluationVerdict,
    EvidenceRegistration,
    RevokeRequest,
    RollbackRequest,
    semantic_digest,
)
from .policy import EvidenceResolver, LearningPolicy, RightsResolver, require_current_rights

_EVENT_HASH_FIELDS = (
    "event_id",
    "tenant_id",
    "product_id",
    "learning_plane",
    "binding_key",
    "sequence",
    "event_kind",
    "candidate_id",
    "eligibility_id",
    "previous_event_id",
    "rollback_target_event_id",
    "authority_snapshot_digest",
    "policy_epoch",
    "effect_digest",
    "idempotency_key",
    "previous_hash",
    "reason",
)


def adoption_event_hash(payload: dict[str, Any]) -> str:
    """Hash the exact persisted authority payload using a PostgreSQL-reproducible encoding."""
    material = "\x1f".join(
        "<null>" if payload[name] is None else str(payload[name]) for name in _EVENT_HASH_FIELDS
    )
    return hashlib.sha256(material.encode()).hexdigest()


@dataclass(frozen=True)
class LearningAuthorityModels:
    candidate: type[Any]
    evidence: type[Any]
    evaluation: type[Any]
    eligibility: type[Any]
    stream: type[Any]
    adoption_event: type[Any]


class LearningAuthorityError(RuntimeError):
    pass


class LearningAuthorityService:
    """Own state transitions inside the caller-owned SQLAlchemy transaction."""

    def __init__(
        self,
        session: Session,
        models: LearningAuthorityModels,
        *,
        rights_resolver: RightsResolver,
        evidence_resolver: EvidenceResolver,
    ) -> None:
        self.session = session
        self.models = models
        self.rights_resolver = rights_resolver
        self.evidence_resolver = evidence_resolver

    def register_candidate(self, r: CandidateRegistration) -> Any:
        values = r.model_dump(exclude={"metadata"}) | {
            "metadata_json": r.metadata,
            "initial_state": "quarantined",
        }
        old = self.session.get(self.models.candidate, r.candidate_id)
        if old is not None:
            self._same(old, values, "candidate_id_conflict")
            return old
        row = self.models.candidate(**values)
        self.session.add(row)
        self.session.flush()
        return row

    def record_evidence(self, r: EvidenceRegistration) -> Any:
        self._candidate(r.tenant_id, r.candidate_id)
        values = r.model_dump()
        old = self.session.get(self.models.evidence, r.evidence_id)
        if old is not None:
            self._same(old, values, "evidence_id_conflict")
            return old
        row = self.models.evidence(**values)
        self.session.add(row)
        self.session.flush()
        return row

    def record_evaluation(self, r: EvaluationDecision, p: LearningPolicy) -> Any:
        candidate = self._candidate(r.tenant_id, r.candidate_id)
        self._rights(candidate)
        if r.producer_principal_id != candidate.producer_principal_id:
            raise LearningAuthorityError("evaluation_producer_identity_mismatch")
        rows = (
            self.session.query(self.models.evidence)
            .filter(self.models.evidence.evidence_id.in_([x.evidence_id for x in r.evidence]))
            .all()
        )
        by_id = {x.evidence_id: x for x in rows}
        if set(by_id) != {x.evidence_id for x in r.evidence}:
            raise LearningAuthorityError("evaluation_evidence_unresolvable")
        now = datetime.now(UTC)
        for ref in r.evidence:
            row = by_id[ref.evidence_id]
            if (row.tenant_id, row.candidate_id) != (r.tenant_id, r.candidate_id):
                raise LearningAuthorityError("evaluation_evidence_scope_mismatch")
            if (row.evidence_digest, row.source_digest, row.source_ref, row.issuer_id) != (
                ref.evidence_digest,
                ref.source_digest,
                ref.source_ref,
                ref.issuer_id,
            ):
                raise LearningAuthorityError("evaluation_evidence_identity_mismatch")
            if row.valid_until is not None and row.valid_until <= now:
                raise LearningAuthorityError("evaluation_evidence_expired")
            if row.observed_at > now:
                raise LearningAuthorityError("evaluation_evidence_observed_in_future")
        if r.verdict is EvaluationVerdict.PASS:
            self._require_pass_evidence(by_id.values(), p)
        authoritative_evidence = [
            {
                "evidence_id": row.evidence_id,
                "evidence_type": row.evidence_type,
                "epistemic_class": row.epistemic_class,
                "evidence_digest": row.evidence_digest,
                "source_ref": row.source_ref,
                "source_digest": row.source_digest,
                "issuer_id": row.issuer_id,
                "obligations": sorted(row.detail.get("obligations", [])),
            }
            for row in sorted(by_id.values(), key=lambda item: item.evidence_id)
        ]
        digest = semantic_digest(
            {"decision": r.model_dump(mode="json"), "evidence": authoritative_evidence}
        )
        old = self.session.get(self.models.evaluation, r.evaluation_id)
        if old is not None:
            self._same(
                old,
                {
                    "tenant_id": r.tenant_id,
                    "candidate_id": r.candidate_id,
                    "evaluation_bundle_digest": digest,
                    "policy_epoch": p.policy_epoch,
                    "obligation_set_digest": p.obligation_set_digest,
                },
                "evaluation_id_conflict",
            )
            return old
        independent = r.evaluator_id != candidate.producer_principal_id
        if r.verdict is EvaluationVerdict.PASS and not independent:
            raise LearningAuthorityError("independent_verifier_required_for_pass")
        row = self.models.evaluation(
            evaluation_id=r.evaluation_id,
            tenant_id=r.tenant_id,
            candidate_id=r.candidate_id,
            artifact_digest=candidate.artifact_digest,
            evaluation_bundle_digest=digest,
            obligation_set_digest=p.obligation_set_digest,
            verdict=r.verdict.db_value,
            evaluator_type=r.evaluator_type,
            evaluator_id=r.evaluator_id,
            producer_principal_id=candidate.producer_principal_id,
            independent=independent,
            policy_epoch=p.policy_epoch,
            engine_identity=r.engine_identity,
            receipt_refs=[x.evidence_id for x in r.evidence],
            evaluated_at=r.evaluated_at,
        )
        self.session.add(row)
        self.session.flush()
        return row

    def _require_pass_evidence(self, rows: Any, policy: LearningPolicy) -> None:
        evidence_rows = tuple(rows)
        now = datetime.now(UTC)
        for rule in policy.obligation_evidence_rules:
            candidates = (
                row
                for row in evidence_rows
                if row.evidence_type in rule.evidence_types
                and row.epistemic_class in rule.epistemic_classes
                and row.issuer_type in rule.issuer_types
                and row.valid_until is not None
                and row.valid_until > now
                and row.observed_at <= now
                and any(row.source_ref.startswith(prefix) for prefix in rule.source_prefixes)
            )
            if not any(self.evidence_resolver(row, rule.obligation_id) for row in candidates):
                raise LearningAuthorityError(
                    f"pass_evidence_obligation_unverified:{rule.obligation_id}"
                )

    def issue_eligibility(self, r: EligibilityRequest, p: LearningPolicy) -> Any:
        candidate = self._candidate(r.tenant_id, r.candidate_id)
        # An idempotent replay may recover the historical receipt, but it must
        # not report that receipt as currently eligible after any contribution
        # right has been withdrawn, expired, or superseded.
        self._rights(candidate)
        old = self.session.get(self.models.eligibility, r.eligibility_id)
        if old is not None:
            self._same(
                old,
                r.model_dump() | {"policy_epoch": p.policy_epoch},
                "eligibility_id_conflict",
            )
            return old
        evaluation = self.session.get(self.models.evaluation, r.evaluation_id)
        if evaluation is None or (evaluation.tenant_id, evaluation.candidate_id) != (
            r.tenant_id,
            r.candidate_id,
        ):
            raise LearningAuthorityError("evaluation_candidate_mismatch")
        if evaluation.artifact_digest != candidate.artifact_digest:
            raise LearningAuthorityError("evaluated_artifact_digest_mismatch")
        if evaluation.verdict != "pass" or not evaluation.independent:
            raise LearningAuthorityError("evaluation_not_independent_pass")
        if (evaluation.policy_epoch, evaluation.obligation_set_digest) != (
            p.policy_epoch,
            p.obligation_set_digest,
        ):
            raise LearningAuthorityError("evaluation_policy_or_obligations_stale")
        if r.valid_until is not None and r.valid_until <= r.valid_from:
            raise LearningAuthorityError("eligibility_validity_invalid")
        row = self.models.eligibility(**r.model_dump(), policy_epoch=p.policy_epoch)
        self.session.add(row)
        self.session.flush()
        return row

    def adopt(self, r: AdoptionRequest, p: LearningPolicy) -> Any:
        effect = self._effect(r, p)
        stream = self._locked_stream(r.binding)
        candidate = self._candidate(r.binding.tenant_id, r.candidate_id)
        self._candidate_scope(candidate, r.binding)
        # A replay remains durable history, but the adoption mutation endpoint
        # must not return an old adoption as successful current authority after
        # any source contribution has lost its rights.
        self._rights(candidate)
        replay = self._replay(r.binding, r.idempotency_key)
        if replay is not None:
            self._effect_same(replay, effect)
            return replay
        eligibility = self._eligibility(r.binding.tenant_id, r.eligibility_id)
        self._eligible(eligibility, candidate, p)
        if stream.generation != r.expected_generation:
            raise LearningAuthorityError("adoption_generation_conflict")
        return self._append(
            stream,
            r,
            p,
            "adopt" if stream.generation == 0 else "supersede",
            candidate.candidate_id,
            eligibility.eligibility_id,
            None,
            effect,
        )

    def rollback(self, r: RollbackRequest, p: LearningPolicy) -> Any:
        effect = self._effect(r, p)
        stream = self._locked_stream(r.binding)
        replay = self._replay(r.binding, r.idempotency_key)
        if replay is not None:
            self._effect_same(replay, effect)
            return replay
        if stream.generation != r.expected_generation:
            raise LearningAuthorityError("rollback_generation_conflict")
        target = self.session.get(self.models.adoption_event, r.exact_target_event_id)
        if (
            target is None
            or not self._event_scope(target, r.binding)
            or target.event_kind not in {"adopt", "supersede", "rollback"}
        ):
            raise LearningAuthorityError("exact_rollback_target_not_found")
        if not self._ancestor(stream.current_event_id, target.event_id):
            raise LearningAuthorityError("rollback_target_not_in_current_history")
        candidate = self._candidate(r.binding.tenant_id, target.candidate_id)
        self._candidate_scope(candidate, r.binding)
        self._rights(candidate)
        # Rollback restores an exact previously admitted artifact. Requiring the
        # historical eligibility receipt to retain its old time window or policy
        # epoch would make recovery impossible after either naturally advances.
        # Current rights and current rollback authority are still mandatory.
        eligibility = self._eligibility(r.binding.tenant_id, target.eligibility_id)
        if eligibility.candidate_id != candidate.candidate_id:
            raise LearningAuthorityError("rollback_eligibility_candidate_mismatch")
        return self._append(
            stream,
            r,
            p,
            "rollback",
            candidate.candidate_id,
            eligibility.eligibility_id,
            target.event_id,
            effect,
        )

    def revoke(self, r: RevokeRequest, p: LearningPolicy) -> Any:
        effect = self._effect(r, p)
        stream = self._locked_stream(r.binding)
        replay = self._replay(r.binding, r.idempotency_key)
        if replay is not None:
            self._effect_same(replay, effect)
            return replay
        if stream.generation != r.expected_generation:
            raise LearningAuthorityError("revoke_generation_conflict")
        return self._append(stream, r, p, "revoke", None, None, None, effect)

    def resolve_binding(self, key: BindingKey) -> Any:
        stream = self._stream_query(key).one_or_none()
        if stream is None or stream.lifecycle_state != "active":
            raise LearningAuthorityError("active_learning_binding_not_found")
        event = self.session.get(self.models.adoption_event, stream.current_event_id)
        if event is None or event.candidate_id != stream.current_candidate_id:
            raise LearningAuthorityError("learning_binding_event_unresolvable")
        candidate = self._candidate(key.tenant_id, stream.current_candidate_id)
        self._candidate_scope(candidate, key)
        self._rights(candidate)
        return event

    def _append(
        self,
        stream: Any,
        r: Any,
        p: LearningPolicy,
        kind: str,
        candidate_id: str | None,
        eligibility_id: str | None,
        target: str | None,
        effect: str,
    ) -> Any:
        previous = (
            None
            if stream.current_event_id is None
            else self.session.get(self.models.adoption_event, stream.current_event_id)
        )
        previous_hash = None if previous is None else previous.event_hash
        sequence = stream.generation + 1
        payload = {
            "event_id": r.event_id,
            "tenant_id": r.binding.tenant_id,
            "product_id": r.binding.product_id,
            "learning_plane": r.binding.learning_plane,
            "binding_key": r.binding.binding_key,
            "sequence": sequence,
            "event_kind": kind,
            "candidate_id": candidate_id,
            "eligibility_id": eligibility_id,
            "previous_event_id": stream.current_event_id,
            "rollback_target_event_id": target,
            "authority_snapshot_digest": r.authority_snapshot_digest,
            "policy_epoch": p.policy_epoch,
            "effect_digest": effect,
            "idempotency_key": r.idempotency_key,
            "previous_hash": previous_hash,
            "reason": r.reason,
        }
        event = self.models.adoption_event(
            **payload,
            actor_user_id=r.actor_user_id,
            actor_agent_id=r.actor_agent_id,
            event_hash=adoption_event_hash(payload),
        )
        self.session.add(event)
        # The database trigger independently verifies that a stream points to
        # an already persisted exact event. Make the ordering explicit instead
        # of relying on SQLAlchemy's dependency inference across the deliberate
        # stream/event foreign-key cycle.
        self.session.flush()
        stream.generation = sequence
        stream.current_event_id = r.event_id
        stream.current_candidate_id = candidate_id
        stream.lifecycle_state = "revoked" if kind == "revoke" else "active"
        stream.updated_at = datetime.now(UTC)
        self.session.flush()
        return event

    def _locked_stream(self, key: BindingKey) -> Any:
        # Serialize on the logical stream before the first-row insert. A row
        # lock cannot protect a row that does not exist, and without this lock
        # two first adopters race into a uniqueness error instead of the
        # canonical generation/idempotency decision.
        self.session.execute(
            text("SELECT pg_advisory_xact_lock(hashtextextended(:stream_identity, 0))"),
            {"stream_identity": semantic_digest(key.model_dump(mode="json"))},
        )
        row = self._stream_query(key).with_for_update().one_or_none()
        if row is None:
            self.session.add(
                self.models.stream(**key.model_dump(), generation=0, lifecycle_state="empty")
            )
            self.session.flush()
            row = self._stream_query(key).with_for_update().one()
        return row

    def _stream_query(self, key: BindingKey) -> Any:
        return self.session.query(self.models.stream).filter_by(**key.model_dump())

    def _candidate(self, tenant: str, cid: str) -> Any:
        row = self.session.get(self.models.candidate, cid)
        if row is None or row.tenant_id != tenant:
            raise LearningAuthorityError("learning_candidate_not_found")
        return row

    def _eligibility(self, tenant: str, eid: str) -> Any:
        row = self.session.get(self.models.eligibility, eid)
        if row is None or row.tenant_id != tenant:
            raise LearningAuthorityError("learning_eligibility_not_found")
        return row

    def _eligible(self, row: Any, candidate: Any, p: LearningPolicy) -> None:
        # ``adopt`` establishes current rights before both replay and this
        # receipt check, so one operation acquires the contribution fence once.
        # Re-resolve the evaluation and its signed evidence here: a verifier DB
        # credential can insert rows, but a fabricated PASS/eligibility pair
        # must not become adoption authority without the independently signed
        # obligation evidence that justified it.
        now = datetime.now(UTC)
        if row.candidate_id != candidate.candidate_id or row.policy_epoch != p.policy_epoch:
            raise LearningAuthorityError("eligibility_candidate_or_policy_mismatch")
        if row.valid_from > now or (row.valid_until is not None and row.valid_until <= now):
            raise LearningAuthorityError("eligibility_not_current")
        evaluation = self.session.get(self.models.evaluation, row.evaluation_id)
        if (
            evaluation is None
            or (evaluation.tenant_id, evaluation.candidate_id)
            != (candidate.tenant_id, candidate.candidate_id)
            or evaluation.artifact_digest != candidate.artifact_digest
            or evaluation.verdict != "pass"
            or not evaluation.independent
            or (evaluation.policy_epoch, evaluation.obligation_set_digest)
            != (p.policy_epoch, p.obligation_set_digest)
        ):
            raise LearningAuthorityError("adoption_evaluation_unverified")
        receipt_ids = tuple(evaluation.receipt_refs or ())
        if not receipt_ids or len(receipt_ids) != len(set(receipt_ids)):
            raise LearningAuthorityError("adoption_evaluation_evidence_unresolvable")
        evidence_rows = (
            self.session.query(self.models.evidence)
            .filter(self.models.evidence.evidence_id.in_(receipt_ids))
            .all()
        )
        if {item.evidence_id for item in evidence_rows} != set(receipt_ids):
            raise LearningAuthorityError("adoption_evaluation_evidence_unresolvable")
        if any(
            (item.tenant_id, item.candidate_id) != (candidate.tenant_id, candidate.candidate_id)
            for item in evidence_rows
        ):
            raise LearningAuthorityError("adoption_evaluation_evidence_scope_mismatch")
        self._require_pass_evidence(evidence_rows, p)

    def _rights(self, candidate: Any) -> None:
        require_current_rights(self.rights_resolver, candidate.tenant_id, candidate.candidate_id)

    @staticmethod
    def _candidate_scope(c: Any, k: BindingKey) -> None:
        if (c.tenant_id, c.product_id, c.learning_plane) != (
            k.tenant_id,
            k.product_id,
            k.learning_plane,
        ):
            raise LearningAuthorityError("candidate_binding_scope_mismatch")

    def _replay(self, k: BindingKey, key: str) -> Any:
        return (
            self.session.query(self.models.adoption_event)
            .filter_by(**k.model_dump(), idempotency_key=key)
            .one_or_none()
        )

    def _ancestor(self, current: str | None, target: str) -> bool:
        seen = set()
        while current is not None:
            if current == target:
                return True
            if current in seen:
                raise LearningAuthorityError("learning_event_chain_cycle")
            seen.add(current)
            event = self.session.get(self.models.adoption_event, current)
            if event is None:
                raise LearningAuthorityError("learning_event_chain_incomplete")
            current = event.previous_event_id
        return False

    @staticmethod
    def _event_scope(e: Any, k: BindingKey) -> bool:
        return (e.tenant_id, e.product_id, e.learning_plane, e.binding_key) == (
            k.tenant_id,
            k.product_id,
            k.learning_plane,
            k.binding_key,
        )

    @staticmethod
    def _same(row: Any, values: dict[str, object], error: str) -> None:
        if any(getattr(row, k) != v for k, v in values.items()):
            raise LearningAuthorityError(error)

    @staticmethod
    def _effect_same(row: Any, effect: str) -> None:
        if row.effect_digest != effect:
            raise LearningAuthorityError("idempotency_payload_conflict")

    @staticmethod
    def _effect(r: Any, p: LearningPolicy) -> str:
        return semantic_digest(r.model_dump(mode="json") | {"policy_epoch": p.policy_epoch})
