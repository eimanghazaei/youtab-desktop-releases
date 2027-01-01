"""Fail-closed evidence, provenance, and gate-verdict contracts for WP-G-01.

The contract layer never performs work and never turns a missing observation
into a pass.  Its only job is to make evidence addressable, deterministic, and
cryptographically self-verifying so later runtime work cannot claim a Gate by
omitting failed or blocked obligations.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

SHA256_PATTERN = r"^[0-9a-f]{64}$"
SHA40_PATTERN = r"^[0-9a-f]{40}$"
IDENTIFIER_PATTERN = r"^[A-Z0-9][A-Z0-9._:/-]{2,127}$"


def canonical_json_bytes(value: object) -> bytes:
    """Serialize a governed value without whitespace or key-order entropy."""

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_json(value: object) -> str:
    """Return the SHA-256 of the canonical JSON representation of ``value``."""

    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


class VerdictStatus(StrEnum):
    """Truth states permitted for obligation and Gate evidence."""

    PASS = "PASS"  # noqa: S105 - verdict label, never an authentication secret
    FAIL = "FAIL"
    BLOCKED = "BLOCKED"
    NOT_EVALUATED = "NOT_EVALUATED"


class EvidenceKind(StrEnum):
    """Evidence classes that can support a governed result."""

    STATIC_AUDIT = "STATIC_AUDIT"
    TEST_RUN = "TEST_RUN"
    SMOKE_RUN = "SMOKE_RUN"
    ARTIFACT = "ARTIFACT"
    HUMAN_APPROVAL = "HUMAN_APPROVAL"
    RUNTIME_OBSERVATION = "RUNTIME_OBSERVATION"


class EvidenceRef(BaseModel):
    """Content-addressed evidence tied to one exact source baseline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    evidence_id: str = Field(pattern=IDENTIFIER_PATTERN)
    kind: EvidenceKind
    subject: str = Field(min_length=3, max_length=256)
    sha256: str = Field(pattern=SHA256_PATTERN)
    source_uri: str = Field(min_length=3, max_length=512)
    producer: str = Field(min_length=3, max_length=128)
    baseline_sha: str = Field(pattern=SHA40_PATTERN)


class ObligationResult(BaseModel):
    """One conformance result with evidence or explicit blocking facts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    obligation_id: str = Field(pattern=IDENTIFIER_PATTERN)
    test_name: str = Field(pattern=r"^test_[a-z0-9_]{3,160}$")
    status: VerdictStatus
    evidence: tuple[EvidenceRef, ...] = ()
    blockers: tuple[str, ...] = ()
    detail: str = Field(min_length=3, max_length=1024)

    @model_validator(mode="after")
    def enforce_truth_requirements(self) -> Self:
        """Reject passes without evidence and blocks without a cause."""

        evidence_ids = tuple(item.evidence_id for item in self.evidence)
        if evidence_ids != tuple(sorted(evidence_ids)):
            raise ValueError("evidence references must be ordered by evidence_id")
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("evidence references must be unique")
        if self.blockers != tuple(sorted(set(self.blockers))):
            raise ValueError("blockers must be unique and lexically ordered")
        if self.status is VerdictStatus.PASS and not self.evidence:
            raise ValueError("PASS requires at least one content-addressed evidence reference")
        if self.status is VerdictStatus.BLOCKED and not self.blockers:
            raise ValueError("BLOCKED requires at least one explicit blocker")
        if self.status is VerdictStatus.FAIL and not (self.evidence or self.blockers):
            raise ValueError("FAIL requires evidence or a concrete failure fact")
        if self.status is VerdictStatus.NOT_EVALUATED:
            if self.evidence:
                raise ValueError("NOT_EVALUATED cannot carry result evidence")
            if not self.blockers:
                raise ValueError("NOT_EVALUATED requires an explicit reason")
        return self


class GateVerdict(BaseModel):
    """Deterministic Gate state derived from an exact required-obligation set."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    gate_id: str = Field(pattern=IDENTIFIER_PATTERN)
    status: VerdictStatus
    required_obligation_ids: tuple[str, ...] = Field(min_length=1)
    observed_obligation_ids: tuple[str, ...]
    evidence_sha256: str = Field(pattern=SHA256_PATTERN)
    blockers: tuple[str, ...] = ()

    @model_validator(mode="after")
    def enforce_verdict_shape(self) -> Self:
        """Require stable unique sets; bundle validation proves derived truth."""

        if len(set(self.required_obligation_ids)) != len(self.required_obligation_ids):
            raise ValueError("required obligation IDs must be unique")
        if len(set(self.observed_obligation_ids)) != len(self.observed_obligation_ids):
            raise ValueError("observed obligation IDs must be unique")
        if self.blockers != tuple(sorted(set(self.blockers))):
            raise ValueError("Gate blockers must be unique and lexically ordered")
        return self

    @classmethod
    def evaluate(
        cls,
        *,
        gate_id: str,
        required_obligation_ids: tuple[str, ...],
        results: tuple[ObligationResult, ...],
    ) -> Self:
        """Compute a Gate without allowing absence to collapse into success."""

        if not required_obligation_ids:
            raise ValueError("a Gate requires at least one obligation")
        if len(set(required_obligation_ids)) != len(required_obligation_ids):
            raise ValueError("required obligation IDs must be unique")
        by_id = {result.obligation_id: result for result in results}
        if len(by_id) != len(results):
            raise ValueError("result obligation IDs must be unique")
        missing = tuple(item for item in required_obligation_ids if item not in by_id)
        selected = tuple(by_id[item] for item in required_obligation_ids if item in by_id)
        failed = tuple(item.obligation_id for item in selected if item.status is VerdictStatus.FAIL)
        blocked = tuple(
            item.obligation_id
            for item in selected
            if item.status in {VerdictStatus.BLOCKED, VerdictStatus.NOT_EVALUATED}
        )
        if failed:
            status = VerdictStatus.FAIL
        elif missing or blocked:
            status = VerdictStatus.BLOCKED
        else:
            status = VerdictStatus.PASS
        blockers = tuple(
            sorted(
                [
                    *(f"missing:{item}" for item in missing),
                    *(f"unclosed:{item}" for item in blocked),
                ]
            )
        )
        evidence_payload = {
            "gate_id": gate_id,
            "required_obligation_ids": required_obligation_ids,
            "results": [item.model_dump(mode="json") for item in selected],
        }
        return cls(
            gate_id=gate_id,
            status=status,
            required_obligation_ids=required_obligation_ids,
            observed_obligation_ids=tuple(item.obligation_id for item in selected),
            evidence_sha256=sha256_json(evidence_payload),
            blockers=blockers,
        )


class EvidenceBundle(BaseModel):
    """Versioned evidence collection with a reproducible semantic digest."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(default="wp-g01-evidence/1.0", pattern=r"^wp-g01-evidence/1\.0$")
    bundle_id: str = Field(pattern=IDENTIFIER_PATTERN)
    work_package_id: str = Field(default="WP-G-01", pattern=r"^WP-G-01$")
    baseline_sha: str = Field(pattern=SHA40_PATTERN)
    generated_by: str = Field(min_length=3, max_length=128)
    obligations: tuple[ObligationResult, ...] = Field(min_length=1)
    gates: tuple[GateVerdict, ...] = Field(min_length=1)
    limitations: tuple[str, ...] = ()

    @model_validator(mode="after")
    def enforce_bundle_consistency(self) -> Self:
        """Bind every evidence reference and Gate to this exact bundle."""

        ids = [item.obligation_id for item in self.obligations]
        if len(ids) != len(set(ids)):
            raise ValueError("bundle obligation IDs must be unique")
        gate_ids = [gate.gate_id for gate in self.gates]
        if len(gate_ids) != len(set(gate_ids)):
            raise ValueError("bundle Gate IDs must be unique")
        if ids != sorted(ids):
            raise ValueError("bundle obligations must be ordered by obligation_id")
        if gate_ids != sorted(gate_ids):
            raise ValueError("bundle Gates must be ordered by gate_id")
        for result in self.obligations:
            for evidence in result.evidence:
                if evidence.baseline_sha != self.baseline_sha:
                    raise ValueError("evidence baseline must match bundle baseline")
        by_id = {item.obligation_id: item for item in self.obligations}
        for gate in self.gates:
            selected = tuple(by_id[item] for item in gate.required_obligation_ids if item in by_id)
            recomputed = GateVerdict.evaluate(
                gate_id=gate.gate_id,
                required_obligation_ids=gate.required_obligation_ids,
                results=selected,
            )
            if recomputed != gate:
                raise ValueError(
                    f"Gate verdict is not derivable from bundle evidence: {gate.gate_id}"
                )
        return self

    def semantic_payload(self) -> dict[str, object]:
        """Return the canonical payload covered by the bundle digest."""

        return self.model_dump(mode="json")

    @property
    def evidence_sha256(self) -> str:
        """Digest the complete governed payload without a self-reference."""

        return sha256_json(self.semantic_payload())

    def to_artifact(self) -> dict[str, object]:
        """Materialize a portable artifact with its semantic digest."""

        artifact = self.semantic_payload()
        artifact["evidence_sha256"] = self.evidence_sha256
        return artifact

    @classmethod
    def verify_artifact(cls, value: object) -> Self:
        """Validate structure and reject any digest mismatch or unknown field."""

        if not isinstance(value, dict):
            raise ValueError("EvidenceBundle artifact must be an object")
        artifact = dict(value)
        actual = artifact.pop("evidence_sha256", None)
        if not isinstance(actual, str) or len(actual) != 64:
            raise ValueError("EvidenceBundle artifact is missing a SHA-256 digest")
        bundle = cls.model_validate(artifact)
        if actual != bundle.evidence_sha256:
            raise ValueError("EvidenceBundle digest mismatch")
        return bundle


__all__ = [
    "EvidenceBundle",
    "EvidenceKind",
    "EvidenceRef",
    "GateVerdict",
    "ObligationResult",
    "VerdictStatus",
    "canonical_json_bytes",
    "sha256_json",
]
