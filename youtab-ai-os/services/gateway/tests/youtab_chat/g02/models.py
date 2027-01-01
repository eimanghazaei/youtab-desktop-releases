"""Typed, deterministic evidence primitives for P1-S3 / WP-G-02.

This module is deliberately test-only.  It does not import the gateway application,
an engine SDK, or any network client.  The schema is a bounded ``EvidenceBundle``
stub for the G.2 harness; WP-G-01 remains the owner of the platform-wide canonical
evidence schema.

The design is fail-closed:

* unknown fields in C2 evidence are rejected;
* all referenced commits and artifact digests are shape-validated;
* the second Engine Profile and conformant adapter must be independently named;
* the two mandatory Model Gateway boundary tests must both be PASS;
* legacy Layer-1 HTTP-501 behavior is never accepted as current C2 evidence; and
* bundle digests are computed from canonical JSON without timestamps or durations.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Mapping, Sequence

SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

CURRENT_C2_DEFINITION = (
    "a second independently admitted non-default Engine Profile through another "
    "conformant adapter"
)
CANONICAL_CHAT_CONTRACT = "/v1/youtab_chat/threads/{thread_id}/messages"
REQUIRED_GATEWAY_TESTS = (
    "test_model_gateway_is_only_ai_execution_ingress",
    "test_no_ai_consumer_imports_provider_sdk",
)


class EvidenceValidationError(ValueError):
    """Raised when supplied evidence violates the closed G.2 schema."""


class EvidenceStatus(StrEnum):
    """Capability or assertion status carried by the evidence stub."""

    PASS = "PASS"
    FAIL = "FAIL"
    BLOCKED = "BLOCKED"
    NOT_RUN = "NOT_RUN"


def canonical_json_bytes(value: Any) -> bytes:
    """Return the unique UTF-8 JSON representation used for hashing."""

    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_json(value: Any) -> str:
    """Hash a JSON-compatible value using the canonical encoding."""

    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_text(value: str) -> str:
    """Hash normalized UTF-8 text."""

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _require_sha40(name: str, value: object) -> str:
    if not isinstance(value, str) or SHA40_RE.fullmatch(value) is None:
        raise EvidenceValidationError(f"{name} must be a full lowercase 40-hex Git SHA")
    return value


def _require_sha256(name: str, value: object) -> str:
    if not isinstance(value, str) or SHA256_RE.fullmatch(value) is None:
        raise EvidenceValidationError(f"{name} must be a lowercase 64-hex SHA-256")
    return value


def _require_nonempty(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EvidenceValidationError(f"{name} must be a non-empty string")
    return value.strip()


def _require_pass(name: str, value: object) -> str:
    if value != EvidenceStatus.PASS.value:
        raise EvidenceValidationError(f"{name} must be exactly PASS")
    return EvidenceStatus.PASS.value


def _require_exact_keys(value: Mapping[str, object], *, required: set[str], context: str) -> None:
    actual = set(value)
    missing = sorted(required - actual)
    unknown = sorted(actual - required)
    if missing or unknown:
        raise EvidenceValidationError(
            f"{context} schema mismatch; missing={missing!r} unknown={unknown!r}"
        )


@dataclass(frozen=True, slots=True)
class AssertionEvidence:
    """One machine-checkable assertion in a probe or capability verdict."""

    assertion_id: str
    status: EvidenceStatus
    expected: str
    actual: str
    detail: str = ""

    def __post_init__(self) -> None:
        _require_nonempty("assertion_id", self.assertion_id)
        _require_nonempty("expected", self.expected)
        _require_nonempty("actual", self.actual)

    def to_dict(self) -> dict[str, str]:
        return {
            "assertion_id": self.assertion_id,
            "status": self.status.value,
            "expected": self.expected,
            "actual": self.actual,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class ProbeEvidence:
    """Deterministic subprocess evidence for one executable test probe."""

    probe_id: str
    purpose: str
    status: EvidenceStatus
    command: tuple[str, ...]
    exit_code: int | None
    stdout: str
    stderr: str
    stdout_sha256: str
    stderr_sha256: str
    output_truncated: bool
    assertions: tuple[AssertionEvidence, ...]

    def __post_init__(self) -> None:
        _require_nonempty("probe_id", self.probe_id)
        _require_nonempty("purpose", self.purpose)
        if not self.command or any(not part for part in self.command):
            raise EvidenceValidationError("probe command must contain non-empty arguments")
        _require_sha256("stdout_sha256", self.stdout_sha256)
        _require_sha256("stderr_sha256", self.stderr_sha256)
        if not self.assertions:
            raise EvidenceValidationError("probe must carry at least one assertion")

    def to_dict(self) -> dict[str, object]:
        return {
            "probe_id": self.probe_id,
            "purpose": self.purpose,
            "status": self.status.value,
            "command": list(self.command),
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "stdout_sha256": self.stdout_sha256,
            "stderr_sha256": self.stderr_sha256,
            "output_truncated": self.output_truncated,
            "assertions": [item.to_dict() for item in self.assertions],
        }


@dataclass(frozen=True, slots=True)
class CapabilityEvidence:
    """Current capability verdict and the evidence that supports it."""

    capability_id: str
    definition: str
    status: EvidenceStatus
    probes: tuple[ProbeEvidence, ...]
    assertions: tuple[AssertionEvidence, ...]
    blocked_by: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_nonempty("capability_id", self.capability_id)
        _require_nonempty("definition", self.definition)
        if not self.assertions:
            raise EvidenceValidationError("capability must carry at least one assertion")
        if self.status is EvidenceStatus.BLOCKED and not self.blocked_by:
            raise EvidenceValidationError("BLOCKED capability must name exact blockers")
        if self.status is EvidenceStatus.PASS:
            failed = [
                item.assertion_id
                for item in self.assertions
                if item.status is not EvidenceStatus.PASS
            ]
            if failed:
                raise EvidenceValidationError(
                    f"PASS capability contains non-PASS assertions: {failed!r}"
                )

    def to_dict(self) -> dict[str, object]:
        return {
            "capability_id": self.capability_id,
            "definition": self.definition,
            "status": self.status.value,
            "probes": [probe.to_dict() for probe in self.probes],
            "assertions": [item.to_dict() for item in self.assertions],
            "blocked_by": list(self.blocked_by),
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True, slots=True)
class C2AdmissionEvidence:
    """Strict evidence input for the current, binding C2 definition.

    The three ordered work packages are represented explicitly.  This object is
    only an evidence verifier; it cannot implement, admit, execute, or close C2.
    """

    baseline_sha: str
    wp_c2_a_implementation_commit_sha: str
    wp_c2_a_evidence_commit_sha: str
    named_gateway_tests: tuple[tuple[str, str], ...]
    wp_c2_b_implementation_commit_sha: str
    wp_c2_b_evidence_commit_sha: str
    default_engine_profile_id: str
    non_default_engine_profile_id: str
    default_adapter_id: str
    conformant_adapter_id: str
    second_profile_admission_status: str
    adapter_conformance_status: str
    wp_c2_c_implementation_commit_sha: str
    wp_c2_c_evidence_commit_sha: str
    canonical_chat_contract: str
    canonical_chat_execution_status: str
    evidence_origin: str

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "C2AdmissionEvidence":
        required = {
            "schema_version",
            "baseline_sha",
            "wp_c2_a",
            "wp_c2_b",
            "wp_c2_c",
            "evidence_origin",
        }
        _require_exact_keys(value, required=required, context="C2 admission evidence")
        if value["schema_version"] != "c2-admission-evidence/1.0":
            raise EvidenceValidationError("unsupported C2 evidence schema_version")
        if value["evidence_origin"] != "VERIFIED_ARTIFACT":
            raise EvidenceValidationError("evidence_origin must be VERIFIED_ARTIFACT")

        a = value["wp_c2_a"]
        b = value["wp_c2_b"]
        c = value["wp_c2_c"]
        if not isinstance(a, Mapping) or not isinstance(b, Mapping) or not isinstance(c, Mapping):
            raise EvidenceValidationError("wp_c2_a/wp_c2_b/wp_c2_c must be objects")

        a_keys = {
            "work_package_id",
            "implementation_commit_sha",
            "evidence_commit_sha",
            "named_tests",
        }
        b_keys = {
            "work_package_id",
            "implementation_commit_sha",
            "evidence_commit_sha",
            "default_engine_profile_id",
            "non_default_engine_profile_id",
            "default_adapter_id",
            "conformant_adapter_id",
            "second_profile_admission_status",
            "adapter_conformance_status",
        }
        c_keys = {
            "work_package_id",
            "implementation_commit_sha",
            "evidence_commit_sha",
            "canonical_chat_contract",
            "canonical_chat_execution_status",
        }
        _require_exact_keys(a, required=a_keys, context="wp_c2_a")
        _require_exact_keys(b, required=b_keys, context="wp_c2_b")
        _require_exact_keys(c, required=c_keys, context="wp_c2_c")
        if a["work_package_id"] != "WP-C2-A":
            raise EvidenceValidationError("wp_c2_a.work_package_id must be WP-C2-A")
        if b["work_package_id"] != "WP-C2-B":
            raise EvidenceValidationError("wp_c2_b.work_package_id must be WP-C2-B")
        if c["work_package_id"] != "WP-C2-C":
            raise EvidenceValidationError("wp_c2_c.work_package_id must be WP-C2-C")

        tests = a["named_tests"]
        if not isinstance(tests, Mapping):
            raise EvidenceValidationError("wp_c2_a.named_tests must be an object")
        _require_exact_keys(
            tests, required=set(REQUIRED_GATEWAY_TESTS), context="named_gateway_tests"
        )
        named_tests = tuple(
            (name, _require_pass(name, tests[name])) for name in REQUIRED_GATEWAY_TESTS
        )

        result = cls(
            baseline_sha=_require_sha40("baseline_sha", value["baseline_sha"]),
            wp_c2_a_implementation_commit_sha=_require_sha40(
                "wp_c2_a.implementation_commit_sha", a["implementation_commit_sha"]
            ),
            wp_c2_a_evidence_commit_sha=_require_sha40(
                "wp_c2_a.evidence_commit_sha", a["evidence_commit_sha"]
            ),
            named_gateway_tests=named_tests,
            wp_c2_b_implementation_commit_sha=_require_sha40(
                "wp_c2_b.implementation_commit_sha", b["implementation_commit_sha"]
            ),
            wp_c2_b_evidence_commit_sha=_require_sha40(
                "wp_c2_b.evidence_commit_sha", b["evidence_commit_sha"]
            ),
            default_engine_profile_id=_require_nonempty(
                "default_engine_profile_id", b["default_engine_profile_id"]
            ),
            non_default_engine_profile_id=_require_nonempty(
                "non_default_engine_profile_id", b["non_default_engine_profile_id"]
            ),
            default_adapter_id=_require_nonempty("default_adapter_id", b["default_adapter_id"]),
            conformant_adapter_id=_require_nonempty(
                "conformant_adapter_id", b["conformant_adapter_id"]
            ),
            second_profile_admission_status=_require_pass(
                "second_profile_admission_status", b["second_profile_admission_status"]
            ),
            adapter_conformance_status=_require_pass(
                "adapter_conformance_status", b["adapter_conformance_status"]
            ),
            wp_c2_c_implementation_commit_sha=_require_sha40(
                "wp_c2_c.implementation_commit_sha", c["implementation_commit_sha"]
            ),
            wp_c2_c_evidence_commit_sha=_require_sha40(
                "wp_c2_c.evidence_commit_sha", c["evidence_commit_sha"]
            ),
            canonical_chat_contract=_require_nonempty(
                "canonical_chat_contract", c["canonical_chat_contract"]
            ),
            canonical_chat_execution_status=_require_pass(
                "canonical_chat_execution_status", c["canonical_chat_execution_status"]
            ),
            evidence_origin=str(value["evidence_origin"]),
        )
        result.validate_semantics()
        return result

    @classmethod
    def from_path(cls, path: Path) -> "C2AdmissionEvidence":
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise EvidenceValidationError(f"cannot read C2 evidence: {exc}") from exc
        if not isinstance(raw, Mapping):
            raise EvidenceValidationError("C2 evidence root must be an object")
        return cls.from_mapping(raw)

    def validate_semantics(self) -> None:
        if self.default_engine_profile_id == self.non_default_engine_profile_id:
            raise EvidenceValidationError(
                "C2 requires a non-default Engine Profile independent of the default profile"
            )
        if self.default_adapter_id == self.conformant_adapter_id:
            raise EvidenceValidationError(
                "C2 requires another conformant adapter, not the default adapter"
            )
        if self.canonical_chat_contract != CANONICAL_CHAT_CONTRACT:
            raise EvidenceValidationError(
                f"C2 must execute through canonical Chat contract {CANONICAL_CHAT_CONTRACT}"
            )

    def to_semantic_dict(self) -> dict[str, object]:
        return {
            "baseline_sha": self.baseline_sha,
            "wp_c2_a_implementation_commit_sha": self.wp_c2_a_implementation_commit_sha,
            "wp_c2_a_evidence_commit_sha": self.wp_c2_a_evidence_commit_sha,
            "named_gateway_tests": dict(self.named_gateway_tests),
            "wp_c2_b_implementation_commit_sha": self.wp_c2_b_implementation_commit_sha,
            "wp_c2_b_evidence_commit_sha": self.wp_c2_b_evidence_commit_sha,
            "default_engine_profile_id": self.default_engine_profile_id,
            "non_default_engine_profile_id": self.non_default_engine_profile_id,
            "default_adapter_id": self.default_adapter_id,
            "conformant_adapter_id": self.conformant_adapter_id,
            "second_profile_admission_status": self.second_profile_admission_status,
            "adapter_conformance_status": self.adapter_conformance_status,
            "wp_c2_c_implementation_commit_sha": self.wp_c2_c_implementation_commit_sha,
            "wp_c2_c_evidence_commit_sha": self.wp_c2_c_evidence_commit_sha,
            "canonical_chat_contract": self.canonical_chat_contract,
            "canonical_chat_execution_status": self.canonical_chat_execution_status,
            "evidence_origin": self.evidence_origin,
        }


@dataclass(frozen=True, slots=True)
class EvidenceBundleStub:
    """Bounded, deterministic G.2 evidence bundle.

    ``gate_effect`` is fixed to preparation-only.  A PASS here proves that the
    harness works; it does not complete PG-05, C2, M4, or WP-G-01.
    """

    baseline_sha: str
    harness_status: EvidenceStatus
    capabilities: tuple[CapabilityEvidence, ...]
    smoke_repeat_count: int
    limitations: tuple[str, ...]
    schema_version: str = "wp-g02-evidence/1.0"
    work_package_id: str = "WP-G-02"
    parent_section: str = "P1-S3"
    gate_effect: str = "PG-05_PREPARATION_ONLY"

    def __post_init__(self) -> None:
        _require_sha40("baseline_sha", self.baseline_sha)
        if self.smoke_repeat_count < 2:
            raise EvidenceValidationError("deterministic smoke requires at least two runs")
        ids = [item.capability_id for item in self.capabilities]
        if ids != ["C1", "C2", "C3"]:
            raise EvidenceValidationError("capabilities must be ordered exactly C1, C2, C3")
        if self.harness_status is EvidenceStatus.PASS:
            if self.capabilities[0].status is not EvidenceStatus.PASS:
                raise EvidenceValidationError("harness PASS requires C1 PASS")
            if self.capabilities[2].status is not EvidenceStatus.PASS:
                raise EvidenceValidationError("harness PASS requires C3 PASS")
            if self.capabilities[1].status not in {EvidenceStatus.PASS, EvidenceStatus.BLOCKED}:
                raise EvidenceValidationError(
                    "harness PASS permits C2 only as PASS or explicit BLOCKED"
                )

    def semantic_payload(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "work_package_id": self.work_package_id,
            "parent_section": self.parent_section,
            "baseline_sha": self.baseline_sha,
            "harness_status": self.harness_status.value,
            "gate_effect": self.gate_effect,
            "smoke_repeat_count": self.smoke_repeat_count,
            "capabilities": [item.to_dict() for item in self.capabilities],
            "limitations": list(self.limitations),
        }

    @property
    def evidence_digest(self) -> str:
        return sha256_json(self.semantic_payload())

    def to_dict(self) -> dict[str, object]:
        payload = self.semantic_payload()
        payload["evidence_digest"] = self.evidence_digest
        return payload


def assert_bundle_digest(bundle: Mapping[str, object]) -> None:
    """Recompute and verify a serialized EvidenceBundle stub digest."""

    actual = bundle.get("evidence_digest")
    _require_sha256("evidence_digest", actual)
    semantic = dict(bundle)
    semantic.pop("evidence_digest", None)
    expected = sha256_json(semantic)
    if actual != expected:
        raise EvidenceValidationError(
            f"EvidenceBundle digest mismatch: expected={expected} actual={actual}"
        )


def require_mapping(value: object, *, context: str) -> Mapping[str, object]:
    """Narrow a decoded JSON value to a mapping with a useful error."""

    if not isinstance(value, Mapping):
        raise EvidenceValidationError(f"{context} must be an object")
    return value


def require_sequence(value: object, *, context: str) -> Sequence[object]:
    """Narrow a decoded JSON value to a non-string sequence."""

    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise EvidenceValidationError(f"{context} must be an array")
    return value
