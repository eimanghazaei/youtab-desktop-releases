"""Provider-neutral version and compatibility registry for Youtab contracts.

This module implements the P1-S4/WP-F-03 compatibility boundary.  It keeps
release identity separate from model, provider, runtime, pricing, risk, and
execution-level concerns.  The registry is deliberately pure and immutable so
callers can validate contracts before any I/O or execution takes place.

Human-maintainer note: ``supported_predecessors`` records versions for which a
controlled migration exists; it never silently declares a breaking wire shape
compatible.  Cross-major traffic therefore fails closed and points to the
recorded migration path.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from datetime import UTC, date, datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class VersionDomain(StrEnum):
    """The exact 27 independently evolving version domains in Roadmap R3."""

    ARCH = "ARCH"
    PROD = "PROD"
    API = "API"
    EVT = "EVT"
    DATA = "DATA"
    MIG = "MIG"
    CHAT = "CHAT"
    TASK = "TASK"
    WF = "WF"
    TOOL = "TOOL"
    ENG = "ENG"
    CAP = "CAP"
    OFF = "OFF"
    CLIENT = "CLIENT"
    EVID = "EVID"
    MODEL = "MODEL"
    ARTIFACT = "ARTIFACT"
    RUNTIME = "RUNTIME"
    ADAPTER = "ADAPTER"
    HW = "HW"
    QUANT = "QUANT"
    ROUTE = "ROUTE"
    FALLBACK = "FALLBACK"
    EVAL = "EVAL"
    PROMO = "PROMO"
    EXEC = "EXEC"
    DEPLOY = "DEPLOY"


class RegistryStatus(StrEnum):
    """Lifecycle state of one registered contract."""

    ACTIVE = "active"
    DEPRECATED = "deprecated"
    RETIRED = "retired"


class ApprovalState(StrEnum):
    """Review state carried by registry evidence without granting authority."""

    NOT_REQUIRED = "not_required"
    PENDING = "pending"
    APPROVED = "approved"


class CompatibilityReason(StrEnum):
    """Stable machine-readable reasons emitted by compatibility checks."""

    EXACT_MATCH = "exact_match"
    ADDITIVE_SAME_MAJOR = "additive_same_major"
    UNKNOWN_CONTRACT = "unknown_contract"
    FUTURE_VERSION = "future_version"
    BREAKING_MAJOR = "breaking_major"
    MIGRATION_AVAILABLE = "migration_available"
    UNSUPPORTED_PREDECESSOR = "unsupported_predecessor"
    RETIRED = "retired"
    DEPRECATION_EXPIRED = "deprecation_expired"
    CLIENT_TOO_OLD = "client_too_old"


_SEMVER_PATTERN = re.compile(
    r"^(?P<major>0|[1-9]\d*)\."
    r"(?P<minor>0|[1-9]\d*)\."
    r"(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<prerelease>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)


class SemanticVersion(BaseModel):
    """Strict SemVer 2.0 identity with deterministic comparison helpers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    major: int = Field(ge=0)
    minor: int = Field(ge=0)
    patch: int = Field(ge=0)
    prerelease: str | None = Field(default=None, max_length=128)
    build: str | None = Field(default=None, max_length=128)

    @classmethod
    def parse(cls, value: str) -> Self:
        """Parse a complete semantic version; shortened or loose forms fail."""

        match = _SEMVER_PATTERN.fullmatch(value)
        if match is None:
            raise ValueError(f"invalid semantic version: {value!r}")
        prerelease = match.group("prerelease")
        if prerelease is not None and any(
            item.isdigit() and len(item) > 1 and item.startswith("0")
            for item in prerelease.split(".")
        ):
            raise ValueError("numeric prerelease identifiers must not contain leading zeroes")
        return cls(
            major=int(match.group("major")),
            minor=int(match.group("minor")),
            patch=int(match.group("patch")),
            prerelease=prerelease,
            build=match.group("build"),
        )

    def compare_precedence(self, other: Self) -> int:
        """Compare two versions according to the complete SemVer precedence rules."""

        own_core = (self.major, self.minor, self.patch)
        other_core = (other.major, other.minor, other.patch)
        if own_core != other_core:
            return -1 if own_core < other_core else 1
        if self.prerelease is None and other.prerelease is None:
            return 0
        if self.prerelease is None:
            return 1
        if other.prerelease is None:
            return -1

        own_parts = self.prerelease.split(".")
        other_parts = other.prerelease.split(".")
        for own, candidate in zip(own_parts, other_parts, strict=False):
            if own == candidate:
                continue
            own_numeric = own.isdigit()
            other_numeric = candidate.isdigit()
            if own_numeric and other_numeric:
                return -1 if int(own) < int(candidate) else 1
            if own_numeric != other_numeric:
                # Numeric identifiers have lower precedence than text identifiers.
                return -1 if own_numeric else 1
            return -1 if own < candidate else 1
        if len(own_parts) == len(other_parts):
            return 0
        return -1 if len(own_parts) < len(other_parts) else 1

    def __str__(self) -> str:
        value = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease is not None:
            value += f"-{self.prerelease}"
        if self.build is not None:
            value += f"+{self.build}"
        return value


_CONTRACT_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9]*(?:[.-][a-z0-9]+)*$")


class ContractVersionRecord(BaseModel):
    """Complete compatibility record required before a contract is released."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    domain: VersionDomain
    name: str = Field(min_length=1, max_length=128)
    current_version: SemanticVersion
    supported_predecessors: tuple[SemanticVersion, ...] = Field(default=())
    breaking_change_policy: str = Field(min_length=1, max_length=512)
    migration_path: str = Field(min_length=1, max_length=1024)
    rollback_or_recovery_path: str = Field(min_length=1, max_length=1024)
    minimum_client: SemanticVersion | None = None
    deprecation_date: date | None = None
    telemetry_ref: str | None = Field(default=None, max_length=512)
    notice_ref: str | None = Field(default=None, max_length=512)
    removal_evidence_ref: str | None = Field(default=None, max_length=512)
    evidence_refs: tuple[str, ...] = Field(min_length=1)
    owner_approval: ApprovalState = ApprovalState.PENDING
    reviewer_approval: ApprovalState = ApprovalState.PENDING
    status: RegistryStatus = RegistryStatus.ACTIVE

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        """Keep identifiers portable across APIs, events, clients, and files."""

        if _CONTRACT_NAME_PATTERN.fullmatch(value) is None:
            raise ValueError("name must be a lowercase dotted-or-dashed identifier")
        return value

    @model_validator(mode="after")
    def validate_lifecycle(self) -> Self:
        """Reject contradictory lifecycle records before they enter a snapshot."""

        predecessor_strings = [str(item) for item in self.supported_predecessors]
        if len(predecessor_strings) != len(set(predecessor_strings)):
            raise ValueError("supported_predecessors must be unique")
        if any(
            predecessor.compare_precedence(self.current_version) >= 0
            for predecessor in self.supported_predecessors
        ):
            raise ValueError("supported_predecessors must precede current_version")
        if self.status in {RegistryStatus.DEPRECATED, RegistryStatus.RETIRED}:
            if self.deprecation_date is None:
                raise ValueError("deprecated or retired records require deprecation_date")
            if self.telemetry_ref is None or self.notice_ref is None:
                raise ValueError("deprecation requires telemetry_ref and notice_ref")
            if self.owner_approval is not ApprovalState.APPROVED:
                raise ValueError("deprecation requires explicit owner approval")
        if self.status is RegistryStatus.RETIRED and self.removal_evidence_ref is None:
            raise ValueError("retired records require removal_evidence_ref")
        return self

    @property
    def contract_id(self) -> str:
        """Return the globally stable domain-prefixed identity."""

        return f"{self.domain.value}-{self.name}"


class CompatibilityVerdict(BaseModel):
    """Fail-closed compatibility result suitable for gates and evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_id: str
    compatible: bool
    migration_required: bool = False
    reasons: tuple[CompatibilityReason, ...]
    producer_version: SemanticVersion
    consumer_version: SemanticVersion
    registry_version: SemanticVersion | None = None
    migration_path: str | None = None


class VersionDomainDefinition(BaseModel):
    """Human-auditable definition of one version namespace."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    domain: VersionDomain
    purpose: str = Field(min_length=1, max_length=256)
    breaking_change_rule: str = Field(min_length=1, max_length=256)


_DOMAIN_PURPOSES: Mapping[VersionDomain, str] = MappingProxyType(
    {
        VersionDomain.ARCH: "architecture baseline",
        VersionDomain.PROD: "product release",
        VersionDomain.API: "public or internal API contract",
        VersionDomain.EVT: "event schema",
        VersionDomain.DATA: "persisted data schema",
        VersionDomain.MIG: "database migration chain",
        VersionDomain.CHAT: "conversation domain contract",
        VersionDomain.TASK: "agent Task Contract",
        VersionDomain.WF: "Workflow definition and runtime contract",
        VersionDomain.TOOL: "tool manifest and adapter contract",
        VersionDomain.ENG: "engine or provider adapter contract",
        VersionDomain.CAP: "capability manifest",
        VersionDomain.OFF: "Offline snapshot and reconciliation format",
        VersionDomain.CLIENT: "frontend and native client compatibility",
        VersionDomain.EVID: "EvidenceBundle and ReleaseClaim schema",
        VersionDomain.MODEL: "governed model identity",
        VersionDomain.ARTIFACT: "model artifact and variant",
        VersionDomain.RUNTIME: "runtime implementation profile",
        VersionDomain.ADAPTER: "runtime or provider adapter interface",
        VersionDomain.HW: "hardware profile",
        VersionDomain.QUANT: "quantization and precision profile",
        VersionDomain.ROUTE: "routing policy and level decision contract",
        VersionDomain.FALLBACK: "fallback policy",
        VersionDomain.EVAL: "evaluation profile",
        VersionDomain.PROMO: "promotion and demotion decision",
        VersionDomain.EXEC: "execution profile",
        VersionDomain.DEPLOY: "deployment profile",
    }
)


VERSION_DOMAIN_CATALOG: tuple[VersionDomainDefinition, ...] = tuple(
    VersionDomainDefinition(
        domain=domain,
        purpose=_DOMAIN_PURPOSES[domain],
        breaking_change_rule="Any semantic or wire break requires a new major version.",
    )
    for domain in VersionDomain
)
"""The complete 27-domain catalog; import-time construction prevents drift."""


class VersionRegistry:
    """Immutable registry with deterministic snapshot and compatibility checks."""

    def __init__(self, records: Iterable[ContractVersionRecord] = ()) -> None:
        indexed: dict[str, ContractVersionRecord] = {}
        for record in records:
            if record.contract_id in indexed:
                raise ValueError(f"duplicate contract_id: {record.contract_id}")
            indexed[record.contract_id] = record
        self._records = MappingProxyType(indexed)

    @property
    def records(self) -> Mapping[str, ContractVersionRecord]:
        """Expose a read-only view so runtime callers cannot mutate policy."""

        return self._records

    def with_record(self, record: ContractVersionRecord) -> Self:
        """Return a new registry and refuse hidden replacement of an identity."""

        if record.contract_id in self._records:
            raise ValueError(f"hidden replacement prohibited: {record.contract_id}")
        return type(self)((*self._records.values(), record))

    def evaluate(
        self,
        *,
        contract_id: str,
        producer_version: SemanticVersion,
        consumer_version: SemanticVersion,
        client_version: SemanticVersion | None = None,
        as_of: date | None = None,
    ) -> CompatibilityVerdict:
        """Evaluate one producer/consumer pair without I/O or implicit fallback."""

        record = self._records.get(contract_id)
        if record is None:
            return CompatibilityVerdict(
                contract_id=contract_id,
                compatible=False,
                reasons=(CompatibilityReason.UNKNOWN_CONTRACT,),
                producer_version=producer_version,
                consumer_version=consumer_version,
            )

        reasons: list[CompatibilityReason] = []
        migration_required = False
        compatible = True
        # The default date is timezone-explicit so host locale cannot move a
        # deprecation decision across a UTC day boundary.
        today = as_of or datetime.now(UTC).date()

        if record.status is RegistryStatus.RETIRED:
            compatible = False
            reasons.append(CompatibilityReason.RETIRED)
        if (
            record.status is RegistryStatus.DEPRECATED
            and record.deprecation_date is not None
            and today >= record.deprecation_date
        ):
            compatible = False
            reasons.append(CompatibilityReason.DEPRECATION_EXPIRED)
        if record.minimum_client is not None and (
            client_version is None or client_version.compare_precedence(record.minimum_client) < 0
        ):
            compatible = False
            reasons.append(CompatibilityReason.CLIENT_TOO_OLD)

        future_version = (
            producer_version.compare_precedence(record.current_version) > 0
            or consumer_version.compare_precedence(record.current_version) > 0
        )
        if future_version:
            compatible = False
            reasons.append(CompatibilityReason.FUTURE_VERSION)
        if producer_version.major == consumer_version.major:
            if not future_version:
                reason = (
                    CompatibilityReason.EXACT_MATCH
                    if producer_version.compare_precedence(consumer_version) == 0
                    else CompatibilityReason.ADDITIVE_SAME_MAJOR
                )
                reasons.append(reason)
        else:
            compatible = False
            reasons.append(CompatibilityReason.BREAKING_MAJOR)
            known_predecessors = tuple(record.supported_predecessors)
            if any(
                producer_version.compare_precedence(version) == 0 for version in known_predecessors
            ) or any(
                consumer_version.compare_precedence(version) == 0 for version in known_predecessors
            ):
                migration_required = True
                reasons.append(CompatibilityReason.MIGRATION_AVAILABLE)
            else:
                reasons.append(CompatibilityReason.UNSUPPORTED_PREDECESSOR)

        return CompatibilityVerdict(
            contract_id=contract_id,
            compatible=compatible,
            migration_required=migration_required,
            reasons=tuple(dict.fromkeys(reasons)),
            producer_version=producer_version,
            consumer_version=consumer_version,
            registry_version=record.current_version,
            migration_path=record.migration_path if migration_required else None,
        )

    def canonical_snapshot(self) -> dict[str, object]:
        """Return stable JSON-ready state for evidence hashing and drift checks."""

        return {
            "schema_version": "1.0.0",
            "version_domains": [item.domain.value for item in VERSION_DOMAIN_CATALOG],
            "records": [
                self._records[key].model_dump(mode="json") for key in sorted(self._records)
            ],
        }

    def snapshot_sha256(self) -> str:
        """Hash canonical registry bytes so two runs can prove identical state."""

        payload = json.dumps(
            self.canonical_snapshot(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def _foundation_record(
    domain: VersionDomain,
    name: str,
    evidence_ref: str,
) -> ContractVersionRecord:
    """Build one P1-S4 record without ratifying future release labels."""

    return ContractVersionRecord(
        domain=domain,
        name=name,
        current_version=SemanticVersion.parse("1.0.0"),
        breaking_change_policy="Breaking semantic or wire changes require a new major.",
        migration_path="Publish an explicit adapter or expand-migrate-contract plan.",
        rollback_or_recovery_path="Restore the previous registry snapshot and compatible contract.",
        evidence_refs=(evidence_ref,),
        # P1-S4 creates the registry substrate but does not fabricate a human
        # approval. Admission gates can advance these fields with real evidence.
        owner_approval=ApprovalState.PENDING,
        reviewer_approval=ApprovalState.PENDING,
    )


def build_foundation_registry() -> VersionRegistry:
    """Build the bounded WP-F-03 records for routing and shared service events."""

    records = (
        _foundation_record(VersionDomain.ROUTE, "execution-level", "F03:routing"),
        _foundation_record(VersionDomain.EVID, "routing-trace", "F03:trace"),
        _foundation_record(VersionDomain.EVT, "chat-message", "F03:events"),
        _foundation_record(VersionDomain.TASK, "agent-task", "F03:events"),
        _foundation_record(VersionDomain.WF, "workflow-transition", "F03:events"),
        _foundation_record(VersionDomain.TOOL, "effect-ticket", "F03:events"),
        _foundation_record(VersionDomain.API, "shared-service-envelope", "F03:service"),
    )
    return VersionRegistry(records)


if len(VERSION_DOMAIN_CATALOG) != 27:  # pragma: no cover - import-time invariant.
    raise RuntimeError("Roadmap R3 requires exactly 27 version domains")


__all__ = [
    "VERSION_DOMAIN_CATALOG",
    "ApprovalState",
    "CompatibilityReason",
    "CompatibilityVerdict",
    "ContractVersionRecord",
    "RegistryStatus",
    "SemanticVersion",
    "VersionDomain",
    "VersionDomainDefinition",
    "VersionRegistry",
    "build_foundation_registry",
]
