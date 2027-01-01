"""Executable contract tests for the 27-domain compatibility registry.

These tests exercise decisions, not just symbol existence: exact/additive
compatibility, breaking majors, migration evidence, lifecycle failure modes,
hidden replacement prevention, and deterministic snapshots.
"""

from __future__ import annotations

from datetime import date

import pytest
from app.contracts.versioning import (
    VERSION_DOMAIN_CATALOG,
    ApprovalState,
    CompatibilityReason,
    ContractVersionRecord,
    RegistryStatus,
    SemanticVersion,
    VersionDomain,
    VersionRegistry,
    build_foundation_registry,
)
from pydantic import ValidationError


def _record(**overrides: object) -> ContractVersionRecord:
    """Build a complete registry row and expose only intentional test changes."""

    values: dict[str, object] = {
        "domain": VersionDomain.EVT,
        "name": "test-event",
        "current_version": SemanticVersion.parse("2.3.0"),
        "supported_predecessors": (SemanticVersion.parse("1.9.0"),),
        "breaking_change_policy": "Breaking wire changes require a new major.",
        "migration_path": "Translate v1 to v2 through the audited adapter.",
        "rollback_or_recovery_path": "Restore the v1 consumer and snapshot.",
        "evidence_refs": ("test:evidence",),
        "owner_approval": ApprovalState.APPROVED,
        "reviewer_approval": ApprovalState.APPROVED,
    }
    values.update(overrides)
    return ContractVersionRecord(**values)


def test_exact_27_version_domains_are_present_once() -> None:
    """Pin the R2-preserved 15 plus R3-added 12 namespaces."""

    expected = {
        "ARCH",
        "PROD",
        "API",
        "EVT",
        "DATA",
        "MIG",
        "CHAT",
        "TASK",
        "WF",
        "TOOL",
        "ENG",
        "CAP",
        "OFF",
        "CLIENT",
        "EVID",
        "MODEL",
        "ARTIFACT",
        "RUNTIME",
        "ADAPTER",
        "HW",
        "QUANT",
        "ROUTE",
        "FALLBACK",
        "EVAL",
        "PROMO",
        "EXEC",
        "DEPLOY",
    }
    actual = [item.domain.value for item in VERSION_DOMAIN_CATALOG]
    assert len(actual) == 27
    assert len(set(actual)) == 27
    assert set(actual) == expected


@pytest.mark.parametrize(
    ("value", "canonical"),
    [
        ("0.0.0", "0.0.0"),
        ("1.2.3", "1.2.3"),
        ("2.0.0-rc.1+build.7", "2.0.0-rc.1+build.7"),
    ],
)
def test_semver_strict_round_trip(value: str, canonical: str) -> None:
    """Wire versions must parse and serialize without hidden normalization."""

    assert str(SemanticVersion.parse(value)) == canonical


@pytest.mark.parametrize(
    "invalid",
    ["1", "1.2", "v1.2.3", "01.2.3", "1.2.-1", "1.0.0-01"],
)
def test_semver_rejects_ambiguous_or_short_forms(invalid: str) -> None:
    """Loose version syntax would make compatibility decisions non-deterministic."""

    with pytest.raises(ValueError):
        SemanticVersion.parse(invalid)


@pytest.mark.parametrize(
    ("lower", "higher"),
    [
        ("1.0.0-alpha", "1.0.0-alpha.1"),
        ("1.0.0-alpha.1", "1.0.0-alpha.beta"),
        ("1.0.0-beta.2", "1.0.0-beta.11"),
        ("1.0.0-rc.1", "1.0.0"),
    ],
)
def test_semver_prerelease_precedence_follows_semver_2(lower: str, higher: str) -> None:
    """Numeric and text prerelease identifiers must not use lexical shortcuts."""

    assert SemanticVersion.parse(lower).compare_precedence(SemanticVersion.parse(higher)) < 0


def test_same_major_additive_versions_are_compatible() -> None:
    """Older same-major consumers tolerate additive fields by policy."""

    registry = VersionRegistry((_record(),))
    verdict = registry.evaluate(
        contract_id="EVT-test-event",
        producer_version=SemanticVersion.parse("2.3.0"),
        consumer_version=SemanticVersion.parse("2.1.0"),
    )
    assert verdict.compatible is True
    assert verdict.migration_required is False
    assert CompatibilityReason.ADDITIVE_SAME_MAJOR in verdict.reasons


def test_breaking_major_fails_closed_and_returns_migration_path() -> None:
    """A known predecessor is migratable, never silently wire-compatible."""

    registry = VersionRegistry((_record(),))
    verdict = registry.evaluate(
        contract_id="EVT-test-event",
        producer_version=SemanticVersion.parse("2.3.0"),
        consumer_version=SemanticVersion.parse("1.9.0"),
    )
    assert verdict.compatible is False
    assert verdict.migration_required is True
    assert verdict.migration_path is not None
    assert CompatibilityReason.BREAKING_MAJOR in verdict.reasons
    assert CompatibilityReason.MIGRATION_AVAILABLE in verdict.reasons


def test_unknown_contract_and_future_version_both_fail_closed() -> None:
    """The registry has no permissive fallback for missing or ahead-of-policy IDs."""

    registry = VersionRegistry((_record(),))
    unknown = registry.evaluate(
        contract_id="EVT-missing",
        producer_version=SemanticVersion.parse("1.0.0"),
        consumer_version=SemanticVersion.parse("1.0.0"),
    )
    future = registry.evaluate(
        contract_id="EVT-test-event",
        producer_version=SemanticVersion.parse("2.4.0"),
        consumer_version=SemanticVersion.parse("2.3.0"),
    )
    assert unknown.compatible is False
    assert unknown.reasons == (CompatibilityReason.UNKNOWN_CONTRACT,)
    assert future.compatible is False
    assert CompatibilityReason.FUTURE_VERSION in future.reasons


def test_deprecation_deadline_and_minimum_client_are_enforced() -> None:
    """Expired support and obsolete clients cannot pass with a warning only."""

    record = _record(
        status=RegistryStatus.DEPRECATED,
        deprecation_date=date(2026, 1, 1),
        minimum_client=SemanticVersion.parse("3.0.0"),
        telemetry_ref="telemetry:evt-test-event",
        notice_ref="notice:evt-test-event",
    )
    verdict = VersionRegistry((record,)).evaluate(
        contract_id="EVT-test-event",
        producer_version=SemanticVersion.parse("2.3.0"),
        consumer_version=SemanticVersion.parse("2.3.0"),
        client_version=SemanticVersion.parse("2.9.9"),
        as_of=date(2026, 7, 18),
    )
    assert verdict.compatible is False
    assert CompatibilityReason.DEPRECATION_EXPIRED in verdict.reasons
    assert CompatibilityReason.CLIENT_TOO_OLD in verdict.reasons


def test_hidden_replacement_and_incomplete_records_are_rejected() -> None:
    """Changing an existing identity requires an explicit new registry snapshot."""

    registry = VersionRegistry((_record(),))
    with pytest.raises(ValueError, match="hidden replacement prohibited"):
        registry.with_record(_record(current_version=SemanticVersion.parse("2.4.0")))
    with pytest.raises(ValidationError):
        ContractVersionRecord(
            domain=VersionDomain.API,
            name="bad_name",
            current_version=SemanticVersion.parse("1.0.0"),
            breaking_change_policy="new major",
            migration_path="migration",
            rollback_or_recovery_path="rollback",
            evidence_refs=("evidence",),
        )


def test_predecessors_and_deprecation_governance_fail_closed() -> None:
    """Invalid history and ungoverned retirement metadata never enter a snapshot."""

    with pytest.raises(ValidationError, match="must precede"):
        _record(supported_predecessors=(SemanticVersion.parse("2.4.0"),))
    with pytest.raises(ValidationError, match="telemetry_ref"):
        _record(status=RegistryStatus.DEPRECATED, deprecation_date=date(2027, 1, 1))
    with pytest.raises(ValidationError, match="removal_evidence_ref"):
        _record(
            status=RegistryStatus.RETIRED,
            deprecation_date=date(2026, 1, 1),
            telemetry_ref="telemetry:evt-test-event",
            notice_ref="notice:evt-test-event",
        )


def test_foundation_snapshot_is_deterministic_and_provider_neutral() -> None:
    """Independent runs must produce the same registry evidence digest."""

    first = build_foundation_registry()
    second = build_foundation_registry()
    assert first.snapshot_sha256() == second.snapshot_sha256()
    assert len(first.snapshot_sha256()) == 64
    serialized = str(first.canonical_snapshot()).lower()
    for forbidden in ("openai", "anthropic", "ollama", "paddleocr"):
        assert forbidden not in serialized
    assert all(
        record.owner_approval is ApprovalState.PENDING
        and record.reviewer_approval is ApprovalState.PENDING
        for record in first.records.values()
    )
