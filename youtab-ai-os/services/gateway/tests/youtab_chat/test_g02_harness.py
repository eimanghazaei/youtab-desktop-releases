"""Self-tests for the fail-closed P1-S3 / WP-G-02 harness."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.youtab_chat.g02.cli import main
from tests.youtab_chat.g02.harness import (
    C1_TEST_PATH,
    C2_LEGACY_GUARD_PATH,
    C3_TEST_PATH,
    PytestProbeRunner,
    evaluate_c2,
    run_deterministic_smoke,
    run_harness_once,
    smoke_artifact,
)
from tests.youtab_chat.g02.models import (
    CANONICAL_CHAT_CONTRACT,
    CURRENT_C2_DEFINITION,
    C2AdmissionEvidence,
    EvidenceStatus,
    EvidenceValidationError,
    assert_bundle_digest,
    canonical_json_bytes,
)

BASELINE = "1" * 40


@dataclass
class _Completed:
    returncode: int
    stdout: str
    stderr: str


class _FakeCommandRunner:
    def __init__(self, *, exit_codes: dict[str, int] | None = None) -> None:
        self.exit_codes = exit_codes or {}
        self.calls: list[tuple[list[str], dict[str, object]]] = []

    def __call__(self, command: list[str], **kwargs) -> _Completed:
        self.calls.append((command, kwargs))
        test_path = command[-1]
        exit_code = self.exit_codes.get(test_path, 0)
        stdout = ".....                                                                    [100%]\n"
        stderr = "" if exit_code == 0 else "assertion failed\n"
        return _Completed(returncode=exit_code, stdout=stdout, stderr=stderr)


def _gateway_tree(tmp_path: Path) -> Path:
    for relative in (C1_TEST_PATH, C2_LEGACY_GUARD_PATH, C3_TEST_PATH):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# allow-listed fixture\n", encoding="utf-8")
    return tmp_path


def _valid_c2_mapping(*, baseline: str = BASELINE) -> dict[str, object]:
    return {
        "schema_version": "c2-admission-evidence/1.0",
        "baseline_sha": baseline,
        "evidence_origin": "VERIFIED_ARTIFACT",
        "wp_c2_a": {
            "work_package_id": "WP-C2-A",
            "implementation_commit_sha": "a" * 40,
            "evidence_commit_sha": "b" * 40,
            "named_tests": {
                "test_model_gateway_is_only_ai_execution_ingress": "PASS",
                "test_no_ai_consumer_imports_provider_sdk": "PASS",
            },
        },
        "wp_c2_b": {
            "work_package_id": "WP-C2-B",
            "implementation_commit_sha": "c" * 40,
            "evidence_commit_sha": "d" * 40,
            "default_engine_profile_id": "engine.default.local",
            "non_default_engine_profile_id": "engine.independent.cloud",
            "default_adapter_id": "adapter.ollama.v1",
            "conformant_adapter_id": "adapter.independent.v1",
            "second_profile_admission_status": "PASS",
            "adapter_conformance_status": "PASS",
        },
        "wp_c2_c": {
            "work_package_id": "WP-C2-C",
            "implementation_commit_sha": "e" * 40,
            "evidence_commit_sha": "f" * 40,
            "canonical_chat_contract": CANONICAL_CHAT_CONTRACT,
            "canonical_chat_execution_status": "PASS",
        },
    }


def _probe_runner(tmp_path: Path, fake: _FakeCommandRunner | None = None) -> PytestProbeRunner:
    return PytestProbeRunner(
        gateway_root=_gateway_tree(tmp_path),
        command_runner=fake or _FakeCommandRunner(),
        timeout_seconds=5,
    )


def test_probe_runner_uses_no_shell_and_allow_listed_pytest_command(tmp_path: Path) -> None:
    fake = _FakeCommandRunner()
    probe = _probe_runner(tmp_path, fake).run(
        probe_id="C1.acceptance",
        purpose="C1",
        test_path=C1_TEST_PATH,
    )

    assert probe.status is EvidenceStatus.PASS
    command, kwargs = fake.calls[0]
    assert command[-1] == C1_TEST_PATH
    assert command[:3] == [command[0], "-m", "pytest"]
    assert kwargs["shell"] is False
    assert kwargs["check"] is False
    assert kwargs["env"]["PYTHONHASHSEED"] == "0"


def test_probe_runner_rejects_unapproved_test_path(tmp_path: Path) -> None:
    with pytest.raises(EvidenceValidationError, match="not allow-listed"):
        _probe_runner(tmp_path).run(
            probe_id="scope.escape",
            purpose="must fail",
            test_path="tests/another_section/test_other.py",
        )


def test_missing_allow_listed_file_is_a_failed_probe(tmp_path: Path) -> None:
    probe = PytestProbeRunner(gateway_root=tmp_path, command_runner=_FakeCommandRunner()).run(
        probe_id="C3.acceptance",
        purpose="C3",
        test_path=C3_TEST_PATH,
    )
    assert probe.status is EvidenceStatus.FAIL
    assert "not found" in probe.stderr


def test_c2_without_manifest_is_blocked_not_passed_by_legacy_501(tmp_path: Path) -> None:
    legacy_probe = _probe_runner(tmp_path).run(
        probe_id="C2.legacy_layer1_501_guard",
        purpose="legacy guard",
        test_path=C2_LEGACY_GUARD_PATH,
    )
    result = evaluate_c2(baseline_sha=BASELINE, legacy_guard=legacy_probe, manifest=None)

    assert result.status is EvidenceStatus.BLOCKED
    assert result.definition == CURRENT_C2_DEFINITION
    assert len(result.blocked_by) == 3
    assert any("never closes current C2" in item.expected for item in result.assertions)


def test_c2_manifest_requires_exact_named_gateway_tests() -> None:
    value = _valid_c2_mapping()
    value["wp_c2_a"]["named_tests"].pop("test_no_ai_consumer_imports_provider_sdk")
    with pytest.raises(EvidenceValidationError, match="schema mismatch"):
        C2AdmissionEvidence.from_mapping(value)


def test_c2_manifest_rejects_unknown_fields() -> None:
    value = _valid_c2_mapping()
    value["model_gateway_looks_good"] = True
    with pytest.raises(EvidenceValidationError, match="unknown"):
        C2AdmissionEvidence.from_mapping(value)


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        ("non_default_engine_profile_id", "engine.default.local", "independent"),
        ("conformant_adapter_id", "adapter.ollama.v1", "another conformant adapter"),
    ],
)
def test_c2_manifest_requires_independent_profile_and_adapter(
    field: str, replacement: str, message: str
) -> None:
    value = _valid_c2_mapping()
    value["wp_c2_b"][field] = replacement
    with pytest.raises(EvidenceValidationError, match=message):
        C2AdmissionEvidence.from_mapping(value)


def test_c2_manifest_rejects_noncanonical_chat_contract() -> None:
    value = _valid_c2_mapping()
    value["wp_c2_c"]["canonical_chat_contract"] = "/v1/chat"
    with pytest.raises(EvidenceValidationError, match="canonical Chat"):
        C2AdmissionEvidence.from_mapping(value)


def test_valid_ordered_c2_evidence_can_be_verified(tmp_path: Path) -> None:
    manifest = C2AdmissionEvidence.from_mapping(_valid_c2_mapping())
    legacy_probe = _probe_runner(tmp_path).run(
        probe_id="C2.legacy_layer1_501_guard",
        purpose="legacy guard",
        test_path=C2_LEGACY_GUARD_PATH,
    )
    result = evaluate_c2(baseline_sha=BASELINE, legacy_guard=legacy_probe, manifest=manifest)

    assert result.status is EvidenceStatus.PASS
    assert {item.status for item in result.assertions} == {EvidenceStatus.PASS}


def test_c2_evidence_from_different_baseline_fails_closed(tmp_path: Path) -> None:
    manifest = C2AdmissionEvidence.from_mapping(_valid_c2_mapping(baseline="2" * 40))
    legacy_probe = _probe_runner(tmp_path).run(
        probe_id="C2.legacy_layer1_501_guard",
        purpose="legacy guard",
        test_path=C2_LEGACY_GUARD_PATH,
    )
    result = evaluate_c2(baseline_sha=BASELINE, legacy_guard=legacy_probe, manifest=manifest)
    assert result.status is EvidenceStatus.FAIL


def test_harness_bundle_preserves_c1_pass_c2_blocked_c3_pass(tmp_path: Path) -> None:
    result = run_harness_once(
        baseline_sha=BASELINE,
        smoke_repeat_count=2,
        probe_runner=_probe_runner(tmp_path),
    )
    statuses = {item.capability_id: item.status for item in result.bundle.capabilities}

    assert result.bundle.harness_status is EvidenceStatus.PASS
    assert statuses == {
        "C1": EvidenceStatus.PASS,
        "C2": EvidenceStatus.BLOCKED,
        "C3": EvidenceStatus.PASS,
    }
    assert result.bundle.gate_effect == "PG-05_PREPARATION_ONLY"


def test_harness_fails_when_real_c1_probe_fails(tmp_path: Path) -> None:
    fake = _FakeCommandRunner(exit_codes={C1_TEST_PATH: 1})
    result = run_harness_once(
        baseline_sha=BASELINE,
        smoke_repeat_count=2,
        probe_runner=_probe_runner(tmp_path, fake),
    )
    assert result.bundle.harness_status is EvidenceStatus.FAIL


def test_deterministic_smoke_produces_identical_semantic_digests(tmp_path: Path) -> None:
    def factory() -> PytestProbeRunner:
        return _probe_runner(tmp_path)

    bundle, digests = run_deterministic_smoke(
        baseline_sha=BASELINE,
        repeat_count=3,
        probe_runner_factory=factory,
    )
    assert len(digests) == 3
    assert len(set(digests)) == 1
    assert digests[0] == bundle.evidence_digest


def test_smoke_artifact_digest_detects_tampering(tmp_path: Path) -> None:
    result = run_harness_once(
        baseline_sha=BASELINE,
        smoke_repeat_count=2,
        probe_runner=_probe_runner(tmp_path),
    )
    artifact = smoke_artifact(
        bundle=result.bundle,
        repeat_digests=(result.bundle.evidence_digest, result.bundle.evidence_digest),
    )
    assert_bundle_digest(artifact["bundle"])
    artifact["bundle"]["harness_status"] = "FAIL"
    with pytest.raises(EvidenceValidationError, match="digest mismatch"):
        assert_bundle_digest(artifact["bundle"])


def test_canonical_json_is_order_independent_and_rejects_nan() -> None:
    assert canonical_json_bytes({"b": 2, "a": 1}) == canonical_json_bytes({"a": 1, "b": 2})
    with pytest.raises(ValueError):
        canonical_json_bytes({"not_evidence": float("nan")})


def test_verify_cli_accepts_self_consistent_bootstrap_artifact(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result = run_harness_once(
        baseline_sha=BASELINE,
        smoke_repeat_count=2,
        probe_runner=_probe_runner(tmp_path),
    )
    artifact = smoke_artifact(
        bundle=result.bundle,
        repeat_digests=(result.bundle.evidence_digest, result.bundle.evidence_digest),
    )
    evidence_path = tmp_path / "evidence.json"
    evidence_path.write_bytes(canonical_json_bytes(artifact) + b"\n")

    exit_code = main(
        [
            "verify",
            "--input",
            str(evidence_path),
            "--expected-baseline",
            BASELINE,
        ]
    )
    assert exit_code == 0
    output = json.loads(capsys.readouterr().out)
    assert output["verification"] == "PASS"
    assert output["capability_statuses"] == {"C1": "PASS", "C2": "BLOCKED", "C3": "PASS"}
