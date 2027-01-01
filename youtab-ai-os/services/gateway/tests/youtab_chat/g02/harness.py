"""Executable C1/C2/C3 smoke harness for P1-S3 / WP-G-02.

The harness executes the existing Layer-1 acceptance tests in isolated pytest
subprocesses.  It never imports or invokes an engine SDK directly.  C2 is
evaluated against the current binding definition and remains BLOCKED unless a
strict WP-C2-A -> WP-C2-B -> WP-C2-C evidence manifest is supplied.

The historical HTTP-501 test remains a valuable Layer-1 regression guard, but
its success cannot promote current C2 to PASS.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Protocol, Sequence

from .models import (
    CANONICAL_CHAT_CONTRACT,
    CURRENT_C2_DEFINITION,
    AssertionEvidence,
    C2AdmissionEvidence,
    CapabilityEvidence,
    EvidenceBundleStub,
    EvidenceStatus,
    EvidenceValidationError,
    ProbeEvidence,
    sha256_text,
)

MAX_CAPTURE_BYTES = 64 * 1024
DEFAULT_TIMEOUT_SECONDS = 240

C1_TEST_PATH = "tests/youtab_chat/test_acceptance_c1_multi_file.py"
C2_LEGACY_GUARD_PATH = "tests/youtab_chat/test_acceptance_c2_heavy_route_501.py"
C3_TEST_PATH = "tests/youtab_chat/test_acceptance_c3_streaming.py"

C2_BLOCKERS = (
    "WP-C2-A: Model Gateway sole-ingress implementation plus both named boundary tests",
    "WP-C2-B: independently admitted non-default Engine Profile through another conformant adapter",
    "WP-C2-C: execution through the canonical Chat contract and evidence-finalized closure",
)


class CompletedProcessLike(Protocol):
    returncode: int
    stdout: str
    stderr: str


CommandRunner = Callable[..., CompletedProcessLike]


@dataclass(frozen=True, slots=True)
class HarnessRun:
    """One complete G.2 run and its deterministic bundle."""

    bundle: EvidenceBundleStub
    c2_manifest_digest: str | None


def _gateway_root_from_module() -> Path:
    # .../services/gateway/tests/youtab_chat/g02/harness.py -> gateway
    return Path(__file__).resolve().parents[3]


def _normalize_capture(value: str, *, gateway_root: Path) -> tuple[str, bool]:
    """Normalize platform/path noise and cap evidence size deterministically."""

    normalized = value.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace(str(gateway_root), "<GATEWAY_ROOT>")
    normalized = normalized.replace(str(gateway_root).replace("\\", "/"), "<GATEWAY_ROOT>")
    normalized = "\n".join(line.rstrip() for line in normalized.split("\n")).strip()
    encoded = normalized.encode("utf-8")
    if len(encoded) <= MAX_CAPTURE_BYTES:
        return normalized, False
    clipped = encoded[:MAX_CAPTURE_BYTES].decode("utf-8", errors="ignore")
    return clipped + "\n<OUTPUT_TRUNCATED>", True


class PytestProbeRunner:
    """Run allow-listed pytest files without a shell or production network call."""

    _ALLOWLIST = frozenset({C1_TEST_PATH, C2_LEGACY_GUARD_PATH, C3_TEST_PATH})

    def __init__(
        self,
        *,
        gateway_root: Path | None = None,
        command_runner: CommandRunner = subprocess.run,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self.gateway_root = (gateway_root or _gateway_root_from_module()).resolve()
        self.command_runner = command_runner
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.timeout_seconds = timeout_seconds

    def run(self, *, probe_id: str, purpose: str, test_path: str) -> ProbeEvidence:
        if test_path not in self._ALLOWLIST:
            raise EvidenceValidationError(f"test path is not allow-listed: {test_path}")
        absolute_test = self.gateway_root / test_path
        if not absolute_test.is_file():
            return self._missing_test_probe(probe_id, purpose, test_path)

        command = (
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--disable-warnings",
            "--no-header",
            "--no-summary",
            test_path,
        )
        environment = os.environ.copy()
        environment.update(
            {
                "PYTHONHASHSEED": "0",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
        )
        try:
            completed = self.command_runner(
                list(command),
                cwd=self.gateway_root,
                env=environment,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_seconds,
                check=False,
                shell=False,
            )
            stdout, stdout_truncated = _normalize_capture(
                completed.stdout or "", gateway_root=self.gateway_root
            )
            stderr, stderr_truncated = _normalize_capture(
                completed.stderr or "", gateway_root=self.gateway_root
            )
            status = EvidenceStatus.PASS if completed.returncode == 0 else EvidenceStatus.FAIL
            exit_code: int | None = int(completed.returncode)
            detail = (
                "pytest exited successfully" if status is EvidenceStatus.PASS else "pytest failed"
            )
        except subprocess.TimeoutExpired as exc:
            raw_stdout = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            raw_stderr = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or "")
            )
            stdout, stdout_truncated = _normalize_capture(
                raw_stdout, gateway_root=self.gateway_root
            )
            stderr, stderr_truncated = _normalize_capture(
                raw_stderr, gateway_root=self.gateway_root
            )
            status = EvidenceStatus.FAIL
            exit_code = None
            detail = f"pytest exceeded the {self.timeout_seconds}s timeout"

        return ProbeEvidence(
            probe_id=probe_id,
            purpose=purpose,
            status=status,
            command=("python",) + command[1:],
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            stdout_sha256=sha256_text(stdout),
            stderr_sha256=sha256_text(stderr),
            output_truncated=stdout_truncated or stderr_truncated,
            assertions=(
                AssertionEvidence(
                    assertion_id=f"{probe_id}.pytest_exit_zero",
                    status=status,
                    expected="exit_code=0",
                    actual=f"exit_code={exit_code}",
                    detail=detail,
                ),
            ),
        )

    @staticmethod
    def _missing_test_probe(probe_id: str, purpose: str, test_path: str) -> ProbeEvidence:
        message = f"allow-listed test file not found: {test_path}"
        return ProbeEvidence(
            probe_id=probe_id,
            purpose=purpose,
            status=EvidenceStatus.FAIL,
            command=("python", "-m", "pytest", test_path),
            exit_code=None,
            stdout="",
            stderr=message,
            stdout_sha256=sha256_text(""),
            stderr_sha256=sha256_text(message),
            output_truncated=False,
            assertions=(
                AssertionEvidence(
                    assertion_id=f"{probe_id}.test_file_exists",
                    status=EvidenceStatus.FAIL,
                    expected="present",
                    actual="missing",
                    detail=message,
                ),
            ),
        )


def _capability_from_probe(
    *, capability_id: str, definition: str, probe: ProbeEvidence, limitations: Sequence[str] = ()
) -> CapabilityEvidence:
    return CapabilityEvidence(
        capability_id=capability_id,
        definition=definition,
        status=probe.status,
        probes=(probe,),
        assertions=probe.assertions,
        limitations=tuple(limitations),
    )


def evaluate_c2(
    *,
    baseline_sha: str,
    legacy_guard: ProbeEvidence,
    manifest: C2AdmissionEvidence | None,
) -> CapabilityEvidence:
    """Evaluate current C2 without confusing the Layer-1 501 guard for C2."""

    base_assertions = (
        AssertionEvidence(
            assertion_id="C2.current_definition_bound",
            status=EvidenceStatus.PASS,
            expected=CURRENT_C2_DEFINITION,
            actual=CURRENT_C2_DEFINITION,
            detail="Register R5 binding retained without weakening",
        ),
        AssertionEvidence(
            assertion_id="C2.legacy_501_is_regression_guard_only",
            status=EvidenceStatus.PASS,
            expected="never closes current C2",
            actual="excluded from current C2 promotion",
            detail=f"legacy guard status={legacy_guard.status.value}",
        ),
    )

    if manifest is None:
        return CapabilityEvidence(
            capability_id="C2",
            definition=CURRENT_C2_DEFINITION,
            status=EvidenceStatus.BLOCKED,
            probes=(legacy_guard,),
            assertions=base_assertions
            + (
                AssertionEvidence(
                    assertion_id="C2.ordered_admission_evidence_present",
                    status=EvidenceStatus.BLOCKED,
                    expected="verified WP-C2-A -> WP-C2-B -> WP-C2-C evidence",
                    actual="no C2 evidence manifest supplied",
                    detail="fail-closed bootstrap state; no engine connection attempted",
                ),
            ),
            blocked_by=C2_BLOCKERS,
            limitations=(
                "P1-S3 creates a runnable verifier only; it does not implement or execute C2",
                "HTTP 501 proves the legacy non-fallback boundary, not current C2",
            ),
        )

    baseline_match = manifest.baseline_sha == baseline_sha
    assertions = base_assertions + (
        AssertionEvidence(
            assertion_id="C2.evidence_baseline_matches",
            status=EvidenceStatus.PASS if baseline_match else EvidenceStatus.FAIL,
            expected=baseline_sha,
            actual=manifest.baseline_sha,
            detail="prevents evidence from a different source state closing this run",
        ),
        AssertionEvidence(
            assertion_id="C2.gateway_named_tests_pass",
            status=EvidenceStatus.PASS,
            expected="both mandatory sole-ingress tests PASS",
            actual=", ".join(f"{name}={status}" for name, status in manifest.named_gateway_tests),
        ),
        AssertionEvidence(
            assertion_id="C2.independent_profile_and_adapter_admitted",
            status=EvidenceStatus.PASS,
            expected="non-default profile and another conformant adapter",
            actual=(
                f"profile={manifest.non_default_engine_profile_id}; "
                f"adapter={manifest.conformant_adapter_id}"
            ),
        ),
        AssertionEvidence(
            assertion_id="C2.canonical_chat_execution_pass",
            status=EvidenceStatus.PASS,
            expected=f"PASS through {CANONICAL_CHAT_CONTRACT}",
            actual=(
                f"{manifest.canonical_chat_execution_status} through "
                f"{manifest.canonical_chat_contract}"
            ),
        ),
    )
    status = EvidenceStatus.PASS if baseline_match else EvidenceStatus.FAIL
    return CapabilityEvidence(
        capability_id="C2",
        definition=CURRENT_C2_DEFINITION,
        status=status,
        probes=(legacy_guard,),
        assertions=assertions,
        limitations=(
            "This verifier validates supplied evidence; gate closure still requires the Register's two-stage evidence cycle",
        ),
    )


def run_harness_once(
    *,
    baseline_sha: str,
    smoke_repeat_count: int,
    c2_manifest: C2AdmissionEvidence | None = None,
    probe_runner: PytestProbeRunner | None = None,
) -> HarnessRun:
    """Execute C1, the legacy C2 boundary guard, and C3 exactly once."""

    runner = probe_runner or PytestProbeRunner()
    c1_probe = runner.run(
        probe_id="C1.acceptance",
        purpose="multi-file canonical Chat acceptance and no-content-inline boundary",
        test_path=C1_TEST_PATH,
    )
    c2_legacy_probe = runner.run(
        probe_id="C2.legacy_layer1_501_guard",
        purpose="legacy non-default route does not silently fall back to Ollama",
        test_path=C2_LEGACY_GUARD_PATH,
    )
    c3_probe = runner.run(
        probe_id="C3.acceptance",
        purpose="canonical SSE framing, termination, and persistence ordering",
        test_path=C3_TEST_PATH,
    )

    c1 = _capability_from_probe(
        capability_id="C1",
        definition="canonical Chat accepts multiple FileRef values without inlining file content",
        probe=c1_probe,
        limitations=("file-content project intelligence remains outside Layer 1",),
    )
    c2 = evaluate_c2(
        baseline_sha=baseline_sha,
        legacy_guard=c2_legacy_probe,
        manifest=c2_manifest,
    )
    c3 = _capability_from_probe(
        capability_id="C3",
        definition="canonical Chat emits deterministic multi-frame SSE and persists after done=true",
        probe=c3_probe,
        limitations=(
            "production-engine timing is explicitly outside P1-S3; this smoke uses the deterministic existing mock executor",
        ),
    )

    harness_status = EvidenceStatus.PASS
    if c1.status is not EvidenceStatus.PASS or c3.status is not EvidenceStatus.PASS:
        harness_status = EvidenceStatus.FAIL
    if c2_legacy_probe.status is not EvidenceStatus.PASS:
        harness_status = EvidenceStatus.FAIL
    if c2.status is EvidenceStatus.FAIL:
        harness_status = EvidenceStatus.FAIL

    bundle = EvidenceBundleStub(
        baseline_sha=baseline_sha,
        harness_status=harness_status,
        capabilities=(c1, c2, c3),
        smoke_repeat_count=smoke_repeat_count,
        limitations=(
            "No production engine or provider connection is permitted or attempted",
            "No Chat route, backend, persistence contract, or product source is modified",
            "C2 remains BLOCKED unless exact ordered A/B/C evidence is independently supplied",
            "EvidenceBundle is a bounded G.2 stub; WP-G-01 owns the platform-wide canonical schema",
        ),
    )
    manifest_digest = None
    if c2_manifest is not None:
        from .models import sha256_json

        manifest_digest = sha256_json(c2_manifest.to_semantic_dict())
    return HarnessRun(bundle=bundle, c2_manifest_digest=manifest_digest)


def run_deterministic_smoke(
    *,
    baseline_sha: str,
    repeat_count: int,
    c2_manifest: C2AdmissionEvidence | None = None,
    probe_runner_factory: Callable[[], PytestProbeRunner] = PytestProbeRunner,
) -> tuple[EvidenceBundleStub, tuple[str, ...]]:
    """Run the harness repeatedly and reject any semantic divergence."""

    if repeat_count < 2 or repeat_count > 10:
        raise EvidenceValidationError("repeat_count must be between 2 and 10")
    runs = tuple(
        run_harness_once(
            baseline_sha=baseline_sha,
            smoke_repeat_count=repeat_count,
            c2_manifest=c2_manifest,
            probe_runner=probe_runner_factory(),
        )
        for _ in range(repeat_count)
    )
    digests = tuple(run.bundle.evidence_digest for run in runs)
    if len(set(digests)) != 1:
        raise EvidenceValidationError(
            "deterministic smoke failed; semantic digests differ: " + ", ".join(digests)
        )
    bundle = runs[0].bundle
    if bundle.harness_status is not EvidenceStatus.PASS:
        raise EvidenceValidationError(
            f"harness self-test failed with status {bundle.harness_status.value}"
        )
    return bundle, digests


def smoke_artifact(
    *, bundle: EvidenceBundleStub, repeat_digests: Sequence[str]
) -> dict[str, object]:
    """Build the deterministic, self-verifying CI artifact."""

    return {
        "artifact_schema_version": "wp-g02-smoke-artifact/1.0",
        "deterministic_rerun": "PASS" if len(set(repeat_digests)) == 1 else "FAIL",
        "repeat_digests": list(repeat_digests),
        "bundle": bundle.to_dict(),
    }
