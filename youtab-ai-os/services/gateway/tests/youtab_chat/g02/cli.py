"""Command-line interface for the WP-G-02 deterministic smoke harness."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Mapping

from .harness import run_deterministic_smoke, smoke_artifact
from .models import (
    SHA40_RE,
    C2AdmissionEvidence,
    EvidenceStatus,
    EvidenceValidationError,
    assert_bundle_digest,
    canonical_json_bytes,
    require_mapping,
    require_sequence,
)


def _baseline_sha(value: str) -> str:
    normalized = value.strip().lower()
    if SHA40_RE.fullmatch(normalized) is None:
        raise argparse.ArgumentTypeError("baseline SHA must be a full lowercase 40-hex Git SHA")
    return normalized


def _repeat_count(value: str) -> int:
    try:
        count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("repeat count must be an integer") from exc
    if count < 2 or count > 10:
        raise argparse.ArgumentTypeError("repeat count must be between 2 and 10")
    return count


def _write_atomic(path: Path, payload: Mapping[str, object]) -> None:
    """Write evidence atomically and fsync both file and containing directory."""

    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = canonical_json_bytes(payload) + b"\n"
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
        if hasattr(os, "O_DIRECTORY"):
            directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def _read_json_object(path: Path, *, context: str) -> Mapping[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise EvidenceValidationError(f"cannot read {context}: {exc}") from exc
    return require_mapping(value, context=context)


def run_command(args: argparse.Namespace) -> int:
    manifest = None
    if args.c2_evidence is not None:
        manifest = C2AdmissionEvidence.from_path(args.c2_evidence)
    bundle, repeat_digests = run_deterministic_smoke(
        baseline_sha=args.baseline_sha,
        repeat_count=args.repeat,
        c2_manifest=manifest,
    )
    artifact = smoke_artifact(bundle=bundle, repeat_digests=repeat_digests)
    _write_atomic(args.output, artifact)
    print(canonical_json_bytes(artifact).decode("utf-8"))
    return 0


def verify_command(args: argparse.Namespace) -> int:
    artifact = _read_json_object(args.input, context="smoke artifact")
    expected_keys = {
        "artifact_schema_version",
        "deterministic_rerun",
        "repeat_digests",
        "bundle",
    }
    actual_keys = set(artifact)
    if actual_keys != expected_keys:
        raise EvidenceValidationError(
            f"artifact schema mismatch; missing={sorted(expected_keys - actual_keys)!r} "
            f"unknown={sorted(actual_keys - expected_keys)!r}"
        )
    if artifact["artifact_schema_version"] != "wp-g02-smoke-artifact/1.0":
        raise EvidenceValidationError("unsupported smoke artifact schema")
    if artifact["deterministic_rerun"] != "PASS":
        raise EvidenceValidationError("deterministic_rerun must be PASS")

    repeat_digests = require_sequence(artifact["repeat_digests"], context="repeat_digests")
    if len(repeat_digests) < 2 or len(set(repeat_digests)) != 1:
        raise EvidenceValidationError("artifact must contain at least two identical repeat digests")
    bundle = require_mapping(artifact["bundle"], context="bundle")
    assert_bundle_digest(bundle)
    if repeat_digests[0] != bundle["evidence_digest"]:
        raise EvidenceValidationError("repeat digest does not match embedded bundle digest")
    if bundle.get("baseline_sha") != args.expected_baseline:
        raise EvidenceValidationError(
            f"baseline mismatch: expected={args.expected_baseline} actual={bundle.get('baseline_sha')}"
        )
    if bundle.get("harness_status") != EvidenceStatus.PASS.value:
        raise EvidenceValidationError("harness_status must be PASS")

    capabilities = require_sequence(bundle.get("capabilities"), context="bundle.capabilities")
    statuses: dict[str, object] = {}
    for item in capabilities:
        capability = require_mapping(item, context="capability")
        statuses[str(capability.get("capability_id"))] = capability.get("status")
    if statuses != {"C1": "PASS", "C2": "BLOCKED", "C3": "PASS"} and not args.allow_c2_pass:
        raise EvidenceValidationError(
            "bootstrap smoke must report exactly C1=PASS, C2=BLOCKED, C3=PASS; "
            f"actual={statuses!r}"
        )
    if args.allow_c2_pass and statuses.get("C2") not in {"PASS", "BLOCKED"}:
        raise EvidenceValidationError(f"invalid C2 status: {statuses.get('C2')!r}")

    print(
        json.dumps(
            {
                "verification": "PASS",
                "baseline_sha": args.expected_baseline,
                "evidence_digest": bundle["evidence_digest"],
                "capability_statuses": statuses,
            },
            sort_keys=True,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tests.youtab_chat.g02",
        description="Fail-closed P1-S3 / WP-G-02 C1/C2/C3 evidence harness",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="execute deterministic real smoke probes")
    run_parser.add_argument("--baseline-sha", required=True, type=_baseline_sha)
    run_parser.add_argument("--repeat", default=2, type=_repeat_count)
    run_parser.add_argument("--output", required=True, type=Path)
    run_parser.add_argument(
        "--c2-evidence",
        type=Path,
        help="optional strict WP-C2-A/B/C evidence; omission keeps current C2 BLOCKED",
    )
    run_parser.set_defaults(handler=run_command)

    verify_parser = subparsers.add_parser("verify", help="verify an emitted artifact and digest")
    verify_parser.add_argument("--input", required=True, type=Path)
    verify_parser.add_argument("--expected-baseline", required=True, type=_baseline_sha)
    verify_parser.add_argument(
        "--allow-c2-pass",
        action="store_true",
        help="allow verified current C2 evidence; bootstrap CI intentionally omits this",
    )
    verify_parser.set_defaults(handler=verify_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except EvidenceValidationError as exc:
        print(f"WP-G-02 EVIDENCE FAILURE: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"WP-G-02 I/O FAILURE: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":  # pragma: no cover - exercised via package entrypoint
    raise SystemExit(main())
