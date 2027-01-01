"""The ADR-0068 Memory Claims evidence gate must stay blocking and real-infra.

Written as a pytest-free ``unittest.TestCase`` (like its ci_hardening siblings) so
it runs under BOTH the "CI workflow policy guard" (`unittest discover`, minimal
toolchain — no pytest) and the pytest backend suite.

Two independent proofs:

1. *Policy*: the ``memory-claims-evidence`` job exists in ``ci.yml``, is not
   ``continue-on-error`` and does not swallow failure with ``|| true``, requires
   real PostgreSQL and real Qdrant in REQUIRED mode, runs the whole
   ``tests/memory_claims`` suite to a JUnit report, and validates that report with
   ``scripts/validate_memory_claims_evidence.py``.
2. *Behaviour*: the validator passes only when every mandatory node is present and
   passed; a single ABSENT or SKIPPED required node makes it fail. At least one
   required node is a real PostgreSQL proof and at least one a real Qdrant proof,
   so a run that never reached that infra fails.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

_GATEWAY_ROOT = Path(__file__).resolve().parents[2]
_REPO_ROOT = _GATEWAY_ROOT.parents[1]
_CI_YAML = _REPO_ROOT / ".github" / "workflows" / "ci.yml"
_VALIDATOR = _REPO_ROOT / "scripts" / "validate_memory_claims_evidence.py"
_JOB = "memory-claims-evidence"


def _job() -> dict:
    data = yaml.safe_load(_CI_YAML.read_text(encoding="utf-8"))
    jobs = data["jobs"]
    assert _JOB in jobs, f"ci.yml is missing the blocking job {_JOB!r}"
    return jobs[_JOB]


def _load_validator():
    spec = importlib.util.spec_from_file_location("_mc_evidence_validator", _VALIDATOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _junit(outcomes: dict[str, str]) -> str:
    root = ET.Element("testsuite", {"name": "mc", "tests": str(len(outcomes))})
    for node, result in outcomes.items():
        path, name = node.split("::", 1)
        classname = path[:-3].replace("/", ".") if path.endswith(".py") else path
        case = ET.SubElement(root, "testcase", {"classname": classname, "name": name})
        if result == "skipped":
            ET.SubElement(case, "skipped")
        elif result == "failed":
            ET.SubElement(case, "failure")
    return ET.tostring(root, encoding="unicode")


class MemoryClaimsEvidenceGate(unittest.TestCase):
    def test_job_is_blocking_not_advisory(self) -> None:
        job = _job()
        self.assertIn(job.get("continue-on-error"), (None, False))
        body = yaml.safe_dump(job)
        self.assertNotIn("|| true", body)
        self.assertNotIn("|| :", body)

    def test_job_requires_real_postgresql(self) -> None:
        job = _job()
        env = job.get("env", {})
        self.assertEqual(str(env.get("YOUTAB_REQUIRE_MEMORY_CLAIMS_PG")), "1")
        dsn = env.get("MEMORY_CLAIMS_TEST_DATABASE_URL") or env.get("TEST_DATABASE_URL") or ""
        self.assertTrue(dsn.startswith("postgresql://"))
        self.assertIn("postgres", job.get("services", {}))

    def test_job_requires_real_qdrant(self) -> None:
        job = _job()
        env = job.get("env", {})
        self.assertEqual(str(env.get("YOUTAB_REQUIRE_MEMORY_CLAIMS_QDRANT")), "1")
        self.assertTrue((env.get("MEMORY_CLAIMS_QDRANT_TEST_URL") or "").startswith("http"))
        self.assertIn("qdrant", job.get("services", {}))

    def test_job_runs_the_suite_and_validates_the_report(self) -> None:
        body = yaml.safe_dump(_job())
        self.assertIn("tests/memory_claims", body)
        self.assertIn("--junitxml", body)
        self.assertIn("validate_memory_claims_evidence.py", body)

    def test_validator_self_test_passes(self) -> None:
        self.assertEqual(_load_validator().self_test(), [])

    def test_required_nodes_include_real_pg_and_qdrant(self) -> None:
        backends = {backend for _id, _cat, backend, _node in _load_validator().REQUIRED}
        self.assertIn("postgresql", backends)
        self.assertIn("qdrant", backends)

    def test_validator_passes_a_complete_report(self) -> None:
        validator = _load_validator()
        passing = {node: "passed" for *_head, node in validator.REQUIRED}
        with tempfile.TemporaryDirectory() as d:
            report = Path(d) / "ok.xml"
            report.write_text(_junit(passing), encoding="utf-8")
            self.assertEqual(validator.validate(str(report)), [])

    def test_validator_fails_a_skipped_pg_proof(self) -> None:
        validator = _load_validator()
        outcomes = {node: "passed" for *_head, node in validator.REQUIRED}
        pg_node = next(
            node for _id, _cat, backend, node in validator.REQUIRED if backend == "postgresql"
        )
        outcomes[pg_node] = "skipped"
        with tempfile.TemporaryDirectory() as d:
            report = Path(d) / "skipped.xml"
            report.write_text(_junit(outcomes), encoding="utf-8")
            problems = validator.validate(str(report))
        self.assertTrue(any(pg_node in p and p.startswith("SKIPPED") for p in problems))

    def test_validator_fails_an_absent_node(self) -> None:
        validator = _load_validator()
        outcomes = {node: "passed" for *_head, node in validator.REQUIRED}
        outcomes.pop(next(iter(outcomes)))
        with tempfile.TemporaryDirectory() as d:
            report = Path(d) / "absent.xml"
            report.write_text(_junit(outcomes), encoding="utf-8")
            problems = validator.validate(str(report))
        self.assertTrue(any(p.startswith("ABSENT") for p in problems))


if __name__ == "__main__":
    unittest.main()
