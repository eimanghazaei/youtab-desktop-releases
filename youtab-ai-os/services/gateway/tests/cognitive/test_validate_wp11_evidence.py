"""Scope H self-tests — prove the WP-11 evidence validator FAILS CLOSED.

The validator's job is to block a stale or unbacked claim. These tests confirm it
actually rejects each drift class: a missing/renamed scenario, a wrong test class,
a mocked internal component, missing real-PostgreSQL evidence, a missing final-state
or side-effect-count assertion, a forbidden skip/xfail marker, and a stale Alembic
head. If the validator ever stops rejecting these, this suite goes red.
"""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

_GATEWAY_ROOT = Path(__file__).resolve().parents[2]
_VALIDATOR_PATH = _GATEWAY_ROOT / "scripts" / "validate_wp11_evidence.py"
_ARTIFACT_PATH = _GATEWAY_ROOT / "docs" / "progress" / "WP11_ACT_VERIFY_EVIDENCE.json"

_spec = importlib.util.spec_from_file_location("wp11_validator", _VALIDATOR_PATH)
_mod = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(_mod)
validate = _mod.validate
EvidenceInvalid = _mod.EvidenceInvalid


@pytest.fixture
def artifact():
    return json.loads(_ARTIFACT_PATH.read_text())


def _write(tmp_path: Path, data: dict) -> Path:
    p = tmp_path / "artifact.json"
    p.write_text(json.dumps(data))
    return p


def test_baseline_passes(tmp_path, artifact):
    # The real artifact validates against the real repo (no Alembic head check here).
    msg = validate(_write(tmp_path, artifact), _GATEWAY_ROOT, check_alembic=False)
    assert msg.startswith("WP11-EVIDENCE OK")


def test_fails_on_missing_scenario(tmp_path, artifact):
    d = copy.deepcopy(artifact)
    d["authoritative_full_iterate_requirements"]["required_scenarios"].append(
        "test_scenario_that_does_not_exist"
    )
    with pytest.raises(EvidenceInvalid, match="missing scenario"):
        validate(_write(tmp_path, d), _GATEWAY_ROOT, check_alembic=False)


def test_fails_on_wrong_test_class(tmp_path, artifact):
    # A unit module reclassified as full-iterate lacks .iterate() → rejected.
    d = copy.deepcopy(artifact)
    d["test_modules"]["tests/cognitive/test_wp11_act_evidence.py"]["class"] = "full-iterate"
    with pytest.raises(EvidenceInvalid, match="missing required token"):
        validate(_write(tmp_path, d), _GATEWAY_ROOT, check_alembic=False)


def test_fails_on_mocked_internal_component(tmp_path, artifact):
    # Tighten a class rule to forbid a token that IS present → the must_not_contain
    # guard (which blocks MagicMock/unittest.mock) fires.
    d = copy.deepcopy(artifact)
    d["test_class_rules"]["adversarial"]["must_not_contain"] = ["import"]
    with pytest.raises(EvidenceInvalid, match="forbidden token"):
        validate(_write(tmp_path, d), _GATEWAY_ROOT, check_alembic=False)


def test_fails_on_missing_postgresql_evidence(tmp_path, artifact):
    # A module reclassified real-postgresql that has no DATABASE_URL gate → rejected.
    d = copy.deepcopy(artifact)
    d["test_modules"]["tests/cognitive/test_wp11_act_evidence.py"]["class"] = "real-postgresql"
    with pytest.raises(EvidenceInvalid, match="missing required token 'DATABASE_URL'"):
        validate(_write(tmp_path, d), _GATEWAY_ROOT, check_alembic=False)


def test_fails_on_missing_final_state_or_side_effect_proof(tmp_path, artifact):
    # Point the authoritative full-iterate module at one that lacks the side-effect
    # counter / final-decision proof → rejected (a lower module cannot satisfy it).
    d = copy.deepcopy(artifact)
    d["authoritative_full_iterate_module"] = "tests/cognitive/test_wp11_effect_bridge_pg.py"
    with pytest.raises(EvidenceInvalid, match="final-state / side-effect-count|missing 'sum"):
        validate(_write(tmp_path, d), _GATEWAY_ROOT, check_alembic=False)


def test_fails_on_forbidden_skip_marker(tmp_path, artifact):
    # If any module carried an xfail/skip, it would be rejected — proven by forbidding
    # a token every module contains.
    d = copy.deepcopy(artifact)
    d["forbidden_markers"] = ["def test_"]
    with pytest.raises(EvidenceInvalid, match="forbidden marker"):
        validate(_write(tmp_path, d), _GATEWAY_ROOT, check_alembic=False)


def test_fails_on_reduced_test_count(tmp_path, artifact):
    d = copy.deepcopy(artifact)
    d["test_modules"]["tests/cognitive/test_wp11_bridge_durability_pg.py"]["min_tests"] = 9999
    with pytest.raises(EvidenceInvalid, match="but only"):
        validate(_write(tmp_path, d), _GATEWAY_ROOT, check_alembic=False)


def test_fails_on_stale_alembic_head(tmp_path, artifact):
    d = copy.deepcopy(artifact)
    d["single_alembic_head"] = "0000_not_the_real_head"
    with pytest.raises(EvidenceInvalid, match="head"):
        validate(_write(tmp_path, d), _GATEWAY_ROOT, check_alembic=True)


def test_fails_on_missing_invariant(tmp_path, artifact):
    d = copy.deepcopy(artifact)
    d["fail_closed_invariants"].append(
        {"id": "bogus", "where": "app/cognitive/loop/runner.py", "must_contain": "ZZZ_NOT_PRESENT"}
    )
    with pytest.raises(EvidenceInvalid, match="absent from"):
        validate(_write(tmp_path, d), _GATEWAY_ROOT, check_alembic=False)
