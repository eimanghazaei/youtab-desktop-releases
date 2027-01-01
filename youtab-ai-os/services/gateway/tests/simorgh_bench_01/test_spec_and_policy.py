"""Spec/policy validity + dataset-manifest integrity for SIMORGH-BENCH-01.

Runs WITHOUT any real backend: pure file + registry validation.
"""

from __future__ import annotations

import json
from pathlib import Path

from simorgh_bench_01.harness import areas as areas_mod
from simorgh_bench_01.harness import datasets as datasets_mod

_BENCH_ROOT = Path(datasets_mod.__file__).resolve().parent.parent


def _policy() -> dict:
    return json.loads((_BENCH_ROOT / "policy.json").read_text(encoding="utf-8"))


def test_policy_json_parses_and_has_required_sections():
    policy = _policy()
    for key in (
        "policy_version",
        "frozen_baseline",
        "synthetic_only",
        "datasets",
        "outcome_definitions",
        "measurable_now_areas",
        "blocked_areas",
        "comparison_rules",
        "observability_contract",
        "status_this_pass",
    ):
        assert key in policy, f"policy.json missing required section {key!r}"
    assert policy["frozen_baseline"]["short_sha"] == "5019eb41"
    assert policy["status_this_pass"].startswith("IMPLEMENTED_NOT_PROVEN")


def test_policy_areas_match_registry_exactly():
    """The policy's declared areas must equal the harness registry — no drift."""
    policy = _policy()
    assert set(policy["measurable_now_areas"]) == set(areas_mod.MEASURABLE_AREA_IDS)
    policy_blocked = {b["area_id"] for b in policy["blocked_areas"]}
    assert policy_blocked == set(areas_mod.BLOCKED_AREA_IDS)


def test_outcome_definitions_cover_every_run_outcome():
    policy = _policy()
    defs = policy["outcome_definitions"]
    for name in ("success", "failure", "timeout", "cancellation", "retry", "not_run", "blocked"):
        assert defs.get(name), f"missing outcome definition {name!r}"


def test_observability_contract_lists_scale01_metrics():
    policy = _policy()
    expected = set(policy["observability_contract"]["expected_metrics"])
    assert "youtab_llm_ttft_seconds" in expected
    assert "youtab_llm_tokens_total" in expected


def test_spec_md_exists_and_names_the_baseline():
    spec = (_BENCH_ROOT / "SPEC.md").read_text(encoding="utf-8")
    assert "SIMORGH-BENCH-01" in spec
    assert "5019eb41" in spec
    assert "IMPLEMENTED_NOT_PROVEN" in spec


def test_area_registry_has_no_duplicate_ids():
    mapping = areas_mod.by_id()
    assert len(mapping) == len(areas_mod.ALL_AREAS)
    assert len(areas_mod.MEASURABLE_NOW_AREAS) == 13
    assert len(areas_mod.BLOCKED_AREAS) == 4


def test_datasets_match_pinned_hashes():
    """On-disk datasets must match the pinned manifest hashes (fail-closed)."""
    verified = datasets_mod.verify_datasets()
    assert set(verified) == set(datasets_mod.DATASET_FILES)


def test_dataset_hash_drift_is_detected(tmp_path, monkeypatch):
    """A mutated dataset must fail verification rather than pass silently."""
    real = datasets_mod.datasets_dir()
    shadow = tmp_path / "datasets"
    shadow.mkdir()
    for name in datasets_mod.DATASET_FILES:
        (shadow / name).write_bytes((real / name).read_bytes())
    (shadow / "manifest.json").write_bytes((real / "manifest.json").read_bytes())
    # Corrupt one dataset file.
    (shadow / "chat_prompts.jsonl").write_text('{"id": "tampered"}\n', encoding="utf-8")

    monkeypatch.setattr(datasets_mod, "datasets_dir", lambda: shadow)
    try:
        datasets_mod.verify_datasets()
    except datasets_mod.DatasetError as exc:
        assert "chat_prompts.jsonl" in str(exc)
    else:  # pragma: no cover - a drift must be detected
        raise AssertionError("dataset drift was not detected")


def test_synthetic_datasets_contain_no_real_pii_markers():
    """Cheap guard: synthetic emails use the reserved .invalid TLD only."""
    users = datasets_mod.load_synthetic_users()
    for u in users["users"]:
        assert u["email"].endswith(".invalid"), u["email"]
    assert users["synthetic_only"] is True
