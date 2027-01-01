"""The real-Engine harness must never self-assert Owner approval (Owner blocker 6).

These prove the admission GATE without needing a live model, PostgreSQL or Qdrant:
with no Owner-authored routable admission receipt, the harness STOPS and requests
the exact Owner action, records NO governance state, and never runs a fake or
labels the run complete. This is the behavioural guarantee that the previous
self-admitting harness violated.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_HARNESS_PATH = (
    Path(__file__).resolve().parents[4] / "scripts" / "memory_claims_real_engine_harness.py"
)
_SPEC = importlib.util.spec_from_file_location("_adr0068_real_engine_harness", _HARNESS_PATH)
assert _SPEC is not None and _SPEC.loader is not None
harness = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(harness)


def test_run_without_journal_env_stops_and_requests(monkeypatch):
    monkeypatch.delenv("ENGINE_ACTIVATION_JOURNAL", raising=False)
    out = harness.run(journal_path=None)
    assert out["status"] == harness.STATUS_BLOCKED
    # The exact Owner action is surfaced — and it is the OWNER's action, not the
    # harness's: it records the seven states under OWNER_IDENTITY, which the harness
    # itself never does.
    assert "owner_action" in out
    assert "svc.record(" in out["owner_action"]
    assert "OWNER_IDENTITY" in out["owner_action"]


def test_run_with_empty_journal_blocks_and_writes_no_record(tmp_path, monkeypatch):
    journal = tmp_path / "disposable_journal.jsonl"
    journal.write_text("", encoding="utf-8")  # an empty (un-attested) receipt
    monkeypatch.setenv("ENGINE_ACTIVATION_JOURNAL", str(journal))

    out = harness.run(journal_path=str(journal))

    # Not routable -> BLOCKED (or PREREQUISITE_UNMET if the registry is unavailable),
    # never MEASURED. Crucially, the harness wrote NOTHING to the journal: it did not
    # self-admit.
    assert out["status"] in (harness.STATUS_BLOCKED, harness.STATUS_PREREQ_UNMET)
    assert out["status"] != harness.STATUS_MEASURED
    assert (
        journal.read_text(encoding="utf-8") == ""
    ), "harness wrote a governance record (self-admit!)"


def test_admission_status_is_read_only(tmp_path):
    journal = tmp_path / "j.jsonl"
    journal.write_text("", encoding="utf-8")
    before = journal.read_text(encoding="utf-8")
    st = harness.admission_status(str(journal))
    assert st["routable"] is False
    assert journal.read_text(encoding="utf-8") == before  # never writes


def test_owner_action_targets_a_disposable_journal_not_production():
    text = harness.owner_action_text("/tmp/disposable_evidence_journal.jsonl")
    assert "DISPOSABLE" in text
    assert "NEVER the production" in text
    assert harness.ENGINE_ID in text


@pytest.mark.parametrize("cmd", ["prepare", "run"])
def test_cli_never_returns_success_when_blocked(cmd, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ENGINE_ACTIVATION_JOURNAL", raising=False)
    rc = harness.main(["harness", cmd])
    # prepare is allowed to succeed (it only prepares); run must NOT report success
    # while blocked.
    if cmd == "run":
        assert rc == 3
    out = capsys.readouterr().out
    assert "svc.record(" in out  # the exact Owner action is always surfaced
