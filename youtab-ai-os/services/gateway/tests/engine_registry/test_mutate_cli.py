"""The governed mutation command.

Adding an engine used to mean hand-editing a 600-line JSON file whose canonical
form is a Pydantic dump — so a two-row addition produced a 597-line diff, and a
rewritten neighbour inside it was invisible. These tests pin the three
properties that make the command safe to use instead: it refuses more than it
accepts, it reports what changed in records rather than lines, and a write that
is interrupted leaves the previous Registry intact.

The corruption test is the load-bearing one. If the Registry fails to parse,
engine selection stops for every tenant, so "the write crashed halfway" must be
survivable rather than merely unlikely.
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest
from app.engine_registry.contracts import MutationAction, RegistryContractError
from app.engine_registry.mutate import (
    MutationCommandError,
    main,
    run_mutation,
    semantic_diff,
    write_atomically,
)
from app.engine_registry.registry import (
    REGISTRY_PATH,
    VersionedEngineRegistry,
    canonical_registry_bytes,
)


@pytest.fixture
def registry_copy(tmp_path: Path) -> Path:
    """A throwaway Registry. No test may touch the real one."""
    target = tmp_path / "registry.v1.json"
    shutil.copy(REGISTRY_PATH, target)
    return target


def _new_provider(provider_id: str = "fixture-provider") -> dict:
    """A provider id that will never be real.

    It used to default to "deepseek", chosen when DeepSeek was hypothetical.
    Once DeepSeek was actually registered, upserting this fixture over the
    real record contradicted its engines' authorization and every test here
    failed at once. A fixture must not squat on a name the product may take.
    """

    return {
        "provider_id": provider_id,
        "display_name": provider_id,
        "provider_type": "external",
        "authorization": {
            "status": "unauthorized",
            "owner_identity": None,
            "authorization_ref": None,
            "authorized_at": None,
        },
        "disclosure": {
            "complete": False,
            "provider_processing": "external processing; attestation pending",
            "data_egress": True,
            "endpoint_and_subprocessor": "not recorded",
            "residency": "not recorded",
            "retention": "not recorded",
            "training_on_inputs": "not recorded",
            "evidence_refs": [],
        },
        "provenance": {
            "source": "owner_control_plane",
            "source_ref": "owner/test-provider",
            "recorded_at": "2026-08-01T00:00:00Z",
        },
        "legacy_projection": None,
    }


def _bump(version: str) -> str:
    """A version strictly greater than `version`.

    Derived from the artifact rather than hardcoded. Every governed mutation
    raises the Registry version, so a literal would fail the next time
    inventory legitimately changed — a test asserting the calendar rather than
    the behaviour. Registering DeepSeek moved the Registry from 1.1.0 to 1.2.2
    and broke every literal in this file, which is how the smell was found.
    """
    major, minor, patch = (int(part) for part in version.split("."))
    return f"{major}.{minor}.{patch + 1}"


def _next(path: Path) -> str:
    """The next legal version for the Registry currently at `path`."""
    return _bump(VersionedEngineRegistry.load(path=path).snapshot.registry_version)


def _apply(path: Path, **kwargs):
    defaults = dict(
        path=path,
        action=MutationAction.UPSERT_PROVIDER,
        next_version=_next(path),
        audit_ref="owner/test-provider",
        record=_new_provider(),
        retire_engine_id=None,
        apply=True,
    )
    defaults.update(kwargs)
    return run_mutation(**defaults)


# ----------------------------------------------------------------- dry run


def test_a_dry_run_reports_the_change_and_writes_nothing(registry_copy):
    """The default posture. Writing must be the verb you have to type."""
    before = registry_copy.read_bytes()
    diff = _apply(registry_copy, apply=False)
    assert diff["applied"] is False
    assert diff["providers"]["added"] == ["fixture-provider"]
    assert registry_copy.read_bytes() == before, "a dry run touched the file"


def test_a_dry_run_and_a_real_run_report_the_same_change(registry_copy):
    """Otherwise the preview is not a preview."""
    preview = _apply(registry_copy, apply=False)
    committed = _apply(registry_copy, apply=True)
    preview.pop("applied"), committed.pop("applied")
    assert preview == committed


# -------------------------------------------------------------- semantic diff


def test_the_diff_names_records_and_certifies_that_nothing_else_moved(registry_copy):
    diff = _apply(registry_copy)
    assert diff["providers"]["added"] == ["fixture-provider"]
    assert diff["providers"]["modified"] == []
    assert diff["providers"]["removed"] == []
    assert diff["engines"] == {"added": [], "removed": [], "modified": []}
    assert diff["purely_additive"] is True
    assert diff["unrelated_records_preserved"] is True
    assert diff["revision"][1] == diff["revision"][0] + 1


def test_the_diff_refuses_to_call_an_overwrite_additive(registry_copy):
    """upsert on an EXISTING id is a modification, and must read as one.

    This is the failure the line diff hid: replacing a live provider looks
    identical to adding a new one until something says which it was.
    """
    existing = _new_provider("moonshot")
    existing["display_name"] = "renamed"
    # Moonshot's engines are legacy_unverified, and the contract rejects an
    # Engine/Provider authorization contradiction — so an overwrite must keep
    # the provider's own state consistent to isolate what is under test here.
    existing["authorization"]["status"] = "legacy_unverified"
    diff = _apply(registry_copy, record=existing, apply=False)
    assert diff["providers"]["modified"] == ["moonshot"]
    assert diff["providers"]["added"] == []
    assert diff["purely_additive"] is False
    assert diff["unrelated_records_preserved"] is False


def test_every_unrelated_record_is_byte_identical_after_a_write(registry_copy):
    before = VersionedEngineRegistry.load(path=registry_copy)
    frozen = {e.engine_id: e.model_dump(mode="json") for e in before.snapshot.engines}
    _apply(registry_copy)
    after = VersionedEngineRegistry.load(path=registry_copy)
    for engine in after.snapshot.engines:
        if engine.engine_id in frozen:
            assert (
                engine.model_dump(mode="json") == frozen[engine.engine_id]
            ), f"{engine.engine_id} changed during an unrelated mutation"


# ------------------------------------------------------------------ refusals


def test_a_stale_revision_is_refused(registry_copy):
    """Two people editing the same Registry must not silently clobber."""
    _apply(registry_copy, record=_new_provider("first"))
    # A second mutation prepared from the ORIGINAL file, now one revision behind.
    stale = VersionedEngineRegistry.load(path=REGISTRY_PATH)
    from app.engine_registry.mutate import build_mutation

    mutation = build_mutation(
        registry=stale,
        action=MutationAction.UPSERT_PROVIDER,
        next_version=_next(registry_copy),
        audit_ref="owner/second",
        provider=_new_provider("second"),
    )
    current = VersionedEngineRegistry.load(path=registry_copy)
    with pytest.raises(RegistryContractError, match="stale"):
        current.apply_mutation(mutation)


def test_a_version_that_does_not_increase_is_refused(registry_copy):
    current = VersionedEngineRegistry.load(path=registry_copy).snapshot.registry_version
    before = registry_copy.read_bytes()
    with pytest.raises(MutationCommandError, match="must increase"):
        _apply(registry_copy, next_version=current)
    assert registry_copy.read_bytes() == before, "a refused mutation wrote anyway"


def test_an_invalid_record_is_refused_before_any_write(registry_copy):
    """Validation precedes the write; a bad record cannot half-land."""
    before = registry_copy.read_bytes()
    broken = _new_provider()
    broken["authorization"]["status"] = "owner_authorized"  # not in the enum
    with pytest.raises(MutationCommandError, match="not valid"):
        _apply(registry_copy, record=broken)
    assert registry_copy.read_bytes() == before


def test_retiring_an_unknown_engine_is_refused(registry_copy):
    before = registry_copy.read_bytes()
    with pytest.raises(MutationCommandError, match="unknown Engine"):
        _apply(
            registry_copy,
            action=MutationAction.RETIRE_ENGINE,
            record=None,
            retire_engine_id="does.not.exist",
        )
    assert registry_copy.read_bytes() == before


def test_retiring_disables_without_deleting_the_record(registry_copy):
    """Evidence is not erased. A retired engine stays auditable."""
    diff = _apply(
        registry_copy,
        action=MutationAction.RETIRE_ENGINE,
        record=None,
        retire_engine_id="ollama.mistral_7b",
    )
    assert diff["engines"]["removed"] == []
    assert diff["engines"]["modified"] == ["ollama.mistral_7b"]
    after = VersionedEngineRegistry.load(path=registry_copy)
    retired = [e for e in after.snapshot.engines if e.engine_id == "ollama.mistral_7b"][0]
    assert retired.enabled is False
    assert tuple(retired.approved_routes) == ()


# ------------------------------------------------------- interrupted writes


def test_an_interrupted_write_leaves_the_previous_registry_intact(registry_copy):
    """The load-bearing test.

    A truncating write that dies halfway leaves a Registry that cannot parse,
    and engine selection stops for every tenant. Simulated by failing inside
    the write, then proving the file still loads and still says what it said.
    """
    before_bytes = registry_copy.read_bytes()
    before = VersionedEngineRegistry.load(path=registry_copy)

    class Boom(Exception):
        pass

    def exploding_write(path, payload):
        # Get as far as a real implementation would before dying: the temp file
        # exists and holds bytes, and only the rename has not happened.
        partial = path.parent / ".registry-partial.tmp"
        partial.write_bytes(payload[: len(payload) // 2])
        raise Boom("killed mid-write")

    import app.engine_registry.mutate as mutate

    original = mutate.write_atomically
    mutate.write_atomically = exploding_write
    try:
        with pytest.raises(Boom):
            _apply(registry_copy)
    finally:
        mutate.write_atomically = original

    assert registry_copy.read_bytes() == before_bytes, "the Registry was damaged"
    after = VersionedEngineRegistry.load(path=registry_copy)
    assert after.snapshot.revision == before.snapshot.revision
    assert len(after.snapshot.engines) == len(before.snapshot.engines)


def test_a_failed_atomic_write_removes_its_temp_file(tmp_path, monkeypatch):
    """A litter of half-written temp files is its own hazard."""
    target = tmp_path / "file.json"
    target.write_bytes(b"original")

    class Boom(Exception):
        pass

    # Inject at the shared boundary so both Windows and POSIX exercise cleanup.
    def exploding_replace(src, dst):
        raise Boom("rename failed")

    monkeypatch.setattr("app.engine_registry.mutate._replace_registry", exploding_replace)
    with pytest.raises(Boom):
        write_atomically(target, b"new content")


    assert target.read_bytes() == b"original"
    assert not list(tmp_path.glob(".registry-*.tmp")), "a temp file was left behind"


def test_a_successful_write_is_canonical_and_reloadable(registry_copy):
    """Bytes on disk must be exactly what the contract would produce."""
    _apply(registry_copy)
    reloaded = VersionedEngineRegistry.load(path=registry_copy)
    assert registry_copy.read_bytes() == canonical_registry_bytes(reloaded.snapshot)


def test_the_digest_chain_advances(registry_copy):
    before = VersionedEngineRegistry.load(path=registry_copy)
    _apply(registry_copy)
    after = VersionedEngineRegistry.load(path=registry_copy)
    assert after.snapshot.previous_digest != before.snapshot.previous_digest
    assert after.snapshot.previous_digest is not None


# ---------------------------------------------------------------- no secrets


def test_the_command_never_emits_a_secret(registry_copy, capsys):
    exit_code = main(
        [
            "upsert_provider",
            "--next-version",
            _next(registry_copy),
            "--audit-ref",
            "owner/test-provider",
            "--registry",
            str(registry_copy),
        ]
        + ["--record", str(_write_record(registry_copy.parent))]
    )
    out = capsys.readouterr()
    blob = out.out + out.err
    assert exit_code == 0
    for forbidden in ("API_KEY", "sk-", "Authorization", "api.deepseek.com"):
        assert forbidden not in blob


def _write_record(directory: Path) -> Path:
    path = directory / "record.json"
    path.write_text(json.dumps(_new_provider()))
    return path


def test_the_cli_defaults_to_a_dry_run(registry_copy, capsys):
    before = registry_copy.read_bytes()
    code = main(
        [
            "upsert_provider",
            "--next-version",
            _next(registry_copy),
            "--audit-ref",
            "owner/test-provider",
            "--registry",
            str(registry_copy),
            "--record",
            str(_write_record(registry_copy.parent)),
        ]
    )
    assert code == 0
    assert registry_copy.read_bytes() == before
    assert "dry run" in capsys.readouterr().err


def test_the_cli_reports_a_refusal_without_a_traceback(registry_copy, capsys):
    code = main(
        [
            "upsert_provider",
            "--next-version",
            "0.0.1",  # lower than current
            "--audit-ref",
            "owner/test-provider",
            "--registry",
            str(registry_copy),
            "--record",
            str(_write_record(registry_copy.parent)),
            "--apply",
        ]
    )
    assert code == 1
    assert "refused:" in capsys.readouterr().err
    assert copy  # keeps the import meaningful for the fixture helpers
