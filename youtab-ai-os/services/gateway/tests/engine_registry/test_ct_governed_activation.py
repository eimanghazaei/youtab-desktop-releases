"""Contract tests — governed activation cannot be short-circuited.

The control this protects: WP-06 forbids an engine claiming authorization,
credentials, evaluation or admission by file edit. Activation therefore has
to be an attested, audited, reversible transition — and a single "on" switch
must not be able to invent the other six facts.
"""

from __future__ import annotations

import pytest
from app.engine_registry.activation import (
    ActivationError,
    EngineActivationService,
    GovernanceState,
)
from app.engine_registry.contracts import OWNER_IDENTITY

K3 = "moonshot.kimi_k3"
OTHER = "moonshot.kimi_k2_7_code"
ALL_STATES = list(GovernanceState)


@pytest.fixture
def svc(tmp_path):
    return EngineActivationService(journal_path=tmp_path / "journal.jsonl")


def _full_activation(svc, engine_id=K3):
    """Walk the whole governed sequence in prerequisite order."""
    for state, ev in [
        (GovernanceState.OWNER_AUTHORIZATION, "owner/kimi-activation-2026-07-26"),
        (GovernanceState.CREDENTIAL_INSTALLATION, "container/MOONSHOT_API_KEY present"),
        (GovernanceState.EVALUATION, "probe/models-200-and-native-streaming"),
        (GovernanceState.RUNTIME_ACTIVATION, "deploy/eca29e8"),
        (GovernanceState.ROUTE_ELIGIBILITY, "owner/route-eligibility"),
        (GovernanceState.PRODUCTION_ADMISSION, "owner/production-admission"),
        (GovernanceState.ENABLED, "owner/enable"),
    ]:
        svc.record(engine_id=engine_id, state=state, actor=OWNER_IDENTITY, evidence_ref=ev)


def test_ct_deny_by_default_on_an_empty_journal(tmp_path):
    """No attestation anywhere -> nothing routable. The default must be deny."""
    svc = EngineActivationService(journal_path=tmp_path / "empty.jsonl")
    assert svc.records() == []
    assert svc.routable_engine_ids() == set()
    for state, held in svc.effective_states(K3).items():
        assert held is False, f"{state.value} must default to denied"


def test_ct_enable_alone_does_not_make_an_engine_routable(svc):
    """The core anti-collapse property."""
    with pytest.raises(ActivationError) as e:
        svc.record(
            engine_id=K3,
            state=GovernanceState.ENABLED,
            actor=OWNER_IDENTITY,
            evidence_ref="owner/just-turn-it-on",
        )
    assert "requires" in str(e.value)
    assert svc.is_routable(K3) is False


def test_ct_every_state_is_recorded_independently(svc):
    _full_activation(svc)
    states = svc.effective_states(K3)
    assert all(states[s] for s in ALL_STATES)
    assert len(states) == 7, "seven states must remain independently represented"


def test_ct_full_sequence_makes_exactly_one_engine_routable(svc):
    _full_activation(svc, K3)
    assert svc.is_routable(K3) is True
    assert svc.is_routable(OTHER) is False, "activating one engine must not activate another"
    assert svc.routable_engine_ids() == {K3}


def test_ct_non_owner_is_refused(svc):
    with pytest.raises(ActivationError, match="not the Owner"):
        svc.record(
            engine_id=K3,
            state=GovernanceState.OWNER_AUTHORIZATION,
            actor="someone-else",
            evidence_ref="x",
        )


def test_ct_unknown_engine_is_refused(svc):
    """Identity comes from WP-06; the journal cannot invent an engine."""
    with pytest.raises(ActivationError, match="unknown engine_id"):
        svc.record(
            engine_id="moonshot.not_a_real_engine",
            state=GovernanceState.OWNER_AUTHORIZATION,
            actor=OWNER_IDENTITY,
            evidence_ref="x",
        )


def test_ct_evidence_reference_is_required(svc):
    with pytest.raises(ActivationError, match="evidence_ref is required"):
        svc.record(
            engine_id=K3,
            state=GovernanceState.OWNER_AUTHORIZATION,
            actor=OWNER_IDENTITY,
            evidence_ref="   ",
        )


@pytest.mark.parametrize("leaky", ["api_key=abc123", "Bearer sk-xyz", "secret=hunter2"])
def test_ct_evidence_reference_may_not_embed_a_credential(svc, leaky):
    """A09: the journal records a pointer to evidence, never the evidence."""
    with pytest.raises(ActivationError, match="must not embed a credential"):
        svc.record(
            engine_id=K3,
            state=GovernanceState.OWNER_AUTHORIZATION,
            actor=OWNER_IDENTITY,
            evidence_ref=leaky,
        )


def test_ct_revocation_is_immediate_and_reversible(svc):
    _full_activation(svc)
    assert svc.is_routable(K3) is True
    svc.revoke(
        engine_id=K3,
        state=GovernanceState.PRODUCTION_ADMISSION,
        actor=OWNER_IDENTITY,
        reason="rollback drill",
    )
    assert svc.is_routable(K3) is False, "revoking one state must pull the engine"
    # ...and re-attesting restores it, without unwinding the others.
    svc.record(
        engine_id=K3,
        state=GovernanceState.PRODUCTION_ADMISSION,
        actor=OWNER_IDENTITY,
        evidence_ref="owner/re-admit",
    )
    assert svc.is_routable(K3) is True


def test_ct_journal_is_append_only(svc):
    _full_activation(svc)
    before = len(svc.records())
    svc.revoke(
        engine_id=K3,
        state=GovernanceState.ENABLED,
        actor=OWNER_IDENTITY,
        reason="audit trail check",
    )
    after = svc.records()
    assert len(after) == before + 1, "revocation must append, never delete"
    assert after[-1].value is False
    assert after[-1].actor == OWNER_IDENTITY
    assert after[-1].recorded_at


def test_ct_corrupt_journal_line_never_grants_state(svc):
    """Fail closed: an unparsable record must not be read as an attestation."""
    _full_activation(svc)
    with svc.journal_path.open("a", encoding="utf-8") as fh:
        fh.write("{not json\n")
    assert svc.is_routable(K3) is True  # valid records still fold
    svc.journal_path.write_text("{not json\n", encoding="utf-8")
    assert svc.is_routable(K3) is False  # nothing valid -> denied


def test_ct_prerequisite_order_is_enforced_for_each_state(svc):
    """Each state refuses until its own prerequisites are attested."""
    svc.record(
        engine_id=K3,
        state=GovernanceState.OWNER_AUTHORIZATION,
        actor=OWNER_IDENTITY,
        evidence_ref="owner/auth",
    )
    for premature in (
        GovernanceState.EVALUATION,
        GovernanceState.RUNTIME_ACTIVATION,
        GovernanceState.ROUTE_ELIGIBILITY,
        GovernanceState.PRODUCTION_ADMISSION,
        GovernanceState.ENABLED,
    ):
        with pytest.raises(ActivationError):
            svc.record(
                engine_id=K3,
                state=premature,
                actor=OWNER_IDENTITY,
                evidence_ref="owner/premature",
            )


def test_ct_registry_file_is_never_mutated_by_activation(svc):
    """The WP-06 artifact must stay byte-identical through a full activation."""
    from pathlib import Path

    import app.engine_registry.registry as reg_mod

    registry_file = Path(reg_mod.__file__).with_name("registry.v1.json")
    before = registry_file.read_bytes()
    _full_activation(svc)
    assert registry_file.read_bytes() == before, "activation must not edit the registry"


# ---------------------------------------------------------------------------
# Durability. The journal is the ONLY record that an engine passed the seven
# governance states, so losing it silently un-admits a live engine.
# ---------------------------------------------------------------------------


def test_ct_default_journal_is_outside_the_image_tree(monkeypatch):
    """The regression: the old default sat under app/, i.e. in the image layer.

    `docker compose up -d --build` therefore discarded every attestation and a
    routable engine became unroutable with no error and no log.
    """
    monkeypatch.delenv("ENGINE_ACTIVATION_JOURNAL", raising=False)
    svc = EngineActivationService()
    assert (
        svc.is_durable()
    ), f"default journal {svc.journal_path} lives in the image and will not survive a rebuild"
    assert "/app/var/governance/" in str(svc.journal_path)


def test_ct_journal_inside_the_image_is_reported_as_not_durable(monkeypatch):
    """The guard must actually detect the bad configuration."""
    import app.engine_registry.activation as mod

    bad = mod._IMAGE_TREE / "core" / "engine_activation_journal.jsonl"
    monkeypatch.setenv("ENGINE_ACTIVATION_JOURNAL", str(bad))
    assert EngineActivationService().is_durable() is False


def test_ct_attestations_survive_a_new_service_instance(tmp_path):
    """Process restart / container recreate: a fresh instance re-reads the file."""
    path = tmp_path / "journal.jsonl"
    _full_activation(EngineActivationService(journal_path=path))
    assert EngineActivationService(journal_path=path).is_routable(K3) is True
    # ...and repeatedly, as after several restarts.
    for _ in range(3):
        fresh = EngineActivationService(journal_path=path)
        assert fresh.routable_engine_ids() == {K3}


def test_ct_only_the_activated_engine_survives_a_restart(tmp_path):
    """Durability must not resurrect engines that were never attested."""
    path = tmp_path / "journal.jsonl"
    _full_activation(EngineActivationService(journal_path=path), K3)
    assert EngineActivationService(journal_path=path).routable_engine_ids() == {K3}
    assert EngineActivationService(journal_path=path).is_routable(OTHER) is False


def test_ct_revocation_also_survives_a_restart(tmp_path):
    """A pulled engine must stay pulled after a rebuild, not silently return."""
    path = tmp_path / "journal.jsonl"
    svc = EngineActivationService(journal_path=path)
    _full_activation(svc)
    svc.revoke(
        engine_id=K3,
        state=GovernanceState.PRODUCTION_ADMISSION,
        actor=OWNER_IDENTITY,
        reason="incident",
    )
    assert EngineActivationService(journal_path=path).is_routable(K3) is False


def test_ct_missing_journal_directory_is_created_on_first_write(tmp_path):
    """First activation after a fresh volume mount must not fail."""
    path = tmp_path / "nested" / "dir" / "journal.jsonl"
    assert not path.parent.exists()
    _full_activation(EngineActivationService(journal_path=path))
    assert path.exists()
    assert EngineActivationService(journal_path=path).is_routable(K3) is True


def test_ct_production_compose_mounts_the_journal_on_a_named_volume():
    """Config proof, not inference: the volume and env var must both exist."""
    import pathlib

    import app.engine_registry.activation as mod

    repo_root = pathlib.Path(mod.__file__).resolve().parents[4]
    compose = (repo_root / "docker-compose.production.yml").read_text(encoding="utf-8")
    assert "gateway_governance:/app/var/governance" in compose, "volume not mounted"
    assert "ENGINE_ACTIVATION_JOURNAL:" in compose, "env var not passed to the gateway"
    assert "/app/var/governance/engine_activation_journal.jsonl" in compose
    # And the named volume must be declared, or the mount is a bind to nothing.
    assert "\n  gateway_governance:" in compose, "named volume not declared"
