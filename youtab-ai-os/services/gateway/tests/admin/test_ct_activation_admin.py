"""Contract tests — the Owner console can admit an engine, and only the Owner.

What these are guarding, stated once:

Every write in :mod:`app.admin.activation_service` is a call into the governed
activation journal. The value of that design is entirely in the word *same* — if
the HTTP path could do anything the CLI refuses, the CLI's rules would be
decoration. So the tests below are mostly about REFUSALS, and each one asserts
that the console inherits a specific refusal rather than reimplementing it.

The journal is redirected to a temp file for every test, so nothing here can
touch a real deployment's audit trail.
"""

from __future__ import annotations

import pytest
from app.admin import activation_service as svc
from app.engine_registry.activation import EngineActivationService, GovernanceState
from app.engine_registry.contracts import OWNER_IDENTITY

#: Two engines WP-06 defines. Chosen because they differ in the one dimension
#: the console must report separately from admission: k3 is text-only, and the
#: engine behind the vision tier declares an image modality.
#:
#: The vision engine changed identity on 2026-08-08 when Z.AI was
#: decommissioned; the property under test did not. What matters is that the
#: console reports capability independently of admission, and that stays true
#: whoever supplies the eyes.
TEXT_ENGINE = "moonshot.kimi_k3"
VISION_ENGINE = "openai.gpt_4o"

ORDER = [
    GovernanceState.OWNER_AUTHORIZATION,
    GovernanceState.CREDENTIAL_INSTALLATION,
    GovernanceState.EVALUATION,
    GovernanceState.RUNTIME_ACTIVATION,
    GovernanceState.ROUTE_ELIGIBILITY,
    GovernanceState.PRODUCTION_ADMISSION,
    GovernanceState.ENABLED,
]


@pytest.fixture(autouse=True)
def journal(tmp_path, monkeypatch):
    """Redirect the append-only journal. Never touches a real one."""
    path = tmp_path / "activation.jsonl"
    monkeypatch.setenv("ENGINE_ACTIVATION_JOURNAL", str(path))
    return path


def _attest_all(engine_id: str) -> None:
    for state in ORDER:
        svc.attest(
            engine_id=engine_id,
            state=state.value,
            evidence_ref=f"probe/{state.value}",
            reason="",
            actor="owner@youtab.io",
            apply=True,
        )


# ---------------------------------------------------------------------------
# Reads.
# ---------------------------------------------------------------------------


def test_ct_a_fresh_engine_reports_all_seven_states_missing() -> None:
    """Deny by default, and say WHICH attestations are absent.

    "not routable" on its own is the answer that sends an operator to SSH. The
    breakdown is what makes the console usable instead of merely informative.
    """
    result = svc.engine_activation(TEXT_ENGINE)
    assert result["routable"] is False
    assert len(result["states"]) == 7
    assert set(result["missing_for_routable"]) == {s.value for s in GovernanceState}


def test_ct_an_unknown_engine_is_refused_not_invented() -> None:
    """The journal cannot add an engine; WP-06 is the only identity authority."""
    with pytest.raises(svc.ActivationAdminError):
        svc.engine_activation("acme.not-a-real-engine")


def test_ct_the_overview_reports_capability_beside_admission() -> None:
    """The two independent reasons an engine will not answer, side by side.

    They are constantly mistaken for each other: an engine can pass all seven
    states and still refuse a picture. A console that showed only admission
    would send the Owner to attest states that were never the problem — which
    is exactly what happened when image turns were being refused.
    """
    engines = {e["engine_id"]: e for e in svc.activation_overview()["engines"]}

    assert engines[TEXT_ENGINE]["supports_image"] is False
    assert engines[VISION_ENGINE]["supports_image"] is True
    # Capability is independent of admission: neither is admitted here, and the
    # image-capable one still reports that it can see.
    assert engines[TEXT_ENGINE]["routable"] is False
    assert engines[VISION_ENGINE]["routable"] is False


def test_ct_the_overview_never_claims_an_engine_it_cannot_route() -> None:
    """`routable` in the overview must agree with the journal, engine by engine."""
    _attest_all(TEXT_ENGINE)
    truth = EngineActivationService().routable_engine_ids()
    for engine in svc.activation_overview()["engines"]:
        assert engine["routable"] is (engine["engine_id"] in truth), engine["engine_id"]


# ---------------------------------------------------------------------------
# Writes — and the refusals they inherit.
# ---------------------------------------------------------------------------


def test_ct_preview_does_not_write() -> None:
    """`apply=False` runs every check and touches nothing.

    The preview is the write's own validation stopping one line short of the
    file. A console that previewed with weaker rules than it applies would
    teach the operator the wrong thing about what is allowed.
    """
    result = svc.attest(
        engine_id=TEXT_ENGINE,
        state=GovernanceState.OWNER_AUTHORIZATION.value,
        evidence_ref="owner/probe",
        reason="",
        actor="owner@youtab.io",
        apply=False,
    )
    assert result["applied"] is False
    assert result["activation"]["routable"] is False
    assert (
        EngineActivationService().effective_states(TEXT_ENGINE)[GovernanceState.OWNER_AUTHORIZATION]
        is False
    )


def test_ct_prerequisite_order_is_enforced_through_the_console() -> None:
    """Enabling cannot be used as a shortcut past evaluation.

    This is the property the seven-state design exists for, and the console
    must not be a way around it. Refused for the same reason and with the same
    message as the CLI, because it is the same call.
    """
    with pytest.raises(svc.ActivationAdminError) as excinfo:
        svc.attest(
            engine_id=TEXT_ENGINE,
            state=GovernanceState.ENABLED.value,
            evidence_ref="owner/enable",
            reason="",
            actor="owner@youtab.io",
            apply=True,
        )
    assert "requires" in str(excinfo.value)


def test_ct_a_pasted_credential_in_the_evidence_field_is_refused() -> None:
    """A09: the journal records a POINTER to evidence, never the evidence.

    Append-only means a credential landing here could never be removed without
    abandoning the audit trail, so it is refused before the write rather than
    cleaned up after it.
    """
    for leaky in ("api_key=sk-abc123", "Bearer sk-abc123", "secret=hunter2"):
        with pytest.raises(svc.ActivationAdminError) as excinfo:
            svc.attest(
                engine_id=TEXT_ENGINE,
                state=GovernanceState.OWNER_AUTHORIZATION.value,
                evidence_ref=leaky,
                reason="",
                actor="owner@youtab.io",
                apply=True,
            )
        assert "credential" in str(excinfo.value)


def test_ct_an_empty_evidence_reference_is_refused() -> None:
    """An attestation without evidence is an assertion, not a record."""
    with pytest.raises(svc.ActivationAdminError):
        svc.attest(
            engine_id=TEXT_ENGINE,
            state=GovernanceState.OWNER_AUTHORIZATION.value,
            evidence_ref="   ",
            reason="",
            actor="owner@youtab.io",
            apply=True,
        )


def test_ct_an_unknown_state_name_is_refused_with_the_legal_set() -> None:
    """A typo must fail loudly and say what was expected."""
    with pytest.raises(svc.ActivationAdminError) as excinfo:
        svc.attest(
            engine_id=TEXT_ENGINE,
            state="enabled_maybe",
            evidence_ref="owner/x",
            reason="",
            actor="owner@youtab.io",
            apply=True,
        )
    assert "owner_authorization" in str(excinfo.value)


def test_ct_all_seven_attestations_make_an_engine_routable() -> None:
    """The whole point: the console can put an engine into production."""
    _attest_all(TEXT_ENGINE)
    assert svc.engine_activation(TEXT_ENGINE)["routable"] is True
    assert EngineActivationService().is_routable(TEXT_ENGINE) is True


def test_ct_revocation_takes_effect_at_once_and_keeps_the_history() -> None:
    """Pulling an engine must never require unwinding the states above it.

    A rollback that needs paperwork is a rollback nobody performs during an
    incident. And the record survives: revocation appends, it does not delete.
    """
    _attest_all(TEXT_ENGINE)
    before = len(EngineActivationService().records())

    svc.revoke(
        engine_id=TEXT_ENGINE,
        state=GovernanceState.PRODUCTION_ADMISSION.value,
        reason="incident",
        actor="owner@youtab.io",
        apply=True,
    )

    assert svc.engine_activation(TEXT_ENGINE)["routable"] is False
    records = EngineActivationService().records()
    assert len(records) == before + 1, "revocation must APPEND, never rewrite"
    assert records[-1].value is False


def test_ct_revocation_preview_leaves_the_engine_serving() -> None:
    """Previewing a rollback must not perform it."""
    _attest_all(TEXT_ENGINE)
    result = svc.revoke(
        engine_id=TEXT_ENGINE,
        state=GovernanceState.ENABLED.value,
        reason="checking",
        actor="owner@youtab.io",
        apply=False,
    )
    assert result["applied"] is False
    assert EngineActivationService().is_routable(TEXT_ENGINE) is True


def test_ct_the_journal_records_the_owner_not_the_console_session() -> None:
    """A console session is not authority.

    ``actor`` is carried for the log line, but what reaches the append-only
    record is the Owner identity the journal itself validates. If a future edit
    let a session identity through, the audit trail would start naming whoever
    happened to be signed in rather than the authority that permits the change.
    """
    _attest_all(TEXT_ENGINE)
    for record in EngineActivationService().records():
        assert record.actor == OWNER_IDENTITY
