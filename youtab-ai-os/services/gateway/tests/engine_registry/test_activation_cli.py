"""The governed activation command.

Attesting the seven governance states used to mean pasting a heredoc into
``docker compose exec`` on a production host — an operation with no dry run, no
diff, no refusal an operator could read, and no record of what was *intended*
as opposed to what ran. It also happens to be the operation that decides
:meth:`is_routable`, and therefore which engines serve traffic.

These tests pin the properties that make the command safe to use instead of
that heredoc: it previews by default, it refuses more than it accepts, every
refusal arrives as one readable line rather than a traceback, it shows an
operator *where in the seven-state ladder* a refused transition is standing,
and it has no path — none, by any flag — that removes a journal record.

The redaction tests are the load-bearing ones for A09. The journal is
append-only and predates the guard that keeps credentials out of it, so a
reader that faithfully echoed what it found would leak on precisely the records
the guard exists to catch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
from app.engine_registry.activation import (
    ActivationError,
    EngineActivationService,
    GovernanceState,
    TransitionRecord,
)
from app.engine_registry.activation_mutate import (
    REDACTED,
    ActivationCommandError,
    build_parser,
    main,
    prerequisite_chain,
    render_chain,
    run_show,
    run_transition,
    unsupported_states,
)
from app.engine_registry.contracts import OWNER_IDENTITY

K3 = "moonshot.kimi_k3"
OTHER = "moonshot.kimi_k2_7_code"
ALL_STATES = list(GovernanceState)

#: The governed sequence, in prerequisite order, with the evidence an operator
#: would actually cite. Mirrors the fixture in test_ct_governed_activation.py.
SEQUENCE = [
    (GovernanceState.OWNER_AUTHORIZATION, "owner/kimi-activation-2026-07-26"),
    (GovernanceState.CREDENTIAL_INSTALLATION, "container/MOONSHOT key present"),
    (GovernanceState.EVALUATION, "probe/models-200-and-native-streaming"),
    (GovernanceState.RUNTIME_ACTIVATION, "deploy/eca29e8"),
    (GovernanceState.ROUTE_ELIGIBILITY, "owner/route-eligibility"),
    (GovernanceState.PRODUCTION_ADMISSION, "owner/production-admission"),
    (GovernanceState.ENABLED, "owner/enable"),
]


@pytest.fixture
def journal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A throwaway journal. No test may touch a real one.

    The env var is redirected too: a test that forgot ``--journal`` would
    otherwise fall through to the production default, and a *passing* test that
    wrote to the real audit trail is the worst possible outcome here.
    """
    path = tmp_path / "journal.jsonl"
    monkeypatch.setenv("ENGINE_ACTIVATION_JOURNAL", str(path))
    return path


def _service(journal: Path) -> EngineActivationService:
    return EngineActivationService(journal_path=journal)


def _attest(
    journal: Path,
    state: GovernanceState,
    *,
    engine_id: str = K3,
    evidence: str = "owner/evidence",
    reason: str | None = None,
    apply: bool = False,
) -> int:
    argv = [
        "attest",
        "--engine-id",
        engine_id,
        "--state",
        state.value,
        "--evidence-ref",
        evidence,
        "--journal",
        str(journal),
    ]
    if reason is not None:
        argv += ["--reason", reason]
    if apply:
        argv.append("--apply")
    return main(argv)


def _revoke(
    journal: Path,
    state: GovernanceState,
    *,
    engine_id: str = K3,
    reason: str = "rollback drill",
    apply: bool = False,
) -> int:
    argv = [
        "revoke",
        "--engine-id",
        engine_id,
        "--state",
        state.value,
        "--reason",
        reason,
        "--journal",
        str(journal),
    ]
    if apply:
        argv.append("--apply")
    return main(argv)


def _activate(journal: Path, engine_id: str = K3) -> None:
    """Walk the whole ladder THROUGH THE COMMAND, not around it."""
    for state, evidence in SEQUENCE:
        code = _attest(journal, state, engine_id=engine_id, evidence=evidence, apply=True)
        assert code == 0, f"{state.value} was refused"


def _help(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    with pytest.raises(SystemExit) as exit_info:
        main([*argv, "--help"])
    assert exit_info.value.code == 0
    return capsys.readouterr().out


# ----------------------------------------------------------------- dry run


def test_a_dry_run_reports_the_transition_and_writes_nothing(journal):
    """The default posture. Writing must be the verb you have to type."""
    report = run_transition(
        service=_service(journal),
        engine_id=K3,
        state=GovernanceState.OWNER_AUTHORIZATION,
        evidence_ref="owner/auth",
        reason="",
        value=True,
        apply=False,
    )
    assert report["applied"] is False
    assert report["states_after"]["owner_authorization"] is True
    assert not journal.exists(), "a dry run created the journal"


def test_a_dry_run_and_a_real_run_report_the_same_transition(journal):
    """Otherwise the preview is not a preview."""
    kwargs = {
        "service": _service(journal),
        "engine_id": K3,
        "state": GovernanceState.OWNER_AUTHORIZATION,
        "evidence_ref": "owner/auth",
        "reason": "",
        "value": True,
    }
    preview = run_transition(**kwargs, apply=False)
    committed = run_transition(**kwargs, apply=True)
    preview.pop("applied"), committed.pop("applied")
    assert preview == committed


def test_the_cli_defaults_to_a_dry_run(journal, capsys):
    assert _attest(journal, GovernanceState.OWNER_AUTHORIZATION) == 0
    assert not journal.exists()
    assert "dry run" in capsys.readouterr().err


def test_apply_is_what_writes(journal):
    assert _attest(journal, GovernanceState.OWNER_AUTHORIZATION, apply=True) == 0
    assert _service(journal).effective_states(K3)[GovernanceState.OWNER_AUTHORIZATION] is True


def test_a_dry_run_of_the_last_state_predicts_routability_without_granting_it(journal):
    """The preview must be able to say "this is the one" without doing it."""
    for state, evidence in SEQUENCE[:-1]:
        _attest(journal, state, evidence=evidence, apply=True)
    report = run_transition(
        service=_service(journal),
        engine_id=K3,
        state=GovernanceState.ENABLED,
        evidence_ref="owner/enable",
        reason="",
        value=True,
        apply=False,
    )
    assert report["routable_after"] is True
    assert report["admits_to_production"] is True
    assert _service(journal).is_routable(K3) is False, "a dry run admitted an engine"


# ------------------------------------------------------------------ refusals


def test_an_unknown_engine_is_refused(journal, capsys):
    """Identity comes from WP-06; the journal cannot invent an engine."""
    code = _attest(
        journal,
        GovernanceState.OWNER_AUTHORIZATION,
        engine_id="moonshot.not_a_real_engine",
        apply=True,
    )
    assert code == 1
    assert "unknown engine_id" in capsys.readouterr().err
    assert not journal.exists()


#: Strings shaped like a pasted credential. Kept short on purpose — a realistic
#: `sk-`-prefixed literal of 20+ characters would trip the repository's own
#: secret scanner on this very file.
LEAKY = ["api_key=abc123", "Bearer tok-xyz", "secret=hunter2"]


@pytest.mark.parametrize("hostile", [*LEAKY, "moonshot.not_a_real_engine", "'; DROP TABLE --"])
def test_an_unknown_engine_id_is_never_echoed_back(journal, capsys, hostile):
    """A refusal must not print the thing it refused.

    An engine_id reaches the refusal precisely because it is NOT a WP-06
    identity, so it is unvalidated caller text — a credential typed into the
    wrong argument lands here. Echoing it would put that string on a terminal,
    in a shell history, and in anything scraping stderr.
    """
    assert _attest(journal, GovernanceState.OWNER_AUTHORIZATION, engine_id=hostile, apply=True) == 1
    err = capsys.readouterr().err
    assert "unknown engine_id" in err
    assert hostile not in err, "the refusal echoed unvalidated caller input"
    assert not journal.exists()


@pytest.mark.parametrize("hostile", [*LEAKY, "moonshot.not_a_real_engine"])
def test_the_api_also_never_echoes_an_unknown_engine_id(journal, hostile):
    """The same property one layer down, where the CLI cannot be the guard."""
    service = _service(journal)
    with pytest.raises(ActivationError) as raised:
        service.plan(
            engine_id=hostile,
            state=GovernanceState.OWNER_AUTHORIZATION,
            actor=OWNER_IDENTITY,
            evidence_ref="owner/auth",
        )
    assert "unknown engine_id" in str(raised.value)
    assert hostile not in str(raised.value)
    with pytest.raises(ActivationCommandError) as shown:
        run_show(service=service, engine_id=hostile)
    assert hostile not in str(shown.value)


def test_a_non_owner_actor_is_refused_by_the_api(journal):
    """Owner-only, tested where it is enforced.

    There is no ``--actor`` flag to drive this from the command line, and
    adding one to make the refusal convenient to reach would be offering
    operator-facing impersonation to buy a test. The rule lives in ``plan``;
    so does its test.
    """
    with pytest.raises(ActivationError, match="not the Owner"):
        _service(journal).plan(
            engine_id=K3,
            state=GovernanceState.OWNER_AUTHORIZATION,
            actor="someone-else",
            evidence_ref="owner/auth",
        )
    assert not journal.exists()


def test_a_missing_evidence_reference_is_refused(journal, capsys):
    code = _attest(journal, GovernanceState.OWNER_AUTHORIZATION, evidence="   ", apply=True)
    assert code == 1
    assert "evidence_ref is required" in capsys.readouterr().err
    assert not journal.exists()


@pytest.mark.parametrize("leaky", LEAKY)
def test_an_evidence_reference_that_embeds_a_credential_is_refused(journal, capsys, leaky):
    """A09: the journal records a pointer to evidence, never the evidence."""
    code = _attest(journal, GovernanceState.OWNER_AUTHORIZATION, evidence=leaky, apply=True)
    err = capsys.readouterr().err
    assert code == 1
    assert "must not embed a credential" in err
    assert leaky not in err, "the refusal echoed the credential it was refusing"
    assert not journal.exists()


@pytest.mark.parametrize("leaky", LEAKY)
def test_a_reason_that_embeds_a_credential_is_refused(journal, capsys, leaky):
    """``reason`` is free text and it is written to the journal verbatim.

    Screening only the field with "evidence" in its name would leave the other
    free-text field open, and this one is worse: an evidence_ref is a path
    somebody composes deliberately, while ``reason`` is where an operator types
    a sentence — including, once, the sentence with the key in it. The journal
    is append-only, so a credential landing there could never be removed.
    """
    code = _attest(journal, GovernanceState.OWNER_AUTHORIZATION, reason=leaky, apply=True)
    err = capsys.readouterr().err
    assert code == 1
    assert "reason must not embed a credential" in err
    assert leaky not in err
    assert not journal.exists()


@pytest.mark.parametrize("leaky", LEAKY)
def test_a_revocation_reason_that_embeds_a_credential_is_refused(journal, capsys, leaky):
    """The rollback path takes a required --reason, so it screens one too."""
    _activate(journal)
    before = journal.read_bytes()
    capsys.readouterr()
    assert _revoke(journal, GovernanceState.ENABLED, reason=leaky, apply=True) == 1
    err = capsys.readouterr().err
    assert "reason must not embed a credential" in err
    assert leaky not in err
    assert journal.read_bytes() == before, "a refused revocation wrote anyway"


# ------------------------------------- the same refusals, one layer down
#
# Requirement, not duplication: the command is a convenience and `plan` is the
# control. Anything enforced only in `main()` is enforced only for people who
# use the command, and `record` / `revoke` are importable from anywhere in the
# service. Each of these asserts the rule holds with the CLI out of the picture.


@pytest.mark.parametrize("leaky", LEAKY)
def test_the_api_refuses_a_secret_shaped_evidence_ref(journal, leaky):
    with pytest.raises(ActivationError, match="evidence_ref must not embed a credential"):
        _service(journal).record(
            engine_id=K3,
            state=GovernanceState.OWNER_AUTHORIZATION,
            actor=OWNER_IDENTITY,
            evidence_ref=leaky,
        )
    assert not journal.exists()


@pytest.mark.parametrize("leaky", LEAKY)
def test_the_api_refuses_a_secret_shaped_reason(journal, leaky):
    """The bypass this closes: a direct caller skipping the command's checks."""
    with pytest.raises(ActivationError, match="reason must not embed a credential"):
        _service(journal).record(
            engine_id=K3,
            state=GovernanceState.OWNER_AUTHORIZATION,
            actor=OWNER_IDENTITY,
            evidence_ref="owner/auth",
            reason=leaky,
        )
    assert not journal.exists()


@pytest.mark.parametrize("leaky", LEAKY)
def test_the_api_refuses_a_secret_shaped_revocation_reason(journal, leaky):
    """`revoke` routes through `plan` too, so it cannot be the soft way in."""
    _activate(journal)
    before = journal.read_bytes()
    with pytest.raises(ActivationError, match="reason must not embed a credential"):
        _service(journal).revoke(
            engine_id=K3, state=GovernanceState.ENABLED, actor=OWNER_IDENTITY, reason=leaky
        )
    assert journal.read_bytes() == before


def test_every_caller_supplied_journal_field_is_accounted_for():
    """An eighth field must not arrive unscreened.

    This is the test that stops the next person from adding a free-text column
    to the record and quietly widening what can be written to an append-only
    file. Every field is classified, and the classification has to be updated
    deliberately for this to keep passing.
    """
    import dataclasses

    generated = {"recorded_at"}  # stamped by plan(), never caller-supplied
    constrained = {"state", "value"}  # an enum and a bool: cannot carry text
    gated = {"engine_id", "actor"}  # must equal a WP-06 id / OWNER_IDENTITY
    screened = {"evidence_ref", "reason"}  # free text, credential-screened

    assert {f.name for f in dataclasses.fields(TransitionRecord)} == (
        generated | constrained | gated | screened
    )


@pytest.mark.parametrize("field_name", ["evidence_ref", "reason"])
def test_each_free_text_field_is_actually_screened(journal, field_name):
    """The classification above is a claim; this checks it holds."""
    kwargs = {
        "engine_id": K3,
        "state": GovernanceState.OWNER_AUTHORIZATION,
        "actor": OWNER_IDENTITY,
        "evidence_ref": "owner/auth",
        field_name: "api_key=abc123",
    }
    with pytest.raises(ActivationError, match=f"{field_name} must not embed a credential"):
        _service(journal).plan(**kwargs)


def test_a_premature_transition_is_refused(journal, capsys):
    """The core anti-collapse property, reached through the command."""
    code = _attest(journal, GovernanceState.ENABLED, evidence="owner/just-turn-it-on", apply=True)
    assert code == 1
    assert "requires" in capsys.readouterr().err
    assert not journal.exists()


@pytest.mark.parametrize(
    "premature",
    [
        GovernanceState.EVALUATION,
        GovernanceState.RUNTIME_ACTIVATION,
        GovernanceState.ROUTE_ELIGIBILITY,
        GovernanceState.PRODUCTION_ADMISSION,
        GovernanceState.ENABLED,
    ],
)
def test_each_state_refuses_until_its_prerequisites_are_attested(journal, premature):
    _attest(journal, GovernanceState.OWNER_AUTHORIZATION, evidence="owner/auth", apply=True)
    before = journal.read_bytes()
    assert _attest(journal, premature, evidence="owner/premature", apply=True) == 1
    assert journal.read_bytes() == before, "a refused transition wrote anyway"


def test_every_refusal_reads_as_a_refusal_and_not_a_traceback(journal, capsys):
    """The whole point of a front end: an operator's mistake is theirs to fix.

    Each of these paths raised an ActivationError out of a heredoc before, so
    what an operator saw was a stack ending in a module they had never opened.
    """
    cases: list[dict] = [
        {"engine_id": "moonshot.nope"},
        {"evidence": "  "},
        {"evidence": "api_key=abc123"},
        {"reason": "secret=hunter2"},
        {"state": GovernanceState.ENABLED},
    ]
    for case in cases:
        state = case.pop("state", GovernanceState.OWNER_AUTHORIZATION)
        assert _attest(journal, state, apply=True, **case) == 1
        err = capsys.readouterr().err
        assert err.startswith("refused: "), err
        assert "Traceback" not in err
        assert "ActivationError" not in err


def test_an_unwritable_journal_reads_as_a_refusal_not_a_crash(journal, tmp_path, capsys):
    """An operational failure should still leave the terminal readable."""
    blocked = tmp_path / "not-a-dir" / "journal.jsonl"
    blocked.parent.write_text("this is a file, not a directory", encoding="utf-8")
    code = _attest(blocked, GovernanceState.OWNER_AUTHORIZATION, apply=True)
    assert code == 1
    assert "refused: journal is not writable" in capsys.readouterr().err


# ------------------------------------------------------- the prerequisite chain


def test_a_refusal_prints_the_chain_that_explains_it(journal, capsys):
    """ "requires production_admission first" is correct, and not yet useful.

    An operator told only the next missing state attests it, is refused again,
    and repeats — three round trips from the answer. The chain shows the whole
    ladder and where the engine is standing on it.
    """
    _attest(journal, GovernanceState.ENABLED, evidence="owner/enable", apply=True)
    err = capsys.readouterr().err
    assert "prerequisite chain for enabled on moonshot.kimi_k3:" in err
    for state in ALL_STATES:
        if state is not GovernanceState.ENABLED:
            assert state.value in err, f"{state.value} missing from the chain"
    assert err.count("[ ]") == 6, "every unmet state must read as unmet"
    assert "required directly" in err


def test_the_chain_marks_what_is_already_attested(journal, capsys):
    for state, evidence in SEQUENCE[:3]:
        _attest(journal, state, evidence=evidence, apply=True)
    capsys.readouterr()
    _attest(journal, GovernanceState.ENABLED, evidence="owner/enable", apply=True)
    err = capsys.readouterr().err
    assert err.count("[x]") == 3, "attested states must read as attested"
    assert err.count("[ ]") == 3


def test_the_chain_is_the_transitive_closure_not_just_the_direct_parents(journal):
    """``enabled`` names one parent; it rests on all six."""
    states = _service(journal).effective_states(K3)
    chain = prerequisite_chain(states, GovernanceState.ENABLED)
    assert [step["state"] for step in chain] == [
        "owner_authorization",
        "credential_installation",
        "evaluation",
        "runtime_activation",
        "route_eligibility",
        "production_admission",
    ]
    direct = [step["state"] for step in chain if step["direct_prerequisite"]]
    assert direct == ["production_admission"]


def test_the_chain_is_ordered_so_each_step_follows_what_it_needs(journal):
    """Read top to bottom, the chain is the sequence of commands to run."""
    states = _service(journal).effective_states(K3)
    for target in ALL_STATES:
        chain = [step["state"] for step in prerequisite_chain(states, target)]
        for position, name in enumerate(chain):
            parents = {p.value for p in _parents(name)}
            assert parents <= set(chain[:position]), f"{name} appears before its prerequisites"


def _parents(name: str):
    from app.engine_registry.activation import prerequisites

    return prerequisites(GovernanceState(name))


def test_the_root_state_reports_an_empty_chain(journal, capsys):
    """``owner_authorization`` rests on nothing, and should say so plainly."""
    assert prerequisite_chain(_service(journal).effective_states(K3), ALL_STATES[0]) == []
    rendered = render_chain([], target=GovernanceState.OWNER_AUTHORIZATION, engine_id=K3)
    assert "no prerequisites" in rendered


def test_a_successful_dry_run_also_prints_the_chain(journal, capsys):
    """The chain is context, not just an error message."""
    for state, evidence in SEQUENCE[:2]:
        _attest(journal, state, evidence=evidence, apply=True)
    capsys.readouterr()
    assert _attest(journal, GovernanceState.EVALUATION, evidence="probe/x") == 0
    err = capsys.readouterr().err
    assert "prerequisite chain for evaluation" in err
    assert err.count("[x]") == 2


# ----------------------------------------------------------- the consequence


def test_the_seventh_attestation_is_reported_as_admitting_to_production(journal, capsys):
    for state, evidence in SEQUENCE[:-1]:
        _attest(journal, state, evidence=evidence, apply=True)
    capsys.readouterr()
    assert _attest(journal, GovernanceState.ENABLED, evidence="owner/enable", apply=True) == 0
    out, err = capsys.readouterr()
    report = json.loads(out)
    assert report["admits_to_production"] is True
    assert report["routable_before"] is False
    assert report["routable_after"] is True
    assert "ROUTABLE" in err, "the operator must be told what just happened"
    assert _service(journal).is_routable(K3) is True


def test_no_earlier_attestation_claims_to_admit_to_production(journal):
    """Six of the seven change nothing about who serves traffic."""
    service = _service(journal)
    for state, evidence in SEQUENCE[:-1]:
        report = run_transition(
            service=service,
            engine_id=K3,
            state=state,
            evidence_ref=evidence,
            reason="",
            value=True,
            apply=True,
        )
        assert report["admits_to_production"] is False
        assert report["routable_after"] is False


def test_a_revocation_is_reported_as_withdrawing_from_production(journal, capsys):
    _activate(journal)
    capsys.readouterr()
    assert _revoke(journal, GovernanceState.PRODUCTION_ADMISSION, apply=True) == 0
    out, err = capsys.readouterr()
    report = json.loads(out)
    assert report["action"] == "revoke"
    assert report["withdraws_from_production"] is True
    assert report["routable_after"] is False
    assert "pulls moonshot.kimi_k3 from production traffic" in err
    assert _service(journal).is_routable(K3) is False


def test_a_revocation_names_the_attestations_it_leaves_unsupported(journal, capsys):
    """The half of a rollback that is easy to miss.

    Revoking ``evaluation`` leaves three later states attested but resting on a
    withdrawn fact. Nothing is wrong with the journal — revocation deliberately
    has no prerequisites — but an operator who re-attests ``evaluation`` later
    restores routing without ever re-examining them.
    """
    _activate(journal)
    capsys.readouterr()
    assert _revoke(journal, GovernanceState.EVALUATION, apply=True) == 0
    out, err = capsys.readouterr()
    report = json.loads(out)
    assert report["attestations_left_unsupported"] == [
        "runtime_activation",
        "production_admission",
    ]
    assert "resting on a withdrawn fact" in err


def test_a_forward_attestation_can_never_leave_anything_unsupported(journal):
    """``plan`` refuses to create one going forwards, so the list stays empty."""
    service = _service(journal)
    for state, evidence in SEQUENCE:
        report = run_transition(
            service=service,
            engine_id=K3,
            state=state,
            evidence_ref=evidence,
            reason="",
            value=True,
            apply=True,
        )
        assert report["attestations_left_unsupported"] == []


def test_unsupported_states_is_computed_from_the_fold_not_the_command(journal):
    """A journal written by any path, not just this one, folds the same way."""
    _activate(journal)
    service = _service(journal)
    service.revoke(
        engine_id=K3,
        state=GovernanceState.CREDENTIAL_INSTALLATION,
        actor=OWNER_IDENTITY,
        reason="key rotated out",
    )
    assert unsupported_states(service.effective_states(K3)) == [
        "evaluation",
        "runtime_activation",
    ]


# ------------------------------------------------------------- append-only


def test_the_command_offers_no_delete_path(capsys):
    """The journal is the audit trail. There is nothing to undo it WITH.

    ``revoke`` is the whole of "undo" — it appends. A flag that removed a
    record would let the trail be rewritten, which is the one thing the append
    -only design exists to prevent, so no such flag may exist to be found.
    """
    surface = "\n".join(
        [_help(capsys), _help(capsys, "attest"), _help(capsys, "revoke"), _help(capsys, "show")]
    ).lower()
    for forbidden in ("delete", "prune", "purge", "truncate", "rewrite", "--force", "erase"):
        assert forbidden not in surface, f"the command exposes {forbidden!r}"


def test_a_revocation_appends_rather_than_deleting(journal):
    _activate(journal)
    before = _service(journal).records()
    _revoke(journal, GovernanceState.ENABLED, reason="audit trail check", apply=True)
    after = _service(journal).records()
    assert len(after) == len(before) + 1
    assert after[: len(before)] == before, "an existing record changed"
    assert after[-1].value is False


def test_the_journal_prefix_is_never_rewritten(journal):
    """Every governed transition may only grow the file."""
    sizes: list[int] = []
    prefix = b""
    for state, evidence in SEQUENCE:
        _attest(journal, state, evidence=evidence, apply=True)
        payload = journal.read_bytes()
        assert payload.startswith(prefix), "the journal was rewritten, not appended to"
        prefix = payload
        sizes.append(len(payload))
    _revoke(journal, GovernanceState.ENABLED, reason="pull", apply=True)
    assert journal.read_bytes().startswith(prefix)
    assert sizes == sorted(sizes)


def test_the_report_states_that_exactly_one_record_would_be_added(journal):
    report = run_transition(
        service=_service(journal),
        engine_id=K3,
        state=GovernanceState.OWNER_AUTHORIZATION,
        evidence_ref="owner/auth",
        reason="",
        value=True,
        apply=False,
    )
    assert report["journal_records"] == [0, 1]


# ---------------------------------------------------------------- no secrets


def test_the_command_never_emits_a_secret(journal, capsys):
    _activate(journal)
    main(["show", "--engine-id", K3, "--journal", str(journal)])
    blob = "".join(capsys.readouterr())
    for forbidden in ("API_KEY", "sk-", "Authorization", "api.deepseek.com"):
        assert forbidden not in blob


def test_no_option_accepts_a_credential(capsys):
    """There is no flag to type a secret into, by construction."""
    surface = "\n".join(
        [_help(capsys), _help(capsys, "attest"), _help(capsys, "revoke"), _help(capsys, "show")]
    ).lower()
    for forbidden in ("--api-key", "--secret", "--token", "--password", "--credential", "--key"):
        assert forbidden not in surface


@pytest.mark.parametrize("flag", ["--engine-id", "--evidence-ref", "--reason"])
def test_any_argument_that_carries_a_credential_is_refused_without_echoing_it(
    journal, capsys, flag
):
    """Every free-text argument, refused by ``plan`` rather than by argparse.

    The refusals differ — ``--engine-id`` is unknown, the other two embed a
    credential — but the property is the same one: the command exits 1, writes
    nothing, and never repeats the value back.
    """
    leaky = "api_key=abc123"
    options = {
        "--engine-id": K3,
        "--state": GovernanceState.OWNER_AUTHORIZATION.value,
        "--evidence-ref": "owner/auth",
        "--reason": "routine",
        "--journal": str(journal),
    }
    options[flag] = leaky
    argv = ["attest", *(part for pair in options.items() for part in pair), "--apply"]
    assert main(argv) == 1
    err = capsys.readouterr().err
    assert err.startswith("refused: ")
    assert leaky not in err
    assert not journal.exists()


# ------------------------------------------------------------ the actor is not an option


def test_no_actor_option_exists(capsys):
    """Impersonation is not an operator-facing capability.

    It briefly was, so that the Owner-only refusal could be exercised from the
    command line. That is a real capability shipped to buy a convenient test —
    the refusal is now tested against the service API instead, where it is
    enforced.
    """
    surface = "\n".join(
        [_help(capsys), _help(capsys, "attest"), _help(capsys, "revoke"), _help(capsys, "show")]
    )
    assert "--actor" not in surface
    for command in ("attest", "revoke", "show"):
        actions = {
            option
            for parser in [build_parser()]
            for action in _subparser(parser, command)._actions
            for option in action.option_strings
        }
        assert "--actor" not in actions, f"{command} still accepts an actor"


def _subparser(parser, name: str):
    """The subparser argparse builds for one subcommand."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action.choices[name]
    raise AssertionError("no subparsers on the top-level parser")


@pytest.mark.parametrize("command", ["attest", "revoke"])
def test_the_cli_is_refused_an_actor_argument(journal, capsys, command):
    """Not merely undocumented — argparse must reject it outright."""
    argv = [
        command,
        "--engine-id",
        K3,
        "--state",
        GovernanceState.OWNER_AUTHORIZATION.value,
        "--reason",
        "x",
        "--journal",
        str(journal),
        "--actor",
        "someone-else",
    ]
    if command == "attest":
        argv += ["--evidence-ref", "owner/auth"]
    with pytest.raises(SystemExit) as exit_info:
        main(argv)
    assert exit_info.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err
    assert not journal.exists()


def test_the_cli_records_the_canonical_owner(journal):
    """Whatever the command line said, the record says the Owner."""
    _activate(journal)
    _revoke(journal, GovernanceState.ENABLED, reason="rollback drill", apply=True)
    recorded = _service(journal).records()
    assert len(recorded) == 8
    assert {rec.actor for rec in recorded} == {OWNER_IDENTITY}


def test_the_report_names_the_canonical_owner(journal):
    report = run_transition(
        service=_service(journal),
        engine_id=K3,
        state=GovernanceState.OWNER_AUTHORIZATION,
        evidence_ref="owner/auth",
        reason="",
        value=True,
        apply=False,
    )
    assert report["actor"] == OWNER_IDENTITY


# ------------------------------------------------- writes: zero, one, and only appends


def test_a_dry_run_writes_zero_bytes(journal):
    """Not "no visible change" — no file, no bytes, nothing.

    Checked across every state and both verbs, because the dry run is the
    posture an operator will lean on before touching production.
    """
    for state, evidence in SEQUENCE:
        _attest(journal, state, evidence=evidence)  # most are refused this early
        assert not journal.exists(), f"{state.value} dry run created the journal"
    _activate(journal)
    committed = journal.read_bytes()
    for state, evidence in SEQUENCE:
        _attest(journal, state, evidence=evidence)
        _revoke(journal, state, reason="dry run only")
        assert journal.read_bytes() == committed, f"{state.value} dry run changed the journal"


def test_apply_appends_exactly_one_transition(journal):
    """One command, one record. Never two, never zero."""
    for index, (state, evidence) in enumerate(SEQUENCE, start=1):
        assert _attest(journal, state, evidence=evidence, apply=True) == 0
        assert len(journal.read_text(encoding="utf-8").splitlines()) == index
        assert len(_service(journal).records()) == index


def test_repeated_apply_stays_append_only_and_auditable(journal):
    """Re-attesting an already-attested state adds a record, never edits one.

    An operator who runs the same command twice — or re-attests after a
    revocation — must leave two entries, because "when was this last vouched
    for, and by which evidence" is the question the journal exists to answer.
    """
    _activate(journal)
    first = _service(journal).records()
    for _ in range(3):
        assert (
            _attest(journal, GovernanceState.ENABLED, evidence="owner/re-enable", apply=True) == 0
        )
    after = _service(journal).records()
    assert len(after) == len(first) + 3
    assert after[: len(first)] == first, "an earlier record was rewritten"
    assert [rec.evidence_ref for rec in after[len(first) :]] == ["owner/re-enable"] * 3
    assert _service(journal).is_routable(K3) is True
    # Every record still carries who, when and on what evidence.
    for rec in after:
        assert rec.actor == OWNER_IDENTITY
        assert rec.recorded_at
        assert rec.evidence_ref


def test_a_revoke_then_reattest_cycle_leaves_the_whole_history(journal):
    """Rollback and recovery are both readable afterwards."""
    _activate(journal)
    _revoke(journal, GovernanceState.PRODUCTION_ADMISSION, reason="incident 4412", apply=True)
    assert _service(journal).is_routable(K3) is False
    _attest(journal, GovernanceState.PRODUCTION_ADMISSION, evidence="owner/re-admit", apply=True)
    assert _service(journal).is_routable(K3) is True
    trail = [
        (rec.state.value, rec.value, rec.reason or rec.evidence_ref)
        for rec in _service(journal).records()
        if rec.state is GovernanceState.PRODUCTION_ADMISSION
    ]
    assert trail == [
        ("production_admission", True, "owner/production-admission"),
        ("production_admission", False, "incident 4412"),
        ("production_admission", True, "owner/re-admit"),
    ]


def test_show_redacts_an_evidence_reference_that_carries_a_credential(journal, capsys):
    """The load-bearing A09 test.

    The guard that keeps credentials out of the journal is newer than the
    journal. A hand-written line from the heredoc era can carry one, and a
    reader that echoed it faithfully would leak on exactly the record the guard
    exists to catch.
    """
    journal.write_text(
        json.dumps(
            {
                "engine_id": K3,
                "state": "owner_authorization",
                "value": True,
                "actor": OWNER_IDENTITY,
                "recorded_at": "2026-07-01T00:00:00+00:00",
                "evidence_ref": "vault/api_key=abc123",
                "reason": "",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert main(["show", "--engine-id", K3, "--journal", str(journal)]) == 0
    blob = "".join(capsys.readouterr())
    assert "api_key=abc123" not in blob
    assert REDACTED in blob


# --------------------------------------------------------------------- show


def test_show_folds_the_journal_for_one_engine(journal):
    _activate(journal)
    report = run_show(service=_service(journal), engine_id=K3)
    assert report["routable"] is True
    assert report["attested_count"] == [7, 7]
    assert report["missing_for_routable"] == []
    assert report["transitions_recorded"] == 7
    assert all(report["states"][s.value]["attested"] for s in ALL_STATES)
    assert report["states"]["enabled"]["last_transition"]["actor"] == OWNER_IDENTITY
    assert report["states"]["enabled"]["last_transition"]["evidence_ref"] == "owner/enable"


def test_show_names_what_still_stands_between_an_engine_and_traffic(journal):
    for state, evidence in SEQUENCE[:3]:
        _attest(journal, state, evidence=evidence, apply=True)
    report = run_show(service=_service(journal), engine_id=K3)
    assert report["routable"] is False
    assert report["attested_count"] == [3, 7]
    assert report["missing_for_routable"] == [
        "runtime_activation",
        "route_eligibility",
        "production_admission",
        "enabled",
    ]


def test_show_reports_the_engine_asked_about_and_no_other(journal):
    _activate(journal, K3)
    assert run_show(service=_service(journal), engine_id=OTHER)["routable"] is False
    assert run_show(service=_service(journal), engine_id=OTHER)["transitions_recorded"] == 0


def test_show_refuses_an_unknown_engine(journal, capsys):
    """Seven denied states for a typo would read as a finding about an engine."""
    with pytest.raises(ActivationCommandError, match="unknown engine_id"):
        run_show(service=_service(journal), engine_id="moonshot.not_a_real_engine")
    code = main(["show", "--engine-id", "moonshot.not_a_real_engine", "--journal", str(journal)])
    assert code == 1
    assert "refused: unknown engine_id" in capsys.readouterr().err


def test_show_writes_nothing(journal):
    _activate(journal)
    before = journal.read_bytes()
    main(["show", "--engine-id", K3, "--journal", str(journal)])
    assert journal.read_bytes() == before


def test_show_prints_a_verdict_an_operator_can_read(journal, capsys):
    for state, evidence in SEQUENCE[:2]:
        _attest(journal, state, evidence=evidence, apply=True)
    capsys.readouterr()
    main(["show", "--engine-id", K3, "--journal", str(journal)])
    err = capsys.readouterr().err
    assert "NOT routable" in err
    assert "2/7 states attested" in err
    assert "missing: evaluation" in err


def test_show_reports_a_revoked_state_as_denied(journal):
    _activate(journal)
    _revoke(journal, GovernanceState.PRODUCTION_ADMISSION, reason="incident", apply=True)
    report = run_show(service=_service(journal), engine_id=K3)
    assert report["routable"] is False
    assert report["states"]["production_admission"]["attested"] is False
    assert report["states"]["production_admission"]["last_transition"]["value"] is False
    assert report["states"]["production_admission"]["last_transition"]["reason"] == "incident"
    assert report["missing_for_routable"] == ["production_admission"]


def test_show_reports_journal_durability(journal):
    """A journal inside the image tree loses the trail on the next rebuild."""
    report = run_show(service=_service(journal), engine_id=K3)
    assert report["journal_is_durable"] is True
    assert report["journal_path"] == str(journal)


# -------------------------------------------------------- stdout is machine-readable


def test_stdout_is_json_and_nothing_else(journal, capsys):
    """So the report pipes into jq; the narration goes to stderr."""
    _attest(journal, GovernanceState.OWNER_AUTHORIZATION, evidence="owner/auth")
    out, err = capsys.readouterr()
    assert json.loads(out)["state"] == "owner_authorization"
    assert err, "the narration must still be printed"


def test_a_refusal_prints_nothing_to_stdout(journal, capsys):
    _attest(journal, GovernanceState.ENABLED, apply=True)
    out, err = capsys.readouterr()
    assert out == "", "a refusal must not emit a report"
    assert err.startswith("refused: ")


# -------------------------------------------------- existing callers are unaffected


def test_existing_activation_callers_remain_compatible(journal):
    """The refactor has to be invisible to everything that already imports this.

    ``profiles.py`` and ``capability_routing.py`` gate routing on
    ``routable_engine_ids()``; ``test_logical_profiles.py`` drives ``record()``
    directly. Splitting validation out of ``record`` into ``plan`` had to leave
    both public signatures and both behaviours exactly as they were — a
    keyword renamed here would break admission for every tenant.
    """
    import inspect

    record = inspect.signature(EngineActivationService.record).parameters
    revoke = inspect.signature(EngineActivationService.revoke).parameters
    assert list(record) == [
        "self",
        "engine_id",
        "state",
        "actor",
        "evidence_ref",
        "value",
        "reason",
    ]
    assert list(revoke) == ["self", "engine_id", "state", "actor", "reason"]
    assert all(
        p.kind is inspect.Parameter.KEYWORD_ONLY for name, p in record.items() if name != "self"
    )
    assert record["value"].default is True
    assert record["reason"].default == ""

    # ...and they still do what those callers depend on.
    service = _service(journal)
    for state, evidence in SEQUENCE:
        service.record(engine_id=K3, state=state, actor=OWNER_IDENTITY, evidence_ref=evidence)
    assert service.routable_engine_ids() == {K3}
    assert service.is_routable(K3) is True
    assert service.is_routable(OTHER) is False
    service.revoke(
        engine_id=K3, state=GovernanceState.ENABLED, actor=OWNER_IDENTITY, reason="rollback"
    )
    assert service.routable_engine_ids() == set()


def test_a_journal_written_by_the_api_reads_identically_through_the_cli(journal):
    """One journal, one format. The command is a front end, not a second store."""
    service = _service(journal)
    for state, evidence in SEQUENCE:
        service.record(engine_id=K3, state=state, actor=OWNER_IDENTITY, evidence_ref=evidence)
    report = run_show(service=_service(journal), engine_id=K3)
    assert report["routable"] is True
    assert report["transitions_recorded"] == 7
    # ...and the reverse: a CLI-written journal folds the same way for the API.
    other = journal.parent / "cli.jsonl"
    _activate(other)
    assert EngineActivationService(journal_path=other).routable_engine_ids() == {K3}


# ------------------------------------------------------------ registry is untouched


def test_the_command_never_mutates_the_registry(journal):
    """WP-06 stays byte-identical through a full activation and a rollback."""
    import app.engine_registry.registry as reg_mod

    registry_file = Path(reg_mod.__file__).with_name("registry.v1.json")
    before = registry_file.read_bytes()
    _activate(journal)
    _revoke(journal, GovernanceState.ENABLED, reason="rollback", apply=True)
    main(["show", "--engine-id", K3, "--journal", str(journal)])
    assert registry_file.read_bytes() == before
