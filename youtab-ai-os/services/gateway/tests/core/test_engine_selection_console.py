"""The Owner can WRITE the selection policy, and cannot write a broken one.

The policy shipped with a reader and no writer, so the assignment that decides
which Engine does agent reasoning was made with a text editor inside a
container. These tests cover the command and the operations behind it, and the
property that motivates the whole thing:

**an assignment the console accepts is one ``get_provider`` can resolve.**

That is asserted directly — the tests below save through the console and then
call the real ``get_provider`` — rather than by checking that the console runs
some validation. A console that validated *differently* would pass a
"validation happened" test and still hand the Owner a green setting and a 503.

Everything here builds a real journal, a real policy file and reads the real
Registry, for the reason ``tests/core/conftest.py`` gives: the defect this
family of tests covers was a path that looked governed and was not.
"""

from __future__ import annotations

import json

import pytest
from app.core.engine_selection import (
    CognitivePurpose,
    EngineSelectionPolicy,
    load_selection_policy,
    save_selection_policy,
)
from app.core.engine_selection_mutate import (
    SelectionCommandError,
    describe_selection,
    main,
    parse_purpose,
    run_assignment,
)
from app.core.router import ProviderConfigurationError, get_provider

#: A real Registry Engine with no executor adapter bound. Admission is
#: permission and a binding is capability; this one has the first and not the
#: second, which is the case a console that only checked the journal would wave
#: through.
UNBOUND_ENGINE = "youtab.youtab_1_v0"

#: Well-formed, and not a fleet identity. The shape validator accepts it — this
#: is exactly the one-character-wrong hand edit the command exists to catch.
UNDEFINED_ENGINE = "invented.engine"


@pytest.fixture
def assign(selection_policy_path, no_legacy_provider):
    """Run one assignment against a temp policy with no legacy fallback."""

    def _assign(purpose: CognitivePurpose, engine_id: str | None, *, apply: bool = True):
        return run_assignment(purpose=purpose, engine_id=engine_id, apply=apply)

    return _assign


# ---------------------------------------------------------------------------
# The property the console exists for.
# ---------------------------------------------------------------------------


def test_an_assignment_the_console_accepts_is_one_get_provider_resolves(
    assign, admit_engines, admittable_engine
) -> None:
    """The whole point, asserted end to end rather than by proxy.

    The console writes, and then the REQUEST PATH reads — no stubbing in
    between. If the two ever validated differently, this is the test that
    notices, because it is the only one that runs both.
    """
    admit_engines(admittable_engine)

    report = assign(CognitivePurpose.AGENT_REASONING, admittable_engine)
    assert report["applied"] is True

    provider = get_provider(CognitivePurpose.AGENT_REASONING)
    assert provider.engine_id == admittable_engine


@pytest.mark.parametrize(
    ("engine_id", "because"),
    [
        (UNDEFINED_ENGINE, "the Registry does not define it"),
        (UNBOUND_ENGINE, "no executor is bound for it"),
    ],
)
def test_the_console_refuses_what_the_request_path_would_refuse(
    assign, admit_engines, admittable_engine, selection_policy_path, engine_id, because
) -> None:
    """Refused at the keyboard, not at the next request.

    Both ids below are accepted by the policy CONTRACT — they are well-formed
    strings — and both produce a purpose that is dark. The contract cannot catch
    them because it deliberately knows nothing about the fleet, so the console
    must, and it must do so before anything reaches disk.
    """
    # UNBOUND_ENGINE is admitted here on purpose: its refusal must come from the
    # missing binding, not from a missing attestation.
    admit_engines(admittable_engine, UNBOUND_ENGINE)

    with pytest.raises(SelectionCommandError):
        assign(CognitivePurpose.INFERENCE, engine_id)

    assert not selection_policy_path.exists(), f"a refused assignment wrote a file ({because})"


def test_an_engine_that_is_defined_and_bound_but_not_admitted_is_refused(
    assign, admit_engines, admittable_engine, selection_policy_path
) -> None:
    """Admission comes from the journal, and the console may not grant it.

    This is the gate most worth having: ``admittable_engine`` is in the Registry
    and has an executor, so two of the three checks pass, and only the
    append-only journal says no. A console that treated ``enabled`` in
    ``registry.v1.json`` as admission would save this.
    """
    admit_engines()  # a real, empty journal — nothing attested

    with pytest.raises(SelectionCommandError) as caught:
        assign(CognitivePurpose.INFERENCE, admittable_engine)

    # The refusal must point at the command that fixes it. Being told "not
    # admitted" and left to find the seven-state journal is the failure mode
    # that made people hand-edit files in the first place.
    assert "activation_mutate" in str(caught.value)
    assert not selection_policy_path.exists()


def test_a_refusal_never_echoes_the_engine_id(assign, admit_engines, admittable_engine) -> None:
    """The refused value is unvalidated text and this text is rendered and logged.

    It reaches the service straight from a form field and may be anything,
    including a credential pasted into the wrong box (OWASP A09). The contract
    underneath takes the same line, and a console that echoed the value would
    undo it at the one layer a human is looking at.
    """
    admit_engines(admittable_engine)
    # Deliberately NOT key-shaped. The property under test is that the
    # refusal echoes nothing the caller submitted, and any distinctive
    # value proves that; a realistic-looking credential committed to a
    # test file is a scanner finding, not a better test.
    pasted = "a-value-from-the-wrong-form-field"

    with pytest.raises(SelectionCommandError) as caught:
        assign(CognitivePurpose.INFERENCE, pasted)

    assert pasted not in str(caught.value)


# ---------------------------------------------------------------------------
# The contract's own refusals reach the operator.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("blank", ["", "   "])
def test_a_blank_assignment_is_refused_and_does_not_unassign(
    assign, admit_engines, admittable_engine, selection_policy_path, blank
) -> None:
    """A cleared form field is a refusal, never a silent fallback.

    Treating ``""`` as "unassigned" would drop the purpose to the legacy
    ``AI_PROVIDER`` variable — one engine silently substituted for another,
    which is the class of behaviour the whole selection policy exists to end.
    ``null`` is the way to unassign, and it has its own test below.
    """
    admit_engines(admittable_engine)
    assign(CognitivePurpose.INFERENCE, admittable_engine)

    with pytest.raises(SelectionCommandError) as caught:
        assign(CognitivePurpose.INFERENCE, blank)

    assert "blank" in str(caught.value)
    assert load_selection_policy().inference_engine_id == admittable_engine


def test_an_unknown_purpose_is_refused_and_names_the_legal_four(admit_engines) -> None:
    """``extra="forbid"`` makes a near-miss a hard refusal, so name the four.

    The values are snake_case field stems rather than the prose names a person
    would guess, and a typo'd purpose in a hand-edited file reads as "not
    assigned" — indistinguishable from a deliberate omission.
    """
    with pytest.raises(SelectionCommandError) as caught:
        parse_purpose("memory-reflection")

    message = str(caught.value)
    assert all(purpose.value in message for purpose in CognitivePurpose)


# ---------------------------------------------------------------------------
# Preview, write, and what the write touches.
# ---------------------------------------------------------------------------


def test_a_dry_run_writes_nothing_and_reports_the_change(
    selection_policy_path, no_legacy_provider, admit_engines, admittable_engine
) -> None:
    """Preview by default, like every other governed write on this surface."""
    admit_engines(admittable_engine)

    report = run_assignment(
        purpose=CognitivePurpose.MEMORY_REFLECTION, engine_id=admittable_engine, apply=False
    )

    assert report["applied"] is False
    assert report["engine_id_before"] is None
    assert report["engine_id_after"] == admittable_engine
    assert not selection_policy_path.exists()


def test_each_write_advances_the_revision_and_the_patch_version(
    assign, admit_engines, admittable_engine, second_admittable_engine
) -> None:
    """The writer is ``save_selection_policy``, not a hand-rolled dump.

    Asserted through the revision because that is the observable difference: a
    console that serialised the model itself would write whatever ``revision``
    the proposed object carried, and two operators would collide on a number
    that reads as a stale write.
    """
    admit_engines(admittable_engine, second_admittable_engine)

    first = assign(CognitivePurpose.INFERENCE, admittable_engine)
    second = assign(CognitivePurpose.INFERENCE, second_admittable_engine)

    assert second["revision"] == first["revision"] + 1
    assert second["policy_version"] != first["policy_version"]
    assert load_selection_policy().inference_engine_id == second_admittable_engine


def test_an_assignment_leaves_the_activation_journal_untouched(
    assign, admit_engines, admittable_engine
) -> None:
    """Selection is not admission, and this write may not become one.

    A command that could append to the journal in passing would turn "point
    inference at this engine" into "put this engine into production" — the two
    decisions the seven-state ladder exists to keep apart.
    """
    journal = admit_engines(admittable_engine)
    before = journal.read_bytes()

    assign(CognitivePurpose.INFERENCE, admittable_engine)

    assert journal.read_bytes() == before


def test_assigning_one_purpose_leaves_the_other_three_alone(
    assign, admit_engines, admittable_engine, second_admittable_engine
) -> None:
    """Four purposes, four independent decisions.

    They were a single global before this policy existed, and that is precisely
    why one stub could serve all four at once. A writer that rebuilt the whole
    document from one form field would quietly restore that.
    """
    admit_engines(admittable_engine, second_admittable_engine)

    assign(CognitivePurpose.AGENT_REASONING, admittable_engine)
    assign(CognitivePurpose.MEMORY_IMPORTANCE, second_admittable_engine)

    policy = load_selection_policy()
    assert policy.agent_reasoning_engine_id == admittable_engine
    assert policy.memory_importance_engine_id == second_admittable_engine
    assert policy.inference_engine_id is None
    assert policy.memory_reflection_engine_id is None


def test_unassigning_writes_null_rather_than_removing_the_file(
    assign, admit_engines, admittable_engine, selection_policy_path
) -> None:
    """``null`` is the contract's way to say "not assigned". There is no delete."""
    admit_engines(admittable_engine)
    assign(CognitivePurpose.INFERENCE, admittable_engine)

    report = assign(CognitivePurpose.INFERENCE, None)

    assert report["action"] == "unassign"
    assert report["falls_back_to_legacy_environment"] is True
    assert selection_policy_path.exists(), "unassigning must not delete the document"
    assert json.loads(selection_policy_path.read_text())["inference_engine_id"] is None


def test_the_stored_value_is_the_validated_one_not_the_typed_one(
    assign, admit_engines, admittable_engine
) -> None:
    """The contract strips surrounding whitespace, so the report must too.

    Reporting the argument rather than reading it back off the validated
    document would show the operator a value that is not what was stored.
    """
    admit_engines(admittable_engine)

    report = assign(CognitivePurpose.INFERENCE, f"  {admittable_engine}  ")

    assert report["engine_id_after"] == admittable_engine
    assert load_selection_policy().inference_engine_id == admittable_engine


# ---------------------------------------------------------------------------
# The read.
# ---------------------------------------------------------------------------


def test_the_read_reports_what_happens_at_the_next_request(
    selection_policy_path, no_legacy_provider, admit_engines, admittable_engine
) -> None:
    """Servable, per purpose, computed by the resolution path's own functions."""
    # Both admitted, so the agent_reasoning refusal below is unambiguously the
    # missing executor binding rather than a missing attestation.
    admit_engines(admittable_engine, UNBOUND_ENGINE)
    save_selection_policy(
        EngineSelectionPolicy(
            inference_engine_id=admittable_engine,
            agent_reasoning_engine_id=UNBOUND_ENGINE,
        ),
    )

    purposes = {entry["purpose"]: entry for entry in describe_selection()["purposes"]}

    assert purposes["inference"]["servable"] is True
    # Assigned, well-formed, saved — and dark. Exactly the state the panel has
    # to be able to show, because the document alone cannot distinguish it from
    # the working one above.
    assert purposes["agent_reasoning"]["servable"] is False
    assert purposes["agent_reasoning"]["refusal"] == "assigned_engine_has_no_executor"
    assert purposes["memory_reflection"]["refusal"] == "no_engine_assigned"


def test_the_read_names_the_legacy_variable_when_a_purpose_is_unassigned(
    selection_policy_path, admit_engines, admittable_engine, monkeypatch
) -> None:
    """An empty field for a purpose that is working is not a useful screen.

    An unassigned purpose still resolves through ``AI_PROVIDER``, so the panel
    must say so — otherwise the Owner sees four blanks on a system that answers
    fine and has nothing to act on.
    """
    admit_engines(admittable_engine)
    monkeypatch.setenv("AI_PROVIDER", "ollama")

    purposes = {entry["purpose"]: entry for entry in describe_selection()["purposes"]}

    assert purposes["inference"]["assigned_engine_id"] is None
    assert purposes["inference"]["source"] == "legacy_environment"
    assert purposes["inference"]["effective_engine_id"] == admittable_engine
    assert purposes["inference"]["servable"] is True


def test_the_picker_offers_only_engines_that_would_be_accepted(
    selection_policy_path, no_legacy_provider, admit_engines, admittable_engine
) -> None:
    """Every offered option must survive the write path's own check.

    Asserted by actually running the write against each one rather than by
    comparing two lists, because "the picker agrees with the filter" is not the
    claim — "the picker agrees with the gate" is.
    """
    admit_engines(admittable_engine, UNBOUND_ENGINE)

    offered = describe_selection()["assignable_engine_ids"]

    assert admittable_engine in offered
    assert UNBOUND_ENGINE not in offered, "an admitted engine with no executor cannot serve"
    for engine_id in offered:
        run_assignment(purpose=CognitivePurpose.INFERENCE, engine_id=engine_id, apply=False)


def test_an_unreadable_journal_is_reported_rather_than_shown_as_an_empty_picker(
    selection_policy_path, no_legacy_provider, admit_engines, monkeypatch
) -> None:
    """ "Nothing is assignable" and "we could not find out" look identical on screen.

    They are not the same fact, and only one of them is fixed by attesting
    engines. The reason is carried out so the panel can say which it is.
    """
    from app.engine_registry import activation

    admit_engines()

    def _explode(self):
        raise OSError("journal unreadable")

    monkeypatch.setattr(activation.EngineActivationService, "routable_engine_ids", _explode)

    report = describe_selection()

    assert report["assignable_engine_ids"] == []
    assert report["assignable_unavailable"] == "activation_journal_unreadable"


# ---------------------------------------------------------------------------
# Recovering from a bad hand edit — the state that motivated the command.
# ---------------------------------------------------------------------------


def test_a_malformed_policy_is_reported_and_can_be_written_over(
    selection_policy_path, no_legacy_provider, admit_engines, admittable_engine
) -> None:
    """The console must be the way OUT of a broken file, not another casualty.

    ``load_selection_policy`` raises on a malformed document — correctly, since
    the Owner did write something and we must not guess what — so a console that
    simply propagated that would leave the operator with nothing but the editor
    that caused the problem.
    """
    admit_engines(admittable_engine)
    selection_policy_path.write_text("{ not json at all", encoding="utf-8")

    report = describe_selection()
    assert report["policy_readable"] is False

    written = run_assignment(
        purpose=CognitivePurpose.INFERENCE, engine_id=admittable_engine, apply=True
    )

    # The repair replaces the whole document, so the operator is told that the
    # other three purposes went with it rather than discovering it later.
    assert written["recovered_unreadable_policy"] is True
    assert load_selection_policy().inference_engine_id == admittable_engine
    assert get_provider(CognitivePurpose.INFERENCE).engine_id == admittable_engine


# ---------------------------------------------------------------------------
# The command line itself.
# ---------------------------------------------------------------------------


def test_the_command_prints_json_on_stdout_and_narration_on_stderr(
    selection_policy_path, no_legacy_provider, admit_engines, admittable_engine, capsys
) -> None:
    """Output contract: stdout pipes into ``jq``, stderr is for a person."""
    admit_engines(admittable_engine)

    assert main(["show"]) == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert [entry["purpose"] for entry in payload["purposes"]] == [
        purpose.value for purpose in CognitivePurpose
    ]
    assert "selection policy:" in captured.err


def test_the_command_refuses_with_one_line_and_a_nonzero_status(
    selection_policy_path, no_legacy_provider, admit_engines, admittable_engine, capsys
) -> None:
    """An operator's mistake is theirs to fix, not a stack trace to read."""
    admit_engines(admittable_engine)

    status = main(["assign", "--purpose", "inference", "--engine-id", UNDEFINED_ENGINE, "--apply"])

    captured = capsys.readouterr()
    assert status == 1
    assert captured.out == ""
    assert captured.err.startswith("refused:")
    assert "Traceback" not in captured.err
    assert not selection_policy_path.exists()


def test_the_command_is_a_dry_run_unless_apply_is_passed(
    selection_policy_path, no_legacy_provider, admit_engines, admittable_engine, capsys
) -> None:
    admit_engines(admittable_engine)

    assert main(["assign", "--purpose", "inference", "--engine-id", admittable_engine]) == 0

    captured = capsys.readouterr()
    assert json.loads(captured.out)["applied"] is False
    assert "dry run" in captured.err
    assert not selection_policy_path.exists()

    assert (
        main(["assign", "--purpose", "inference", "--engine-id", admittable_engine, "--apply"]) == 0
    )
    assert json.loads(capsys.readouterr().out)["applied"] is True
    assert get_provider(CognitivePurpose.INFERENCE).engine_id == admittable_engine


def test_the_command_offers_no_way_to_write_the_activation_journal(capsys) -> None:
    """Deliberately absent, and pinned so it stays absent.

    Admission is a separate audited decision with its own command. A selection
    flag that could attest, revoke or prune would let the most consequential
    operation in the system happen as a side effect of a routing tweak.
    """
    from app.core.engine_selection_mutate import build_parser

    parser = build_parser()
    subcommands = {name for action in parser._subparsers._group_actions for name in action.choices}
    assert subcommands == {"show", "assign", "unassign"}

    with pytest.raises(SystemExit):
        parser.parse_args(["attest", "--engine-id", "x"])


def test_unassigning_from_the_command_line_says_what_it_falls_back_to(
    selection_policy_path, admit_engines, admittable_engine, monkeypatch, capsys
) -> None:
    """Unassigning does not stop the purpose; it hands it to ``AI_PROVIDER``."""
    admit_engines(admittable_engine)
    monkeypatch.setenv("AI_PROVIDER", "ollama")
    main(["assign", "--purpose", "inference", "--engine-id", admittable_engine, "--apply"])
    capsys.readouterr()

    assert main(["unassign", "--purpose", "inference", "--apply"]) == 0

    assert "AI_PROVIDER" in capsys.readouterr().err
    assert load_selection_policy().inference_engine_id is None


def test_an_unwritable_policy_reads_as_a_refusal_rather_than_a_crash(
    selection_policy_path, no_legacy_provider, admit_engines, admittable_engine, capsys
) -> None:
    """An operational failure still belongs on one line with a nonzero status."""
    admit_engines(admittable_engine)
    # A directory where the file should be: the atomic write's ``os.replace``
    # cannot land, which is the shape a read-only governance mount produces.
    selection_policy_path.mkdir(parents=True)

    status = main(["assign", "--purpose", "inference", "--engine-id", admittable_engine, "--apply"])

    captured = capsys.readouterr()
    assert status == 1
    assert captured.err.startswith("refused:")
    assert "Traceback" not in captured.err


def test_a_purpose_the_contract_does_not_define_is_refused_by_the_parser(capsys) -> None:
    """``argparse`` choices and the contract's four must not drift apart."""
    from app.core.engine_selection_mutate import build_parser

    with pytest.raises(SystemExit):
        build_parser().parse_args(["assign", "--purpose", "chat", "--engine-id", "x"])


def test_a_refused_probe_does_not_leak_the_engine_id_to_stderr(
    selection_policy_path, no_legacy_provider, admit_engines, admittable_engine, capsys
) -> None:
    """The terminal ends up in a scrollback buffer and a screenshot too."""
    admit_engines(admittable_engine)
    # Deliberately NOT key-shaped. The property under test is that the
    # refusal echoes nothing the caller submitted, and any distinctive
    # value proves that; a realistic-looking credential committed to a
    # test file is a scanner finding, not a better test.
    pasted = "a-value-from-the-wrong-form-field"

    main(["assign", "--purpose", "inference", "--engine-id", pasted, "--apply"])

    assert pasted not in capsys.readouterr().err


def test_get_provider_refuses_the_purposes_the_console_left_unassigned(
    selection_policy_path, no_legacy_provider, admit_engines, admittable_engine
) -> None:
    """Assigning one purpose does not quietly configure the other three.

    The four were a single global before, so the failure worth pinning is the
    one where assigning inference appears to fix memory reflection as well.
    """
    admit_engines(admittable_engine)
    run_assignment(purpose=CognitivePurpose.INFERENCE, engine_id=admittable_engine, apply=True)

    with pytest.raises(ProviderConfigurationError) as caught:
        get_provider(CognitivePurpose.MEMORY_REFLECTION)
    assert caught.value.reason == "no_engine_assigned"
