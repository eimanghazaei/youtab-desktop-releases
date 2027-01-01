"""Owner mandate §7 — the cognition policy is runtime data, not a constant.

What these tests are for: proving that the reasoning ceiling moved out of
compiled code and into a persisted, versioned record that is re-read per call,
and that an UNSET field means "no artificial ceiling" rather than "the number I
was shipped with".

Each behavioural claim is paired with a positive control, because the failure
mode this whole change guards against is an assertion that passes because it
never reached the code it names.
"""

from __future__ import annotations

import json
import logging

import pytest
from app.youtab_chat.cognition_policy import (
    ALL_REASONING_EFFORTS,
    DEFAULT_POLICY,
    CognitionPolicy,
    CognitionPolicyError,
    load_policy,
    save_policy,
)
from pydantic import ValidationError


# ---------------------------------------------------------------------------
# Unset means no artificial ceiling.
# ---------------------------------------------------------------------------


def test_ct_shipped_policy_asserts_no_reasoning_ceiling() -> None:
    """The default record narrows nothing. This is the mandate's core claim."""
    assert DEFAULT_POLICY.selectable_reasoning_efforts is None
    assert DEFAULT_POLICY.selectable() == ALL_REASONING_EFFORTS
    assert set(DEFAULT_POLICY.selectable()) == {"none", "low", "medium", "high"}


def test_ct_unset_is_none_and_never_a_large_sentinel() -> None:
    """POSITIVE CONTROL against the "just use a big number" anti-fix.

    The mandate forbids substituting an enormous replacement constant for a
    removed ceiling: a large sentinel is still a ceiling, and one that will be
    hit some day and be unexplainable. Absence must be encoded in the TYPE.
    """
    field = CognitionPolicy.model_fields["selectable_reasoning_efforts"]
    assert field.default is None
    assert not isinstance(field.default, int)


def test_ct_every_level_is_selectable_under_the_shipped_policy() -> None:
    for level in ALL_REASONING_EFFORTS:
        assert DEFAULT_POLICY.resolve_reasoning_effort(level) == level


# ---------------------------------------------------------------------------
# Resolution: absence vs an explicit choice.
# ---------------------------------------------------------------------------


def test_ct_no_preference_takes_the_policy_default() -> None:
    assert DEFAULT_POLICY.default_reasoning_effort == "none"
    assert DEFAULT_POLICY.resolve_reasoning_effort(None) == "none"


def test_ct_the_owner_can_raise_the_default_for_everyone() -> None:
    """The capability the compiled pin removed: granting more deliberation."""
    policy = CognitionPolicy(default_reasoning_effort="high")
    assert policy.resolve_reasoning_effort(None) == "high"
    # An explicit lower choice is still honoured — a default is not a floor.
    assert policy.resolve_reasoning_effort("none") == "none"


def test_ct_an_explicit_choice_is_not_coerced() -> None:
    """POSITIVE CONTROL for the removed coercion.

    If `_pin_reasoning_effort` is ever reinstated anywhere on this path, this is
    the assertion that fails.
    """
    assert DEFAULT_POLICY.resolve_reasoning_effort("high") == "high"
    assert DEFAULT_POLICY.resolve_reasoning_effort("medium") == "medium"


# ---------------------------------------------------------------------------
# An operator MAY narrow. That is configuration, not a compiled ceiling.
# ---------------------------------------------------------------------------


def test_ct_operator_narrowing_is_honoured_and_logged(caplog) -> None:
    caplog.set_level(logging.WARNING)
    policy = CognitionPolicy(selectable_reasoning_efforts=("none", "low"))

    assert policy.resolve_reasoning_effort("low") == "low"
    assert policy.resolve_reasoning_effort("high") == "none"

    assert "level_not_selectable" in caplog.text
    assert "'high'" in caplog.text


def test_ct_narrowing_never_raises_at_the_wire() -> None:
    """A narrowed set must not 422 an already-deployed client.

    The client cannot know the operator narrowed the set mid-session; refusing
    the turn would take chat down for everyone still holding the old bundle.
    """
    policy = CognitionPolicy(selectable_reasoning_efforts=("none",))
    for level in ALL_REASONING_EFFORTS:
        assert policy.resolve_reasoning_effort(level) in policy.selectable()


def test_ct_an_empty_selectable_set_is_refused() -> None:
    """Empty is not how you say "no ceiling" — unset is."""
    with pytest.raises((CognitionPolicyError, ValidationError)):
        CognitionPolicy(selectable_reasoning_efforts=())


def test_ct_a_default_outside_the_selectable_set_is_refused() -> None:
    """Otherwise every turn falls back to a level the same policy forbids."""
    with pytest.raises((CognitionPolicyError, ValidationError)):
        CognitionPolicy(
            default_reasoning_effort="high",
            selectable_reasoning_efforts=("none", "low"),
        )


def test_ct_a_repeated_level_is_refused() -> None:
    with pytest.raises((CognitionPolicyError, ValidationError)):
        CognitionPolicy(selectable_reasoning_efforts=("none", "none"))


def test_ct_an_unknown_level_cannot_enter_the_policy() -> None:
    """POSITIVE CONTROL: the record is typed by the wire contract too."""
    with pytest.raises(ValidationError):
        CognitionPolicy(selectable_reasoning_efforts=("none", "ultra"))
    with pytest.raises(ValidationError):
        CognitionPolicy(default_reasoning_effort="ultra")


def test_ct_the_policy_record_is_frozen_and_closed() -> None:
    """Frozen: nothing mutates the record in place. Closed: no stray field
    silently becomes a new ceiling nobody validates."""
    policy = CognitionPolicy()
    with pytest.raises(ValidationError):
        policy.default_reasoning_effort = "high"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        CognitionPolicy(max_reasoning_tokens=4000)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Persistence: durable, versioned, re-read per call.
# ---------------------------------------------------------------------------


def test_ct_absent_file_yields_the_shipped_policy(tmp_path) -> None:
    assert load_policy(path=tmp_path / "nothing.json") == DEFAULT_POLICY


def test_ct_save_then_load_round_trips(tmp_path) -> None:
    target = tmp_path / "cognition.v1.json"
    written = save_policy(CognitionPolicy(default_reasoning_effort="medium"), path=target)
    assert target.exists()
    reloaded = load_policy(path=target)
    assert reloaded.default_reasoning_effort == "medium"
    assert reloaded.policy_version == written.policy_version
    assert reloaded.revision == written.revision


def test_ct_each_write_advances_version_and_revision(tmp_path) -> None:
    """The writer computes the version. An operator never types one, so two
    operators cannot invent a collision that reads as a stale write."""
    target = tmp_path / "cognition.v1.json"
    first = save_policy(CognitionPolicy(default_reasoning_effort="low"), path=target)
    second = save_policy(CognitionPolicy(default_reasoning_effort="high"), path=target)

    assert second.revision == first.revision + 1
    assert second.policy_version != first.policy_version
    assert first.revision == DEFAULT_POLICY.revision + 1


def test_ct_policy_is_reread_on_every_call_not_cached(tmp_path) -> None:
    """The property the whole design depends on.

    An Owner who changes the setting expects the NEXT message to honour it. A
    process-lifetime cache would make the console look broken until somebody
    restarted the container — the reason `routing_policy.load_policy` is
    uncached, and the reason this one is too.
    """
    target = tmp_path / "cognition.v1.json"
    save_policy(CognitionPolicy(default_reasoning_effort="none"), path=target)
    assert load_policy(path=target).resolve_reasoning_effort(None) == "none"

    # Same process, same interpreter, no restart, no cache clear.
    save_policy(CognitionPolicy(default_reasoning_effort="high"), path=target)
    assert load_policy(path=target).resolve_reasoning_effort(None) == "high"


def test_ct_a_corrupt_file_falls_back_loudly_and_never_to_a_ceiling(tmp_path, caplog) -> None:
    """Malformed input is treated as UNSET, not as the old compiled default.

    A cognition policy that failed closed would mean "no reasoning may happen",
    which is worse than ignoring a bad edit and saying so. But the fallback must
    be the unset record — if a corrupt file could quietly reinstate a narrowed
    set, corruption would become a way to impose a ceiling.
    """
    target = tmp_path / "cognition.v1.json"
    target.write_text("{not json at all", encoding="utf-8")

    caplog.set_level(logging.ERROR)
    policy = load_policy(path=target)

    assert policy == DEFAULT_POLICY
    assert policy.selectable_reasoning_efforts is None
    assert "unreadable_falling_back_to_default" in caplog.text


def test_ct_a_contract_violating_file_falls_back(tmp_path, caplog) -> None:
    """Well-formed JSON that breaks the contract takes the same path."""
    target = tmp_path / "cognition.v1.json"
    target.write_text(
        json.dumps({"default_reasoning_effort": "ultra"}),
        encoding="utf-8",
    )
    caplog.set_level(logging.ERROR)
    assert load_policy(path=target) == DEFAULT_POLICY
    assert "unreadable_falling_back_to_default" in caplog.text


def test_ct_persisted_document_carries_no_content(tmp_path) -> None:
    """The record holds policy, never user data."""
    target = tmp_path / "cognition.v1.json"
    save_policy(CognitionPolicy(selectable_reasoning_efforts=("none", "high")), path=target)
    document = json.loads(target.read_text(encoding="utf-8"))
    assert set(document) == {
        "schema_version",
        "policy_version",
        "revision",
        "default_reasoning_effort",
        "selectable_reasoning_efforts",
    }
