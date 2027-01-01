"""Contract tests — which request goes to which model, as data the Owner sets.

The Owner's question was *naghshe model ke chandomin darkhast behesh bere*: what
is this model's role, and which request goes to it? The answer used to be a
tuple literal in ``capability_routing``, so reordering the ladder — the single
decision that determines whether an ordinary greeting costs money — required a
code change and a deploy.

Two properties matter and both are here:

* the order the Owner sets is the order requests actually climb;
* a deployment that never opens the console behaves EXACTLY as it did before
  this file existed, which is what makes the change safe to ship.

The second is checked first, because it is the one a reviewer should be able to
confirm without reading the rest.
"""

from __future__ import annotations

import pytest
from app.youtab_chat import capability_routing as cr
from app.youtab_chat import routing_policy as rp

ECO, AMOUR, ALPHA = cr.TIER_ECO, cr.TIER_AMOUR, cr.TIER_ALPHA


@pytest.fixture
def policy_file(tmp_path, monkeypatch):
    """Point every read and write at a temp file. No test touches a real one."""
    path = tmp_path / "routing.v1.json"
    monkeypatch.setattr(rp, "ROUTING_POLICY_PATH", path)
    return path


def _save(policy_file, **overrides):
    payload = {
        "text_ladder": (ECO, AMOUR, ALPHA),
        "image_tier": cr.TIER_HOMA,
        "heavy_image_tier": cr.TIER_HOMA,
        "document_tier": cr.TIER_PIROUZ,
    }
    payload.update(overrides)
    return rp.save_policy(rp.RoutingPolicy(**payload), path=policy_file)


# ---------------------------------------------------------------------------
# The safety property: absence changes nothing.
# ---------------------------------------------------------------------------


def test_ct_no_policy_file_means_exactly_the_shipped_ladder(policy_file) -> None:
    """A deployment that never opens the console must be untouched by this.

    The default is byte-for-byte the tuple the code used to hold, so shipping
    the editable version cannot move a single request on its own.
    """
    assert not policy_file.exists()
    assert rp.load_policy(path=policy_file).text_ladder == cr.TEXT_LADDER
    assert cr.select_tier("hello", has_image=False, image_capable=[cr.TIER_HOMA]) == ECO


def test_ct_an_unreadable_policy_falls_back_rather_than_failing_closed(policy_file) -> None:
    """A corrupt file must not take chat down.

    Deny-by-default is right for admission and wrong here: "no engine may
    answer" is a worse outcome than an ignored edit, and the operator who broke
    the file gets a loud log line either way.
    """
    policy_file.write_text("{ not json at all", encoding="utf-8")
    assert rp.load_policy(path=policy_file).text_ladder == cr.TEXT_LADDER

    policy_file.write_text('{"text_ladder": []}', encoding="utf-8")
    assert rp.load_policy(path=policy_file).text_ladder == cr.TEXT_LADDER


# ---------------------------------------------------------------------------
# The capability: the order the Owner sets is the order that runs.
# ---------------------------------------------------------------------------


def test_ct_reordering_the_ladder_moves_the_first_answer(policy_file) -> None:
    """The whole point, stated as directly as it can be.

    Position 1 answers first. Putting a different tier there changes which
    engine takes an ordinary turn, with no deploy.
    """
    assert cr.select_tier("hello", has_image=False, image_capable=[cr.TIER_HOMA]) == ECO
    _save(policy_file, text_ladder=(AMOUR, ECO, ALPHA))
    assert cr.select_tier("hello", has_image=False, image_capable=[cr.TIER_HOMA]) == AMOUR


def test_ct_the_last_rung_is_the_one_a_very_heavy_turn_reaches(policy_file) -> None:
    """Very heavy is keyed on the ladder's TOP, not on a hardcoded tier name.

    Otherwise reordering the ladder would leave heavy work still escalating to
    whichever tier used to be last — the reorder would look applied and the
    expensive path would not have moved.
    """
    huge = "x" * 9000
    assert cr.select_tier(huge, has_image=False, image_capable=[cr.TIER_HOMA]) == ALPHA
    _save(policy_file, text_ladder=(ECO, ALPHA, AMOUR))
    assert cr.select_tier(huge, has_image=False, image_capable=[cr.TIER_HOMA]) == AMOUR


def test_ct_the_second_rung_answers_when_the_first_is_unavailable(policy_file) -> None:
    """Local-first is about POSITION, not about a tier called Eco.

    The cheapest rung is the on-device one; naming Eco in the fallback would
    silently re-hardcode the thing that just became editable.
    """
    _save(policy_file, text_ladder=(AMOUR, ALPHA, ECO))
    served = cr.select_tier(
        "hello", has_image=False, local_available=False, image_capable=[cr.TIER_HOMA]
    )
    assert served == ALPHA


def test_ct_the_fallback_chain_is_derived_from_the_order_not_transcribed() -> None:
    """One ordering, not two that must agree.

    The chain used to be a hand-written table beside the ladder. Once the order
    became editable, the two would have disagreed the first time an Owner moved
    a tier — leaving a fallback that still escalated into a rung the Owner had
    demoted.
    """
    policy = rp.RoutingPolicy(text_ladder=(ECO, AMOUR, ALPHA))
    assert policy.fallback_chain(ECO) == (ECO, AMOUR, ALPHA)
    assert policy.fallback_chain(AMOUR) == (AMOUR, ECO, ALPHA)
    assert policy.fallback_chain(ALPHA) == (ALPHA, ECO, AMOUR)

    reordered = rp.RoutingPolicy(text_ladder=(AMOUR, ECO, ALPHA))
    assert reordered.fallback_chain(AMOUR) == (AMOUR, ECO, ALPHA)
    assert reordered.fallback_chain(ECO) == (ECO, AMOUR, ALPHA)


def test_ct_the_most_expensive_rung_stays_last_in_every_chain() -> None:
    """The property the hand-written table existed to make visible.

    It survives being derived, because it is a consequence of the ladder being
    ordered by cost: walking the rest of the ladder from the cheapest rung
    reaches the dearest one last, by construction rather than by transcription.
    """
    policy = rp.RoutingPolicy(text_ladder=(ECO, AMOUR, ALPHA))
    for start in policy.text_ladder:
        chain = policy.fallback_chain(start)
        if start != ALPHA:
            assert chain[-1] == ALPHA, f"{start} escalates to {chain[-1]} before the top rung"


def test_ct_a_special_turn_never_spills_into_the_text_ladder() -> None:
    """Two failures this prevents, and both have happened.

    An image turn that fell to a text tier is the blind-engine bug: every layer
    reports success and the model answers as if nothing were attached. A
    document turn that fell into chat is the premium engine answering a
    question about a file.
    """
    policy = rp.RoutingPolicy(text_ladder=(ECO, AMOUR, ALPHA))
    assert policy.fallback_chain(cr.TIER_PIROUZ) == (cr.TIER_PIROUZ,)
    for tier in policy.fallback_chain(cr.TIER_HOMA):
        assert tier not in policy.text_ladder


def test_ct_the_position_of_a_tier_is_the_answer_to_which_request_goes_to_it() -> None:
    """1-based, and the number the console shows beside each tier."""
    policy = rp.RoutingPolicy(text_ladder=(ECO, AMOUR, ALPHA))
    assert policy.position_of(ECO) == 1
    assert policy.position_of(AMOUR) == 2
    assert policy.position_of(ALPHA) == 3
    assert policy.position_of(cr.TIER_PIROUZ) is None


def test_ct_reassigning_the_document_tier_moves_file_turns(policy_file) -> None:
    _save(policy_file, document_tier=cr.TIER_HOMA)
    served = cr.select_tier(
        "what does this say?", has_image=False, has_document=True, image_capable=[cr.TIER_HOMA]
    )
    assert served == cr.TIER_HOMA


def test_ct_the_stronger_vision_tier_is_the_owners_assignment(policy_file) -> None:
    """Heavy image turns take whichever tier the Owner nominates."""
    capable = [cr.TIER_HOMA, cr.TIER_SHAHIN]
    _save(policy_file, image_tier=cr.TIER_HOMA, heavy_image_tier=cr.TIER_SHAHIN)
    assert cr.select_tier("what is this?", has_image=True, image_capable=capable) == cr.TIER_HOMA
    assert (
        cr.select_tier("debug this architecture diagram", has_image=True, image_capable=capable)
        == cr.TIER_SHAHIN
    )


# ---------------------------------------------------------------------------
# Refusals — the shapes that would make a rung unreachable.
# ---------------------------------------------------------------------------


# ``RoutingPolicyError`` subclasses ValueError, and pydantic re-raises a
# validator's ValueError as a ValidationError — which is also a ValueError. So
# the refusals below are caught as ValueError and matched on the message, which
# is the part that actually has to survive: it is what the console shows.


def test_ct_a_repeated_tier_is_refused() -> None:
    """The second occurrence could never be reached, so it is a typo, not a
    policy."""
    with pytest.raises(ValueError, match="only one position"):
        rp.RoutingPolicy(text_ladder=(ECO, AMOUR, ECO))


def test_ct_the_document_tier_may_not_join_the_text_ladder() -> None:
    """Owner rule: the file engine reads and writes files, it does not answer
    chat. On the ladder it would pick up ordinary conversation."""
    with pytest.raises(ValueError, match="document tier"):
        rp.RoutingPolicy(text_ladder=(ECO, cr.TIER_PIROUZ), document_tier=cr.TIER_PIROUZ)


def test_ct_an_empty_ladder_is_refused() -> None:
    """Nowhere to send a text turn is not a policy, it is an outage."""
    with pytest.raises(ValueError):
        rp.RoutingPolicy(text_ladder=())


def test_ct_saving_advances_the_version_and_the_revision(policy_file) -> None:
    """Monotonic by construction, not by an operator typing a number.

    Two people inventing versions in a form field is how you get a collision
    that reads as a stale write.
    """
    first = _save(policy_file)
    second = _save(policy_file, text_ladder=(AMOUR, ECO, ALPHA))
    assert second.revision == first.revision + 1
    assert second.policy_version != first.policy_version


def test_ct_a_saved_policy_survives_a_round_trip(policy_file) -> None:
    _save(policy_file, text_ladder=(ALPHA, AMOUR, ECO))
    assert rp.load_policy(path=policy_file).text_ladder == (ALPHA, AMOUR, ECO)
