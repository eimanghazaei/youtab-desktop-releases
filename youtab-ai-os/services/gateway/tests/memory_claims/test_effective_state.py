"""The single effective-state derivation rule and its reconciliation."""

from __future__ import annotations

from app.memory_claims.effective_state import DerivationInputs, derive_effective_state
from app.memory_claims.enums import AssertionState


def _d(**kw):
    base = dict(
        reached_validated=False,
        has_activate=False,
        has_reject=False,
        erased=False,
        active_supersedes_targeting=False,
        active_retracts_targeting=False,
    )
    base.update(kw)
    return derive_effective_state(DerivationInputs(**base))


def test_extracted_is_the_floor():
    assert _d() is AssertionState.EXTRACTED


def test_validated_without_activation():
    assert _d(reached_validated=True) is AssertionState.VALIDATED


def test_activate_wins_over_validated():
    assert _d(reached_validated=True, has_activate=True) is AssertionState.ACTIVE


def test_reject():
    assert _d(has_reject=True) is AssertionState.REJECTED


def test_supersede_beats_active():
    assert _d(has_activate=True, active_supersedes_targeting=True) is AssertionState.SUPERSEDED


def test_retract_beats_supersede():
    assert (
        _d(has_activate=True, active_supersedes_targeting=True, active_retracts_targeting=True)
        is AssertionState.RETRACTED
    )


def test_erased_beats_everything():
    assert (
        _d(
            has_activate=True,
            active_supersedes_targeting=True,
            active_retracts_targeting=True,
            erased=True,
        )
        is AssertionState.ERASED
    )
