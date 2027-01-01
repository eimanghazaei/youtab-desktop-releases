"""Regression tests for the step-up scope catalogue.

Guards the bug fixed in ``fix/step-up-cognitive-flag-scope``: the
``cognitive_flag_change`` scope was declared as a required step-up scope
by :mod:`app.admin.cognitive_flags_routes` (constant
``STEP_UP_SCOPE_COGNITIVE_FLAG_CHANGE``) but was missing from
:data:`app.auth.step_up_models.VALID_SCOPES`. That mismatch made
``POST /v1/auth/step-up/request {"scope": "cognitive_flag_change"}``
fail with ``400 Unknown step-up scope`` (the System-A email-OTP flow
validates every request scope against ``VALID_SCOPES``).

These are unit/service-level tests (no live DB / TestClient), matching
the established convention of this suite. The full HTTP end-to-end
(enrol TOTP → ``/v1/auth/mfa/verify`` → PATCH cognitive flag → 200) is
verified live against the dev gateway; see the PR description.

Note on the two step-up systems (relevant to why the fix is scoped the
way it is):

* **System A** — ``/v1/auth/step-up/request`` + ``/confirm`` → emailed
  OTP → JWT ``step_up_token``, enforced by ``require_step_up`` /
  ``verify_step_up_token``. This flow validates the request scope
  against ``VALID_SCOPES``. **This is the flow the reported 400 lived
  in, and the flow this fix repairs.**
* **System B** — ``/v1/auth/mfa/verify`` (TOTP) / WebAuthn step-up →
  ``MfaStepUpGrant`` → ``has_valid_step_up``. This flow does *not*
  consult ``VALID_SCOPES``; scopes like ``password_reset`` and
  ``mfa_recovery`` live only here. The cognitive-flag PATCH route gates
  on System B, so it was independently authorizable via TOTP the whole
  time.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from app.admin import cognitive_flags_routes as flag_routes
from app.auth import step_up_models
from app.auth import step_up_service as svc
from app.auth.step_up_templates import SCOPE_LABELS

# ---------------------------------------------------------------------------
# The models/route constant sync — the test that would have caught the bug.
# ---------------------------------------------------------------------------


def test_cognitive_flag_change_registered_in_valid_scopes():
    """The scope required by the cognitive-flag route must be accepted by
    the System-A step-up/request flow (i.e. present in VALID_SCOPES)."""
    assert step_up_models.SCOPE_COGNITIVE_FLAG_CHANGE == "cognitive_flag_change"
    assert step_up_models.SCOPE_COGNITIVE_FLAG_CHANGE in step_up_models.VALID_SCOPES


def test_route_scope_constant_matches_and_is_registered():
    """The route's own scope constant must equal the models constant and
    be a member of VALID_SCOPES. Drift on either side reintroduces the
    ``400 Unknown step-up scope`` regression for this scope."""
    assert (
        flag_routes.STEP_UP_SCOPE_COGNITIVE_FLAG_CHANGE
        == step_up_models.SCOPE_COGNITIVE_FLAG_CHANGE
    )
    assert flag_routes.STEP_UP_SCOPE_COGNITIVE_FLAG_CHANGE in step_up_models.VALID_SCOPES


def test_valid_scopes_is_exactly_the_nine_expected():
    """Anti-shrink sentinel: VALID_SCOPES holds exactly the nine known
    System-A scopes. Adding one requires updating this list deliberately;
    dropping one (e.g. the just-added cognitive_flag_change) fails here."""
    assert (
        frozenset(
            {
                "admin_write",
                "pricing",
                "hard_delete",
                "kill_switch",
                "cognitive_flag_change",
                "business_read_policy",
                "learning_adoption",
                "learning_verification",
                "credit_grant",
            }
        )
        == step_up_models.VALID_SCOPES
    )


def test_fix_is_add_only_existing_four_scopes_untouched():
    """Existing scopes remain; customer funding additionally requires a password."""
    for scope in ("admin_write", "pricing", "hard_delete", "kill_switch"):
        assert scope in step_up_models.VALID_SCOPES
    assert frozenset({"hard_delete", "kill_switch", "credit_grant"}) == step_up_models.SCOPES_REQUIRING_PASSWORD
    # cognitive_flag_change does not gain a password requirement.
    assert (
        step_up_models.SCOPE_COGNITIVE_FLAG_CHANGE not in step_up_models.SCOPES_REQUIRING_PASSWORD
    )


def test_learning_adoption_has_an_exact_registered_scope():
    """Production learning mutations must never reuse a broad admin scope."""
    assert step_up_models.SCOPE_LEARNING_ADOPTION == "learning_adoption"
    assert step_up_models.SCOPE_LEARNING_ADOPTION in step_up_models.VALID_SCOPES
    assert step_up_models.SCOPE_LEARNING_ADOPTION not in step_up_models.SCOPES_REQUIRING_PASSWORD


def test_learning_verification_has_distinct_registered_scope():
    assert step_up_models.SCOPE_LEARNING_VERIFICATION == "learning_verification"
    assert step_up_models.SCOPE_LEARNING_VERIFICATION in step_up_models.VALID_SCOPES
    assert step_up_models.SCOPE_LEARNING_VERIFICATION != step_up_models.SCOPE_LEARNING_ADOPTION


# ---------------------------------------------------------------------------
# OTP-email label kept in sync (so the branded email never falls back to
# the raw scope tag for a valid scope).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scope", sorted(step_up_models.VALID_SCOPES - {step_up_models.SCOPE_LEARNING_ADOPTION})
)
def test_every_valid_scope_has_a_human_email_label(scope):
    """render_step_up_otp_email resolves scope → human label via
    SCOPE_LABELS; every VALID_SCOPE must have one so the OTP email shows
    a readable action instead of a raw machine tag."""
    assert scope in SCOPE_LABELS
    assert SCOPE_LABELS[scope] and SCOPE_LABELS[scope] != scope


def test_learning_adoption_scope_uses_safe_raw_label_until_template_owner_adds_copy():
    """The exact scope remains requestable without widening this workstream's file ownership."""
    assert step_up_models.SCOPE_LEARNING_ADOPTION not in SCOPE_LABELS


# ---------------------------------------------------------------------------
# Service boundary — request_step_up admits the scope (the exact gate the
# reported 400 came from) and still rejects genuinely unknown scopes.
# ---------------------------------------------------------------------------


def _fake_caller():
    caller = MagicMock()
    caller.id = "u_test"
    caller.tenant_id = "_platform"
    caller.email = "test@local"
    caller.username = "test@local"
    return caller


def test_request_step_up_admits_cognitive_flag_change(monkeypatch):
    """``request_step_up`` must get PAST the scope guard for
    ``cognitive_flag_change`` (no ScopeInvalidError). Rate-limit query
    and email delivery are stubbed so only the scope gate + happy path
    are exercised."""
    monkeypatch.setattr(svc, "_count_recent", lambda *a, **k: 0)
    monkeypatch.setattr(svc.email_sender, "send", lambda *a, **k: None)

    db = MagicMock()
    result = svc.request_step_up(
        db,
        caller=_fake_caller(),
        scope="cognitive_flag_change",
        password=None,
    )
    # Reached the end without ScopeInvalidError → the scope is accepted.
    assert result is not None
    # A StepUpPending row was created for this scope (the request got past
    # the scope guard into the happy path).
    added_types = {type(c.args[0]).__name__ for c in db.add.call_args_list}
    assert "StepUpPending" in added_types
    db.commit.assert_called()


def test_request_step_up_admits_learning_adoption(monkeypatch):
    """The exact Learning scope must be mintable; a broad admin token is insufficient."""
    monkeypatch.setattr(svc, "_count_recent", lambda *a, **k: 0)
    monkeypatch.setattr(svc.email_sender, "send", lambda *a, **k: None)

    db = MagicMock()
    result = svc.request_step_up(
        db,
        caller=_fake_caller(),
        scope=step_up_models.SCOPE_LEARNING_ADOPTION,
        password=None,
    )

    assert result is not None
    row = next(
        call.args[0]
        for call in db.add.call_args_list
        if type(call.args[0]).__name__ == "StepUpPending"
    )
    assert row.scope == step_up_models.SCOPE_LEARNING_ADOPTION
    # The established service commits once after abandoning any previous
    # pending challenge and once after persisting the replacement challenge.
    assert db.commit.call_count == 2


def test_request_step_up_still_rejects_unknown_scope(monkeypatch):
    """The guard is intact: a genuinely unknown scope still raises
    ScopeInvalidError (we did not weaken validation)."""
    monkeypatch.setattr(svc, "_count_recent", lambda *a, **k: 0)
    monkeypatch.setattr(svc.email_sender, "send", lambda *a, **k: None)

    with pytest.raises(svc.ScopeInvalidError):
        svc.request_step_up(
            db=MagicMock(),
            caller=_fake_caller(),
            scope="totally_made_up_scope",
            password=None,
        )
