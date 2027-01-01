"""Security unit tests for the Agent Runtime consent gate.

An Agent Runtime run is expensive and effectful, so it may only start when the
person who owns the turn explicitly approved THAT work. These tests pin the
properties that make the approval trustworthy:

* **A01 / BOLA** — an approval is bound to one tenant, one user, one thread and
  one task. Another user's valid token, or the same user's token replayed on a
  different thread or against different text, does not authorise a run.
* **Integrity** — the token is signed; a tampered or forged one is rejected, and
  verification is constant-time so a signature cannot be guessed byte by byte.
* **Bounded replay** — the token expires, and an approved run carries a stable
  idempotency key so re-submitting one approval cannot be billed twice.
* **Fail-closed** — every malformed input returns False rather than raising, so
  a bad token is a normal "not approved", never a 500.
* **ADR-0020** — the card names no provider, model or engine.
"""

from __future__ import annotations

import time

import pytest
from app.agents import chat_delegation as cd
from app.core.brand_lint import find_brand_leaks


class _Settings:
    jwt_secret = "unit-test-secret-not-a-real-key"


@pytest.fixture(autouse=True)
def _stub_settings(monkeypatch):
    monkeypatch.setattr(cd, "get_settings", lambda: _Settings())


_ID = {"tenant_id": "org-A", "user_id": "user-1", "thread_id": "thread-9"}
_TASK = "translate this report and give me a PDF"


def _mint(**overrides) -> str:
    return cd.make_delegation_proposal(**{**_ID, "task": _TASK, **overrides})


def test_round_trip_approves_the_same_task():
    token = _mint()
    assert cd.verify_delegation_proposal(token, **_ID, task=_TASK) is True


def test_another_user_cannot_redeem_the_approval():
    """A01/BOLA: user B presenting user A's genuine token starts no run."""
    token = _mint()
    assert cd.verify_delegation_proposal(token, **{**_ID, "user_id": "user-2"}, task=_TASK) is False


def test_another_tenant_cannot_redeem_the_approval():
    token = _mint()
    assert (
        cd.verify_delegation_proposal(token, **{**_ID, "tenant_id": "org-B"}, task=_TASK) is False
    )


def test_approval_does_not_carry_to_another_thread():
    token = _mint()
    assert (
        cd.verify_delegation_proposal(token, **{**_ID, "thread_id": "thread-other"}, task=_TASK)
        is False
    )


def test_approved_work_cannot_be_swapped_for_different_work():
    """The signature stays valid only for the exact text the user saw."""
    token = _mint()
    assert cd.verify_delegation_proposal(token, **_ID, task="wire me $10,000") is False


def test_surrounding_whitespace_is_not_a_different_task():
    token = _mint()
    assert cd.verify_delegation_proposal(token, **_ID, task=f"  {_TASK}\n") is True


def test_expired_approval_is_refused(monkeypatch):
    token = _mint()
    monkeypatch.setattr(cd.time, "time", lambda: time.time() + cd._PROPOSAL_TTL_SECONDS + 1)
    assert cd.verify_delegation_proposal(token, **_ID, task=_TASK) is False


def test_tampered_signature_is_refused():
    body, _, signature = _mint().partition(".")
    flipped = ("B" if signature[0] != "B" else "C") + signature[1:]
    assert cd.verify_delegation_proposal(f"{body}.{flipped}", **_ID, task=_TASK) is False


def test_tampered_claims_are_refused():
    """Re-encoding the claims for another user invalidates the signature."""
    import base64
    import json

    body, _, signature = _mint().partition(".")
    claims = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    claims["u"] = "user-2"
    forged = (
        base64.urlsafe_b64encode(json.dumps(claims, sort_keys=True, separators=(",", ":")).encode())
        .decode()
        .rstrip("=")
    )
    assert (
        cd.verify_delegation_proposal(
            f"{forged}.{signature}", **{**_ID, "user_id": "user-2"}, task=_TASK
        )
        is False
    )


@pytest.mark.parametrize("token", ["", ".", "garbage", "a.b", "!!!.???", "x" * 2000])
def test_malformed_tokens_fail_closed_without_raising(token):
    assert cd.verify_delegation_proposal(token, **_ID, task=_TASK) is False


def test_a_different_signing_secret_cannot_verify(monkeypatch):
    """A token minted under one deployment's secret is not valid under another."""
    token = _mint()

    class _Other:
        jwt_secret = "a-completely-different-secret"

    monkeypatch.setattr(cd, "get_settings", lambda: _Other())
    assert cd.verify_delegation_proposal(token, **_ID, task=_TASK) is False


def test_idempotency_key_is_stable_per_approval_and_unique_across_them():
    token = _mint()
    assert cd.proposal_idempotency_key(token) == cd.proposal_idempotency_key(token)
    assert cd.proposal_idempotency_key(token) != cd.proposal_idempotency_key(_mint(task="other"))


def test_language_defaults_to_english_and_follows_persian_script():
    assert cd.proposal_language("make me a PDF") == "en"
    # Transliterated Persian is Latin script and stays on the English default.
    assert cd.proposal_language("file ro tarjome kon") == "en"
    assert cd.proposal_language("این فایل را ترجمه کن") == "fa"


def test_card_is_a_fixed_template_with_no_brand_leak():
    """LLM01: the consent wording is server-authored, and ADR-0020 forbids naming
    a provider/model on a user-facing surface."""
    payload = cd.proposal_payload(token=_mint(), task=_TASK)
    assert payload["language"] == "en"
    assert payload["actions"] == {"send": "Send", "cancel": "Cancel"}
    assert find_brand_leaks(payload["message"]) == []
    assert payload["approval"]


def test_persian_card_uses_persian_labels():
    payload = cd.proposal_payload(token=_mint(), task="این فایل را ترجمه کن")
    assert payload["language"] == "fa"
    assert payload["actions"]["send"] == "ارسال"


def test_approval_is_bound_to_the_attachment_set():
    """An approval covers the WHOLE request. "Summarise this" approved over one
    file must not be redeemable with a different file attached — otherwise the
    agent acts on a document the user never saw."""
    token = cd.make_delegation_proposal(**_ID, task=_TASK, file_ids=["f-1"])
    assert cd.verify_delegation_proposal(token, **_ID, task=_TASK, file_ids=["f-1"]) is True
    assert cd.verify_delegation_proposal(token, **_ID, task=_TASK, file_ids=["f-2"]) is False
    assert cd.verify_delegation_proposal(token, **_ID, task=_TASK, file_ids=[]) is False
    # Nor may an extra file be smuggled alongside the approved one.
    assert cd.verify_delegation_proposal(token, **_ID, task=_TASK, file_ids=["f-1", "f-2"]) is False


def test_attachment_order_is_part_of_the_approval():
    """Attachments are forwarded to the run as an ORDERED list, so a reordered
    list is a different request. A consent signature takes the stricter reading:
    it must not be reusable across an ordering the user did not see."""
    token = cd.make_delegation_proposal(**_ID, task=_TASK, file_ids=["f-1", "f-2"])
    assert cd.verify_delegation_proposal(token, **_ID, task=_TASK, file_ids=["f-1", "f-2"]) is True
    assert cd.verify_delegation_proposal(token, **_ID, task=_TASK, file_ids=["f-2", "f-1"]) is False


def test_a_text_only_approval_cannot_gain_attachments():
    """The common case: approved with no files, redeemed with one."""
    token = cd.make_delegation_proposal(**_ID, task=_TASK)
    assert cd.verify_delegation_proposal(token, **_ID, task=_TASK) is True
    assert cd.verify_delegation_proposal(token, **_ID, task=_TASK, file_ids=["f-1"]) is False
