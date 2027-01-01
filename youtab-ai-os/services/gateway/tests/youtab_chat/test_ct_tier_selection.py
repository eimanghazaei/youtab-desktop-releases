"""Contract tests — explicit tier selection is a preference, never a bypass.

A user-facing selector must let the Owner pick K3 deterministically, while
remaining unable to reach anything the governance sequence has not admitted.
These pin both halves: selection works, and selection cannot escalate.
"""

from __future__ import annotations

import logging

import pytest
from app.core.brand_lint import find_brand_leaks
from app.engine_registry.activation import EngineActivationService
from app.engine_registry.activation import GovernanceState as G
from app.engine_registry.contracts import OWNER_IDENTITY
from app.youtab_chat import capability_routing as cr
from app.youtab_chat.schemas import ChatMessageIn

K3 = "moonshot.kimi_k3"
CODER = "moonshot.kimi_k2_7_code"
SEQ = [
    (G.OWNER_AUTHORIZATION, "owner/auth"),
    (G.CREDENTIAL_INSTALLATION, "container/key-present"),
    (G.EVALUATION, "probe/models-200"),
    (G.RUNTIME_ACTIVATION, "deploy/sha"),
    (G.ROUTE_ELIGIBILITY, "owner/route"),
    (G.PRODUCTION_ADMISSION, "owner/admit"),
    (G.ENABLED, "owner/enable"),
]


@pytest.fixture
def journal(tmp_path, monkeypatch):
    path = tmp_path / "journal.jsonl"
    monkeypatch.setenv("ENGINE_ACTIVATION_JOURNAL", str(path))
    return path


def _activate(journal, engine_id=K3):
    svc = EngineActivationService(journal_path=journal)
    for state, ev in SEQ:
        svc.record(engine_id=engine_id, state=state, actor=OWNER_IDENTITY, evidence_ref=ev)


def test_ct_schema_accepts_a_branded_tier_only():
    assert ChatMessageIn(content="hi").tier is None
    assert ChatMessageIn(content="hi", tier="Pirouz v2.0").tier == "Pirouz v2.0"


def test_ct_explicit_selection_reaches_k3_deterministically(journal, caplog):
    """The requirement: picking the tier must actually reach moonshot.kimi_k3."""
    _activate(journal)
    with caplog.at_level(logging.WARNING):
        identity = cr.resolve_admitted_engine(
            prompt="hello", has_image=False, requested_tier="Pirouz v2.0"
        )
    assert identity is not None
    assert identity.provider == "moonshot"
    assert identity.variant == "kimi-k3"
    blob = "\n".join(r.getMessage() for r in caplog.records)
    assert "engine_id=moonshot.kimi_k3" in blob
    assert "selection=explicit" in blob
    assert "fallback_used=false" in blob


def test_ct_explicit_selection_overrides_the_classifier(journal):
    """'hello' classifies simple, yet the explicit tier still wins.

    Pinned to a HEALTHY local runtime so this keeps testing what it was
    written to test — that naming a tier beats the classifier — rather than
    the availability substitution, which has its own tests.
    """
    _activate(journal)
    assert cr.resolve_admitted_engine(prompt="hello", has_image=False, local_available=True) is None
    assert (
        cr.resolve_admitted_engine(prompt="hello", has_image=False, requested_tier="Pirouz v2.0")
        is not None
    )


def test_ct_selecting_an_unadmitted_tier_cannot_escalate(journal):
    """The security property: naming a tier never reaches an un-admitted engine."""
    _activate(journal, K3)  # only K3 is admitted
    assert (
        cr.resolve_admitted_engine(prompt="hi", has_image=False, requested_tier="Coder v.01")
        is None
    ), "an un-admitted tier must not be selectable by name"


def test_ct_selecting_with_no_activation_at_all_falls_back(journal):
    assert (
        cr.resolve_admitted_engine(prompt="hi", has_image=False, requested_tier="Pirouz v2.0")
        is None
    )


def test_ct_explicit_selection_still_cannot_bypass_capability(journal):
    """Choosing a text-only tier for an image turn is refused, not honoured."""
    _activate(journal)
    assert (
        cr.resolve_admitted_engine(
            prompt="what is this", has_image=True, requested_tier="Pirouz v2.0"
        )
        is None
    )


def test_ct_unknown_tier_name_falls_back_without_erroring(journal, caplog):
    """A stale client must degrade, never break chat."""
    _activate(journal)
    with caplog.at_level(logging.WARNING):
        assert (
            cr.resolve_admitted_engine(
                prompt="hi", has_image=False, requested_tier="Nonexistent v9"
            )
            is None
        )
    assert "outcome=requested_tier_unavailable" in "\n".join(r.getMessage() for r in caplog.records)


def test_ct_selectable_tiers_lists_only_admitted_and_only_branded(journal):
    assert cr.selectable_tiers() == []
    _activate(journal)
    tiers = cr.selectable_tiers()
    assert tiers == ["Pirouz v2.0"], "only the admitted tier may be offered"
    for t in tiers:
        assert find_brand_leaks(t) == [], "tier list must never leak a substrate name"
        assert "moonshot" not in t.lower() and "kimi" not in t.lower()


def test_ct_revocation_removes_the_tier_from_the_selector(journal):
    _activate(journal)
    assert cr.selectable_tiers() == ["Pirouz v2.0"]
    EngineActivationService(journal_path=journal).revoke(
        engine_id=K3, state=G.ENABLED, actor=OWNER_IDENTITY, reason="pull"
    )
    assert cr.selectable_tiers() == [], "a revoked engine must vanish from the picker"


def test_ct_endpoint_exposes_the_listing_and_forwards_the_tier():
    """Static proof both halves are wired, not merely defined."""
    import ast
    import pathlib

    import app.youtab_chat.endpoint as endpoint

    src = pathlib.Path(endpoint.__file__).read_text(encoding="utf-8")
    assert "selectable_tiers(" in src, "GET /engines must return the live list"
    tree = ast.parse(src)
    handler = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.AsyncFunctionDef) and n.name == "post_chat_message"
    )
    assert "requested_tier" in ast.unparse(handler), "the user's tier must be forwarded"
