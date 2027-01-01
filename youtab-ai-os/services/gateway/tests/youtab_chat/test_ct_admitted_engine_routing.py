"""Contract tests — activation must change what actually serves a request.

Governance that cannot route is a dead end; routing that ignores governance
is a security hole. These pin the narrow band between the two: ONLY an engine
that satisfies all seven governance states may be selected, capability is
still required on top of admission, and when nothing qualifies the existing
Ollama/Qwen decision is left untouched.
"""

from __future__ import annotations

import logging

import pytest
from app.engine_registry.activation import EngineActivationService, GovernanceState
from app.engine_registry.contracts import OWNER_IDENTITY
from app.youtab_chat import capability_routing as cr

K3 = "moonshot.kimi_k3"
CODER = "moonshot.kimi_k2_7_code"
SEQUENCE = [
    (GovernanceState.OWNER_AUTHORIZATION, "owner/auth"),
    (GovernanceState.CREDENTIAL_INSTALLATION, "container/key-present"),
    (GovernanceState.EVALUATION, "probe/models-200"),
    (GovernanceState.RUNTIME_ACTIVATION, "deploy/sha"),
    (GovernanceState.ROUTE_ELIGIBILITY, "owner/route"),
    (GovernanceState.PRODUCTION_ADMISSION, "owner/admit"),
    (GovernanceState.ENABLED, "owner/enable"),
]


@pytest.fixture
def journal(tmp_path, monkeypatch):
    path = tmp_path / "journal.jsonl"
    monkeypatch.setenv("ENGINE_ACTIVATION_JOURNAL", str(path))
    return path


def _activate(journal, engine_id):
    svc = EngineActivationService(journal_path=journal)
    for state, ev in SEQUENCE:
        svc.record(engine_id=engine_id, state=state, actor=OWNER_IDENTITY, evidence_ref=ev)


def test_ct_no_activation_means_no_override(journal):
    """Empty journal -> selector decision untouched, Qwen keeps serving."""
    assert cr.resolve_admitted_engine(prompt="write code for me", has_image=False) is None


def test_ct_partially_activated_engine_is_never_selected(journal):
    """Six of seven states is not admission."""
    svc = EngineActivationService(journal_path=journal)
    for state, ev in SEQUENCE[:-1]:  # everything except ENABLED
        svc.record(engine_id=K3, state=state, actor=OWNER_IDENTITY, evidence_ref=ev)
    assert cr.resolve_admitted_engine(prompt="write code for me", has_image=False) is None


def test_ct_fully_activated_engine_is_selected_for_its_tier(journal, caplog):
    """The whole point: activation changes what serves the request.

    The prompt moved from a code question to a DOCUMENT turn on 2026-08-06.
    kimi-k3 backs Pirouz v2.0, and the Owner scoped that engine to reading and
    writing files rather than answering chat — so it is deliberately absent
    from ``TEXT_LADDER`` and from every other tier's fallback chain.

    Worth being explicit about why the old prompt used to work here: it did not
    reach k3 through k3's tier at all. "write code for me" classified as
    complex, asked for Alpha, found nothing admitted, and then fell into a pass
    that walked the registry in ALPHABETICAL order and took the first admitted
    engine it saw — which, with only k3 activated, was k3. The assertion passed
    for a reason that had nothing to do with tiers.
    """
    _activate(journal, K3)
    with caplog.at_level(logging.WARNING):
        identity = cr.resolve_admitted_engine(
            prompt="what does this file say?", has_image=False, has_document=True
        )
    assert identity is not None, "an admitted engine must be selectable"
    assert identity.provider == "moonshot"
    assert identity.variant == "kimi-k3"
    blob = "\n".join(r.getMessage() for r in caplog.records)
    assert "outcome=admitted_engine_selected" in blob
    assert "fallback_used=false" in blob


def test_ct_activating_one_engine_does_not_select_another(journal):
    """Only kimi-k3 is authorized; the coder tier must stay unreachable.

    Pinned to a HEALTHY local runtime: with the local engine serving, a simple
    prompt legitimately stays on it and no override happens. The unavailable
    case is a different contract with its own tests, where an admitted engine
    deliberately DOES take over.
    """
    _activate(journal, K3)
    svc = EngineActivationService(journal_path=journal)
    assert svc.routable_engine_ids() == {K3}
    # A simple prompt maps to a tier k3 does not own -> no override.
    assert cr.resolve_admitted_engine(prompt="hi", has_image=False, local_available=True) is None


def test_ct_admission_does_not_confer_sight(journal):
    """An image turn must not land on an admitted but text-only engine."""
    _activate(journal, K3)  # kimi-k3 is registered modalities=["text"]
    assert cr.resolve_admitted_engine(prompt="write code", has_image=True) is None


def test_ct_revocation_immediately_stops_selection(journal):
    """Pulling an engine takes effect at once, with no redeploy.

    Uses a document turn for the same reason as
    ``test_ct_fully_activated_engine_is_selected_for_its_tier``: that is the
    only kind of turn kimi-k3's tier is admitted to serve.
    """
    _activate(journal, K3)
    assert (
        cr.resolve_admitted_engine(prompt="read this", has_image=False, has_document=True)
        is not None
    )
    EngineActivationService(journal_path=journal).revoke(
        engine_id=K3,
        state=GovernanceState.PRODUCTION_ADMISSION,
        actor=OWNER_IDENTITY,
        reason="incident",
    )
    assert cr.resolve_admitted_engine(prompt="write code", has_image=False) is None


def test_ct_unreadable_journal_degrades_to_fallback(journal):
    """Governance failure must never break chat — it must fall back."""
    journal.write_text("{corrupt\n", encoding="utf-8")
    assert cr.resolve_admitted_engine(prompt="write code", has_image=False) is None


def test_ct_endpoint_applies_the_override(journal):
    """Static proof the endpoint consumes the resolver, not just imports it."""
    import ast
    import pathlib

    import app.youtab_chat.endpoint as endpoint

    tree = ast.parse(pathlib.Path(endpoint.__file__).read_text(encoding="utf-8"))
    # ADR-0038 split the route into `post_chat_message` (opens the cognitive
    # turn, wraps the rest in the Brain's setup guard) and `_serve_chat_turn`
    # (the linear pipeline). Both halves are one chat turn, so the guard reads
    # both — narrowing it to one name would let the property silently stop
    # being checked.
    handlers = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.AsyncFunctionDef)
        and n.name in ("post_chat_message", "_serve_chat_turn")
    ]
    assert len(handlers) == 2, "the chat turn is no longer where this guard looks"
    src = "\n".join(ast.unparse(handler) for handler in handlers)
    assert "resolve_admitted_engine" in src
    assert "model_identity" in src, "the resolved identity must replace the decision's"
