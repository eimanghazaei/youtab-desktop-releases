"""Contract tests — a registered engine is not a reachable engine.

The production failure these pin, stated once:

``DefaultModelSelector`` returns the first capability-matrix row, which is
``ollama.qwen3_5_9b``. The chat endpoint builds its routing context with
``provider_health=()``, which the selector reads as "all providers healthy".
So every turn the governance layer did not claim was dispatched to the local
Ollama runtime — and in production ``OLLAMA_BASE_URL`` resolves inside the
gateway container, where no daemon listens. Simple prompts died on a transport
error while every layer reported success.

Health-gating alone then proved insufficient. Pointed at a reachable tailnet
host the probe correctly reported healthy, and Automatic routing put a trivial
"Hi" straight back on the local engine — about thirteen seconds for a greeting.
Health is a fact about the world; production eligibility is the Owner's
decision. Local availability is therefore a conjunction:

    administratively_enabled AND runtime_healthy

The owner decision these encode (2026-07-27):

* the local engine stays REGISTERED and undeleted, preserved for future use;
* it is administratively disabled for production routing for now, and a
  healthy probe alone can never re-enable it;
* it is not production-selectable while its runtime is unproven either;
* Automatic routing takes an admitted, capable, executor-bound engine instead
  — Pirouz v2.0 for the current inventory;
* an EXPLICIT choice of an unavailable tier gets a branded error, never a
  silent substitution.

Nothing here probes a real daemon: availability is injected, so the suite is
deterministic on a machine with or without Ollama installed.
"""

from __future__ import annotations

import logging
import time

import pytest
from app.core.brand_lint import find_brand_leaks
from app.engine_registry import get_engine_registry
from app.engine_registry.activation import EngineActivationService
from app.engine_registry.activation import GovernanceState as G
from app.engine_registry.contracts import OWNER_IDENTITY
from app.youtab_chat import capability_routing as cr
from app.youtab_chat import runtime_availability as ra

K3 = "moonshot.kimi_k3"
ECO_ENGINE = "ollama.qwen3_5_9b"
ECO_TIER = "Eco v.01"
PIROUZ_TIER = "Pirouz v2.0"
#: The ladder's second rung — where a light turn goes when the local engine is
#: unavailable. Named here so the fallback tests assert against the tier the
#: policy names rather than against whichever engine id happens to sort first.
AMOUR_ENGINE = "deepseek.v4_flash"
AMOUR_TIER = "Amour v0.3"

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


@pytest.fixture(autouse=True)
def _clear_probe_cache():
    """The availability verdict is process-cached; never leak it across tests."""
    ra.reset_availability_cache()
    yield
    ra.reset_availability_cache()


def _activate(journal, engine_id=K3):
    svc = EngineActivationService(journal_path=journal)
    for state, ev in SEQ:
        svc.record(engine_id=engine_id, state=state, actor=OWNER_IDENTITY, evidence_ref=ev)


def _engine(engine_id: str):
    return next(e for e in get_engine_registry().snapshot.engines if e.engine_id == engine_id)


# ---------------------------------------------------------------------------
# Preservation — the local engine is disabled for routing, NOT removed.
# ---------------------------------------------------------------------------


def test_ct_local_engine_is_still_registered():
    """Owner requirement 1+2: preserved for future use, never deleted."""
    engine = _engine(ECO_ENGINE)
    assert engine.provider_id == "ollama"
    assert engine.model_id == "qwen3.5:9b"
    assert cr._alias_of(engine) == ECO_TIER, "the Eco tier definition must survive"


def test_ct_local_engine_keeps_its_executor_binding():
    """Local-runtime executor support is retained, ready for reactivation."""
    assert cr._has_executor(_engine(ECO_ENGINE)), "OllamaExecutor binding must remain"


def test_ct_local_engine_is_still_first_in_the_capability_matrix():
    """The registry projection is untouched: this is a routing gate, not a
    registry edit. Mutating the matrix would be a second registry."""
    assert _engine(ECO_ENGINE).legacy_projection.capability_matrix_order == 0


def test_ct_registry_still_classifies_the_local_engine_as_local():
    assert cr._is_local_runtime(_engine(ECO_ENGINE)) is True
    assert cr._is_local_runtime(_engine(K3)) is False


# ---------------------------------------------------------------------------
# Administrative production eligibility.
#
# Health-gating alone proved insufficient in production. With OLLAMA_BASE_URL
# pointing at a reachable tailnet host the probe correctly said "healthy", and
# Automatic routing put a one-word greeting back on the local engine — ~13s for
# "Hi". Health is a fact about the world; eligibility is the Owner's decision.
# These pin the conjunction so a machine coming back online can never re-enter
# production on its own.
# ---------------------------------------------------------------------------


def _set_admin(monkeypatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("LOCAL_RUNTIME_PRODUCTION_ENABLED", raising=False)
    else:
        monkeypatch.setenv("LOCAL_RUNTIME_PRODUCTION_ENABLED", value)


def test_ct_healthy_local_is_not_available_while_administratively_disabled(monkeypatch):
    """The exact production mismatch: healthy, yet correctly ineligible."""
    _set_admin(monkeypatch, "false")
    monkeypatch.setattr(ra, "local_runtime_healthy", lambda: True)
    assert ra.local_runtime_available() is False


def test_ct_healthy_local_is_available_when_administratively_enabled(monkeypatch):
    """The flag is a gate, not a deletion — flipping it restores the engine."""
    _set_admin(monkeypatch, "true")
    monkeypatch.setattr(ra, "local_runtime_healthy", lambda: True)
    assert ra.local_runtime_available() is True


def test_ct_unhealthy_local_stays_unavailable_even_when_enabled(monkeypatch):
    """Enabling does not conjure a runtime: health is still required."""
    _set_admin(monkeypatch, "true")
    monkeypatch.setattr(ra, "local_runtime_healthy", lambda: False)
    assert ra.local_runtime_available() is False


def test_ct_unset_administrative_flag_fails_closed(monkeypatch):
    """Owner requirement 2: unset means ineligible, never 'probably fine'."""
    _set_admin(monkeypatch, None)
    monkeypatch.setattr(ra, "local_runtime_healthy", lambda: True)
    assert ra.local_runtime_enabled() is False
    assert ra.local_runtime_available() is False


@pytest.mark.parametrize("raw", ["true", "TRUE", "True", "1", "yes", "YES", "on", "  on  "])
def test_ct_truthy_spellings_enable(monkeypatch, raw):
    _set_admin(monkeypatch, raw)
    assert ra.local_runtime_enabled() is True


@pytest.mark.parametrize(
    "raw", ["false", "FALSE", "0", "no", "off", "", "   ", "ture", "enabled", "2", "-1"]
)
def test_ct_everything_else_disables(monkeypatch, raw):
    """Allowlist, not denylist: a typo must land on the safe side."""
    _set_admin(monkeypatch, raw)
    assert ra.local_runtime_enabled() is False


def test_ct_administrative_flag_is_read_live_not_cached(monkeypatch):
    """Flipping the flag must take effect without a redeploy or cache expiry."""
    monkeypatch.setattr(ra, "local_runtime_healthy", lambda: True)
    _set_admin(monkeypatch, "false")
    assert ra.local_runtime_available() is False
    _set_admin(monkeypatch, "true")
    assert ra.local_runtime_available() is True


def test_ct_structured_evidence_reports_all_three_dimensions(monkeypatch, caplog):
    """Owner requirement 10 — and the URL must never appear."""
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://192.0.2.86:11434")
    _set_admin(monkeypatch, "false")
    monkeypatch.setattr(ra, "local_runtime_healthy", lambda: True)
    with caplog.at_level(logging.INFO):
        ra.local_runtime_available()
    blob = "\n".join(r.getMessage() for r in caplog.records)
    assert "local_admin_enabled=false" in blob
    assert "local_runtime_healthy=true" in blob
    assert "local_effectively_available=false" in blob
    # A09: the configured endpoint can be a private tailnet address.
    for secret in ("192.0.2.86", "11434", "http://"):
        assert secret not in blob


def test_ct_policy_control_names_no_provider_model_or_host():
    """Owner requirement 4: routing policy carries no substrate identity."""
    assert ra._ADMIN_ENABLED_ENV == "LOCAL_RUNTIME_PRODUCTION_ENABLED"
    for forbidden in ("OLLAMA", "QWEN", "MOONSHOT", "KIMI", "ECO", "PIROUZ"):
        assert forbidden not in ra._ADMIN_ENABLED_ENV


# ---------------------------------------------------------------------------
# The probe itself — bounded, fail-closed, side-effect free.
# ---------------------------------------------------------------------------


def test_ct_unconfigured_runtime_is_not_assumed_available(monkeypatch):
    """Owner requirement: unknown state means NOT selectable."""
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    assert ra.local_runtime_available() is False


def test_ct_availability_is_not_hardcoded_true(monkeypatch):
    """The original defect: `local_available` defaulted to True and no
    production caller ever supplied a real value."""
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")  # nothing listens
    assert ra.local_runtime_available() is False


def test_ct_probe_never_raises_however_it_fails(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "not-a-url://%%%")
    assert ra.local_runtime_available() is False


def test_ct_probe_timeout_budget_is_bounded():
    """A chat turn must never wait on a hung runtime."""
    assert ra._CONNECT_TIMEOUT_S <= 1.0
    assert ra._READ_TIMEOUT_S <= 2.0
    assert ra._CONNECT_TIMEOUT_S + ra._READ_TIMEOUT_S <= 2.0


def test_ct_probe_result_is_cached_not_run_per_request(monkeypatch):
    """Bounded probing: one call per TTL window, not one per chat turn."""
    calls: list[str] = []
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setattr(ra, "_probe", lambda url: calls.append(url) or False)
    for _ in range(5):
        ra.local_runtime_healthy()
    assert len(calls) == 1, "the probe must be cached, not repeated per call"


def test_ct_concurrent_cold_cache_callers_produce_exactly_one_probe(monkeypatch):
    """Single-flight. Measured before the fix: 12 callers -> 12 probes."""
    import threading

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")
    probes: list[str] = []
    barrier = threading.Barrier(12)

    def _slow_probe(url: str) -> bool:
        probes.append(url)
        time.sleep(0.05)  # widen the window a lock-free version would lose in
        return False

    monkeypatch.setattr(ra, "_probe", _slow_probe)
    verdicts: list[bool] = []
    lock = threading.Lock()

    def _call():
        barrier.wait()  # release all callers into the cold cache together
        v = ra.local_runtime_healthy()
        with lock:
            verdicts.append(v)

    threads = [threading.Thread(target=_call) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert not any(t.is_alive() for t in threads), "no caller may deadlock on the probe lock"
    assert len(probes) == 1, f"expected a single in-flight probe, got {len(probes)}"
    assert len(verdicts) == 12, "every caller must return"
    assert set(verdicts) == {False}, "all callers must observe the same verdict"


def test_ct_warm_cache_callers_produce_zero_probes(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setattr(ra, "_probe", lambda url: False)
    ra.local_runtime_healthy()  # warm it
    probes: list[str] = []
    monkeypatch.setattr(ra, "_probe", lambda url: probes.append(url) or False)
    for _ in range(20):
        ra.local_runtime_healthy()
    assert probes == []


def test_ct_cache_expiry_allows_exactly_one_new_probe(monkeypatch):
    """Recovery must become visible after the bounded TTL, without a redeploy."""
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")
    probes: list[str] = []
    monkeypatch.setattr(ra, "_probe", lambda url: probes.append(url) or False)
    ra.local_runtime_healthy()
    assert len(probes) == 1
    # Age the cached verdict past the TTL rather than sleeping through it.
    stamp, verdict = ra._cached
    ra._cached = (stamp - ra._CACHE_TTL_S - 1.0, verdict)
    ra.local_runtime_healthy()
    assert len(probes) == 2, "an expired verdict must be re-probed exactly once"


def test_ct_readiness_url_tolerates_a_v1_suffixed_base():
    """Operators legitimately set the OpenAI-compatible base with /v1; the
    readiness endpoint lives above it, so a healthy runtime must not be
    misreported as down."""
    assert ra._readiness_url("http://host:11434/v1") == "http://host:11434/api/tags"
    assert ra._readiness_url("http://host:11434/") == "http://host:11434/api/tags"


def test_ct_probe_does_not_mutate_registry_or_journal(journal, monkeypatch):
    """Owner requirement 15: a health decision is read-only."""
    _activate(journal)
    before_journal = journal.read_bytes()
    before_engines = [e.engine_id for e in get_engine_registry().snapshot.engines]

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")
    ra.local_runtime_available()
    cr.resolve_admitted_engine(prompt="hi", has_image=False, local_available=False)

    assert journal.read_bytes() == before_journal, "availability must not write governance"
    assert [e.engine_id for e in get_engine_registry().snapshot.engines] == before_engines
    assert EngineActivationService(journal_path=journal).routable_engine_ids() == {K3}


def test_ct_durable_activation_survives_an_availability_decision(journal, monkeypatch):
    """Owner requirement 16: PR #171's durability is untouched by this gate."""
    _activate(journal)
    svc = EngineActivationService(journal_path=journal)
    assert svc.is_durable() is True
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")
    ra.local_runtime_available()
    assert EngineActivationService(journal_path=journal).is_durable() is True


# ---------------------------------------------------------------------------
# Automatic routing.
# ---------------------------------------------------------------------------


def test_ct_automatic_does_not_choose_the_local_engine_when_it_is_down(journal, caplog):
    """Owner requirement 4 — the core outage fix, now via the ladder.

    'hi' is a light turn, which starts on Eco. With the local runtime down the
    turn must not stay there — it falls to the NEXT TEXT RUNG, Amour.

    The fixture admits Amour as well as k3, and that addition is the test's
    real content. It used to admit k3 alone and still pass, because the
    resolver's fallback pass walked the registry alphabetically and took the
    first admitted engine regardless of tier. With only one engine admitted,
    "the ladder chose correctly" and "the ladder was ignored" were
    indistinguishable — so the assertion could not fail even when the routing
    was wrong.
    """
    _activate(journal)
    _activate(journal, engine_id=AMOUR_ENGINE)
    with caplog.at_level(logging.WARNING):
        identity = cr.resolve_admitted_engine(prompt="hi", has_image=False, local_available=False)
    assert identity is not None, "a light turn must still be answerable"
    assert identity.provider != "ollama", "must not route into a dead local runtime"
    assert identity.variant == "deepseek-v4-flash", "must fall to the next TEXT rung"
    blob = "\n".join(r.getMessage() for r in caplog.records)
    assert f"tier={AMOUR_TIER}" in blob
    assert "selection=automatic" in blob


def test_ct_the_document_engine_never_picks_up_ordinary_chat(journal, caplog):
    """Owner rule 2026-08-06, replacing 'Pirouz takes over when local is down'.

    Pirouz v2.0 is scoped to reading and creating files. It is absent from
    ``TEXT_LADDER`` and from every other tier's fallback chain, so a light chat
    turn cannot reach it even when it is the only admitted engine and the local
    runtime is down — which is precisely the situation the previous behaviour
    turned into "the document engine answers everything".
    """
    _activate(journal)  # k3 only
    with caplog.at_level(logging.WARNING):
        chat_turn = cr.resolve_admitted_engine(prompt="hi", has_image=False, local_available=False)
    assert chat_turn is None, "a chat turn must never land on the document engine"

    document_turn = cr.resolve_admitted_engine(
        prompt="what does this say?",
        has_image=False,
        has_document=True,
        local_available=False,
    )
    assert document_turn is not None
    assert document_turn.provider == "moonshot"
    assert document_turn.variant == "kimi-k3"
    blob = "\n".join(r.getMessage() for r in caplog.records)
    assert f"tier={PIROUZ_TIER}" in blob
    assert f"engine_id={K3}" in blob
    assert "selection=automatic" in blob
    assert "fallback_used=false" in blob


def test_ct_healthy_local_runtime_keeps_serving_simple_turns(journal):
    """The gate must not steal traffic from a WORKING local engine — the
    engine is preserved for future use, not quietly retired."""
    _activate(journal)
    assert (
        cr.resolve_admitted_engine(prompt="hi", has_image=False, local_available=True) is None
    ), "with local up, the selector's own decision must stand untouched"


def test_ct_substitution_still_cannot_bypass_capability(journal):
    """Availability must not become a backdoor around the image rule: K3 is
    text-only, so an image turn gets no substitute rather than a blind one."""
    _activate(journal)
    assert (
        cr.resolve_admitted_engine(prompt="what is this", has_image=True, local_available=False)
        is None
    )


def test_ct_substitution_requires_governance_admission(journal):
    """Nothing admitted -> no substitution. Availability never widens access."""
    assert cr.resolve_admitted_engine(prompt="hi", has_image=False, local_available=False) is None


def test_ct_admission_alone_does_not_imply_availability(journal, monkeypatch):
    """Owner requirement: the seven governance states are about permission,
    not reachability. An admitted LOCAL engine is still gated on its runtime."""
    _activate(journal, ECO_ENGINE)
    routable = EngineActivationService(journal_path=journal).routable_engine_ids()
    assert ECO_ENGINE in routable, "the local engine is fully admitted here"
    assert (
        cr.selectable_tiers(local_available=False) == []
    ), "admitted but unreachable must not be offered"
    assert cr.selectable_tiers(local_available=True) == [ECO_TIER]


# ---------------------------------------------------------------------------
# What the user may choose.
# ---------------------------------------------------------------------------


def test_ct_local_tier_is_not_offered_while_unavailable(journal):
    """Owner requirement 3: not shown as selectable to normal users."""
    _activate(journal, ECO_ENGINE)
    _activate(journal, K3)
    assert ECO_TIER not in cr.selectable_tiers(local_available=False)
    assert PIROUZ_TIER in cr.selectable_tiers(local_available=False)


def test_ct_local_tier_returns_when_the_runtime_comes_back(journal):
    """Reactivation is automatic once the probe succeeds — no redeploy, no
    registry edit, exactly as the owner required."""
    _activate(journal, ECO_ENGINE)
    assert cr.selectable_tiers(local_available=True) == [ECO_TIER]


# ---------------------------------------------------------------------------
# Explicit selection.
# ---------------------------------------------------------------------------


def test_ct_explicit_pirouz_still_resolves_and_logs_explicit(journal, caplog):
    """Owner requirements 9 + 10 — unchanged by this gate."""
    _activate(journal)
    with caplog.at_level(logging.WARNING):
        identity = cr.resolve_admitted_engine(
            prompt="hello", has_image=False, requested_tier=PIROUZ_TIER, local_available=False
        )
    assert identity is not None
    assert identity.provider == "moonshot"
    assert identity.variant == "kimi-k3"
    blob = "\n".join(r.getMessage() for r in caplog.records)
    assert "selection=explicit" in blob
    assert f"tier={PIROUZ_TIER}" in blob
    assert f"engine_id={K3}" in blob
    assert "fallback_used=false" in blob


def test_ct_explicit_unavailable_local_raises_rather_than_substituting(journal):
    """Owner requirements 12 + 13: no silent fallback for an explicit pick."""
    _activate(journal, ECO_ENGINE)
    _activate(journal, K3)
    with pytest.raises(cr.EngineTemporarilyUnavailable) as excinfo:
        cr.resolve_admitted_engine(
            prompt="hi", has_image=False, requested_tier=ECO_TIER, local_available=False
        )
    assert excinfo.value.tier == ECO_TIER


def test_ct_explicit_unavailable_error_is_brand_clean(journal):
    """Owner requirement 14: no provider, model, engine id, URL or IP."""
    _activate(journal, ECO_ENGINE)
    with pytest.raises(cr.EngineTemporarilyUnavailable) as excinfo:
        cr.resolve_admitted_engine(
            prompt="hi", has_image=False, requested_tier=ECO_TIER, local_available=False
        )
    message = str(excinfo.value)
    assert find_brand_leaks(message) == []
    for forbidden in ("ollama", "qwen", "11434", "localhost", "127.0.0.1", "http"):
        assert forbidden not in message.lower()


def test_ct_explicit_available_local_is_honoured(journal):
    """The refusal is about reachability only — a healthy local engine that
    the user explicitly picks is still served."""
    _activate(journal, ECO_ENGINE)
    identity = cr.resolve_admitted_engine(
        prompt="hi", has_image=False, requested_tier=ECO_TIER, local_available=True
    )
    assert identity is not None
    assert identity.provider == "ollama"


def test_ct_explicit_unknown_tier_still_degrades_quietly(journal):
    """Pre-existing contract preserved: a stale client must not break chat."""
    _activate(journal)
    assert (
        cr.resolve_admitted_engine(
            prompt="hi", has_image=False, requested_tier="Nonexistent v9", local_available=False
        )
        is None
    )


# ---------------------------------------------------------------------------
# Endpoint surface.
# ---------------------------------------------------------------------------


def test_ct_endpoint_refuses_explicit_unavailable_tier_with_a_branded_503(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_message_repo_factory,
    ct_mock_message_repo_resolver,
    journal,
    monkeypatch,
):
    """Owner requirements 12 + 14 at the HTTP boundary.

    Takes the recording repo factory because a refused turn now reaches Step 8
    and commits the user's question before the 503 is delivered.
    """
    _activate(journal, ECO_ENGINE)
    monkeypatch.setattr(ra, "local_runtime_available", lambda: False)
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json={
            "schema_version": "1.0",
            "content": "ct_hello",
            "files": [],
            "tier": ECO_TIER,
        },
    )
    assert response.status_code == 503
    body = response.json()
    detail = str(body)
    assert "engine-temporarily-unavailable" in detail
    for forbidden in ("ollama", "qwen", "11434", "localhost", "127.0.0.1"):
        assert forbidden not in detail.lower()


def test_ct_endpoint_refuses_when_local_is_down_and_nothing_can_substitute(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_message_repo_factory,
    ct_mock_message_repo_resolver,
    journal,
    monkeypatch,
):
    """The outage case: rather than dispatching into a runtime we have proven
    is dead, the turn is refused with a brand-safe message."""
    monkeypatch.setattr(ra, "local_runtime_available", lambda: False)
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json={"schema_version": "1.0", "content": "ct_hello", "files": []},
    )
    assert response.status_code == 503
    detail = str(response.json())
    for forbidden in ("ollama", "qwen", "11434", "localhost", "127.0.0.1"):
        assert forbidden not in detail.lower()


# ---------------------------------------------------------------------------
# Durability of the refusal — the user's question outlives the 503.
#
# The first cut of this gate raised at Step 6b, BEFORE the user row was
# committed, so refusing a turn also threw away what the user typed. That
# coupled user data to engine availability, which is precisely what the
# handler's Q2(a) invariant forbids, and it regressed behaviour from before
# the gate existed (an unreachable runtime still persisted the row, then
# failed in-stream). The refusal is unchanged; only its timing moved.
# ---------------------------------------------------------------------------


def test_ct_refused_turn_still_persists_the_user_message_exactly_once(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_message_repo_factory,
    ct_mock_message_repo_resolver,
    ct_mock_executor_resolver,
    journal,
    monkeypatch,
):
    """Automatic, local down, nothing admitted: 503 — but the question survives."""
    monkeypatch.setattr(ra, "local_runtime_available", lambda: False)
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json={"schema_version": "1.0", "content": "ct_hello", "files": []},
    )
    assert response.status_code == 503
    assert (
        len(ct_mock_message_repo_factory.user_calls) == 1
    ), "the user's question must be committed even when the turn is refused"
    assert ct_mock_message_repo_factory.user_calls[0]["content"] == "ct_hello"
    assert (
        ct_mock_message_repo_factory.assistant_calls == []
    ), "no stream started, so no assistant row may exist (§7.5)"
    assert ct_mock_executor_resolver.stream_call_count == 0, "no executor may be invoked"
    assert ct_mock_executor_resolver.execute_call_count == 0


def test_ct_explicit_unavailable_refusal_also_persists_the_user_message(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_message_repo_factory,
    ct_mock_message_repo_resolver,
    ct_mock_executor_resolver,
    journal,
    monkeypatch,
):
    """Explicit unavailable tier: same 503, same durability, no substitution."""
    _activate(journal, ECO_ENGINE)
    monkeypatch.setattr(ra, "local_runtime_available", lambda: False)
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json={
            "schema_version": "1.0",
            "content": "ct_hello",
            "files": [],
            "tier": ECO_TIER,
        },
    )
    assert response.status_code == 503
    detail = str(response.json())
    assert "engine-temporarily-unavailable" in detail
    assert find_brand_leaks(detail) == []
    for forbidden in ("ollama", "qwen", "11434", "localhost", "127.0.0.1", "moonshot", "kimi"):
        assert forbidden not in detail.lower()
    assert len(ct_mock_message_repo_factory.user_calls) == 1
    assert ct_mock_message_repo_factory.assistant_calls == []
    # No silent fallback: refusing means refusing, not answering from K3.
    assert ct_mock_executor_resolver.stream_call_count == 0


def test_ct_served_turn_still_persists_the_user_message_exactly_once(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_message_repo_factory,
    ct_mock_message_repo_resolver,
    ct_mock_executor_resolver,
):
    """The success path is untouched: one user row, one stream, one assistant row."""
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json={"schema_version": "1.0", "content": "ct_hello", "files": []},
    )
    assert response.status_code == 200
    response.read()
    assert len(ct_mock_message_repo_factory.user_calls) == 1
    assert len(ct_mock_message_repo_factory.assistant_calls) == 1
    assert ct_mock_executor_resolver.stream_call_count == 1


def test_ct_engines_listing_reflects_runtime_availability(
    ct_test_client, ct_flag_on, journal, monkeypatch
):
    """The picker must not advertise a tier whose runtime is down."""
    _activate(journal, ECO_ENGINE)
    monkeypatch.setattr(ra, "local_runtime_available", lambda: False)
    assert ct_test_client.get("/v1/youtab_chat/engines").json()["tiers"] == []
    monkeypatch.setattr(ra, "local_runtime_available", lambda: True)
    assert ct_test_client.get("/v1/youtab_chat/engines").json()["tiers"] == [ECO_TIER]


# ---------------------------------------------------------------------------
# End-to-end under the Owner's current production policy:
# local administratively DISABLED while its runtime is perfectly healthy.
# ---------------------------------------------------------------------------


_REAL_LOCAL_RUNTIME_AVAILABLE = ra.local_runtime_available
"""Captured at import, before any fixture can patch the module attribute."""


@pytest.fixture
def disabled_but_healthy(monkeypatch):
    """Reproduce production exactly: reachable runtime, policy says no.

    Restores the REAL ``local_runtime_available`` last. ``ct_mock_selector``
    pulls in ``ct_local_runtime_up``, which pins that function to True for the
    ~25 dispatch tests that need a serviceable engine; leaving that pin in
    place here would short-circuit the very conjunction these tests exist to
    prove. Declare this fixture LAST in a test signature so it wins.
    """
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://192.0.2.86:11434")
    monkeypatch.delenv("LOCAL_RUNTIME_PRODUCTION_ENABLED", raising=False)
    monkeypatch.setattr(ra, "local_runtime_healthy", lambda: True)
    monkeypatch.setattr(ra, "local_runtime_available", _REAL_LOCAL_RUNTIME_AVAILABLE)


def test_ct_automatic_text_resolves_to_amour_while_local_is_disabled(
    disabled_but_healthy, journal, caplog
):
    """Owner requirement 7 — and the regression the live log proved.

    The requirement is unchanged: a healthy-but-administratively-disabled local
    engine must not serve production traffic. What changed on 2026-08-06 is
    which engine takes over. It is the ladder's next TEXT rung, Amour, not the
    document engine — k3 is admitted here and is deliberately still not chosen.
    """
    _activate(journal, ECO_ENGINE)  # local fully admitted AND healthy...
    _activate(journal, K3)
    _activate(journal, AMOUR_ENGINE)
    with caplog.at_level(logging.WARNING):
        identity = cr.resolve_admitted_engine(
            prompt="Hi", has_image=False, local_available=ra.local_runtime_available()
        )
    assert identity is not None
    assert identity.provider != "ollama", "...yet policy keeps it off production"
    assert identity.variant == "deepseek-v4-flash"
    blob = "\n".join(r.getMessage() for r in caplog.records)
    assert f"tier={AMOUR_TIER}" in blob
    assert "selection=automatic" in blob
    assert "fallback_used=false" in blob


def test_ct_engines_hides_eco_while_administratively_disabled(
    disabled_but_healthy, ct_test_client, ct_flag_on, journal
):
    """Owner requirement 6: the picker must not offer a disabled tier."""
    _activate(journal, ECO_ENGINE)
    _activate(journal, K3)
    tiers = ct_test_client.get("/v1/youtab_chat/engines").json()["tiers"]
    assert ECO_TIER not in tiers
    assert tiers == [PIROUZ_TIER]


def test_ct_explicit_disabled_eco_returns_branded_503_and_persists_once(
    ct_test_client,
    ct_flag_on,
    ct_mock_selector,
    ct_mock_message_repo_factory,
    ct_mock_message_repo_resolver,
    ct_mock_executor_resolver,
    journal,
    disabled_but_healthy,
):
    """Owner requirement 8: stale client -> branded 503, question still kept."""
    _activate(journal, ECO_ENGINE)
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_thread_1/messages",
        json={"schema_version": "1.0", "content": "ct_hello", "files": [], "tier": ECO_TIER},
    )
    assert response.status_code == 503
    detail = str(response.json())
    assert "engine-temporarily-unavailable" in detail
    assert find_brand_leaks(detail) == []
    for forbidden in ("ollama", "qwen", "11434", "192.0.2.86", "moonshot", "kimi"):
        assert forbidden not in detail.lower()
    assert len(ct_mock_message_repo_factory.user_calls) == 1
    assert ct_mock_message_repo_factory.assistant_calls == []
    assert ct_mock_executor_resolver.stream_call_count == 0


def test_ct_disabling_local_mutates_no_registry_or_activation_state(disabled_but_healthy, journal):
    """Owner requirement: this is a routing gate, not a governance edit."""
    _activate(journal, ECO_ENGINE)
    before_journal = journal.read_bytes()
    before_engines = [e.engine_id for e in get_engine_registry().snapshot.engines]

    ra.local_runtime_available()
    cr.selectable_tiers(local_available=False)
    cr.resolve_admitted_engine(prompt="Hi", has_image=False, local_available=False)

    assert journal.read_bytes() == before_journal
    assert [e.engine_id for e in get_engine_registry().snapshot.engines] == before_engines
    # The local engine remains fully admitted — disabled for routing, not revoked.
    assert ECO_ENGINE in EngineActivationService(journal_path=journal).routable_engine_ids()


def test_ct_local_engine_becomes_selectable_again_once_the_owner_enables_it(monkeypatch, journal):
    """Re-enabling is one Owner-controlled config change plus a healthy probe."""
    monkeypatch.setattr(ra, "local_runtime_healthy", lambda: True)
    _activate(journal, ECO_ENGINE)
    monkeypatch.delenv("LOCAL_RUNTIME_PRODUCTION_ENABLED", raising=False)
    assert cr.selectable_tiers(local_available=ra.local_runtime_available()) == []
    monkeypatch.setenv("LOCAL_RUNTIME_PRODUCTION_ENABLED", "true")
    assert cr.selectable_tiers(local_available=ra.local_runtime_available()) == [ECO_TIER]


@pytest.mark.parametrize("stream", [False, True])
def test_ct_k3_temperature_normalization_is_untouched_by_this_gate(stream):
    """Owner requirement 9: PR #172 must not regress, streaming or not.

    Deliberately re-asserted from THIS file as well: the eligibility gate
    changes which engine is chosen, and the cheapest way to notice that it
    accidentally disturbed the provider boundary is to check the wire value
    right where the routing change lives.
    """
    from app.cognitive.model_router.models import ModelFamily, ModelIdentity
    from app.youtab_chat.executors.openai_compat import OpenAICompatExecutor
    from app.youtab_chat.executors.protocol import ExecutionRequest
    from app.youtab_chat.schemas import ChatMessageOut

    ex = OpenAICompatExecutor(base_url="http://test")
    request = ExecutionRequest(
        model_identity=ModelIdentity(
            provider="moonshot", family=ModelFamily.GLM, variant="kimi-k3"
        ),
        messages=[ChatMessageOut(id="m", thread_id="t", sequence=1, role="user", content="hi")],
        temperature=0.2,
    )
    assert ex._build_payload(request, stream=stream)["temperature"] == 0.6


# ---------------------------------------------------------------------------
# Structural — no duplicate architecture.
# ---------------------------------------------------------------------------


def test_ct_no_second_router_or_registry_was_introduced():
    """Owner requirement 20. The gate consults the EXISTING seam: availability
    is threaded into `resolve_admitted_engine`, and no parallel selector,
    registry or engine store appears alongside it.

    Asserted against the AST rather than the file text, so the module's own
    prose describing the bug it fixes cannot satisfy or break the check.
    """
    import ast
    import pathlib

    tree = ast.parse(pathlib.Path(ra.__file__).read_text(encoding="utf-8"))

    # A router or registry needs state to route with. This module defines no
    # classes at all — it is a probe and a cached boolean.
    assert [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)] == []

    # It holds no engine facts: it never reaches for the registry, the
    # capability matrix, the executor map or the activation journal.
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert "app" not in imported, "a health probe must not depend on app substrate"

    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
    }
    for forbidden in ("get_engine_registry", "EXECUTORS", "seed_capability_matrix", "select"):
        assert forbidden not in names, f"runtime_availability must not reference {forbidden!r}"


def test_ct_endpoint_threads_one_availability_value_through_the_turn():
    """One probe per turn, shared by resolver and evidence — so the listing,
    the decision and the log can never disagree about the same request."""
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
    assert src.count("local_runtime_available") == 1, "probe exactly once per turn"
    assert "local_available=local_available" in src
