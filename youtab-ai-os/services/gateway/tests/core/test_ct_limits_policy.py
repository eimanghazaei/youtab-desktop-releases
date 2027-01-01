"""Owner mandate §7 — the cognitive-ceiling resolver, and what must never happen.

The mandate's constraint on removing a ceiling is not "make the number bigger".
It is four properties, and every test below exists to hold exactly one of them:

* unset by default,
* dynamically configurable,
* visible through an effective-configuration readback,
* and **never silently converted into a restrictive sentinel** — the specific
  failures named being ``None`` coerced to ``0`` and an unset value read as
  "deny".

The last one is why so much of this file is about zero. A ceiling replaced by
``999999`` is the same defect wearing a bigger number; a ceiling accidentally
resolved to ``0`` is the same defect inverted, and far more dangerous, because it
denies everything while looking like configuration.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pytest

from app.core.limits_policy import (
    UNBOUNDED_TOKENS,
    clamp,
    effective_limits,
    effective_limits_payload,
    exceeds,
    reset_for_tests,
    resolve_float_required,
    resolve_int,
    resolve_int_required,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
PRODUCTION_COMPOSE = REPO_ROOT / "docker-compose.production.yml"
GATEWAY_APP = Path(__file__).resolve().parents[2] / "app"


@pytest.fixture(autouse=True)
def _clean_registry():
    reset_for_tests()
    yield
    reset_for_tests()


@pytest.fixture
def limit_logs(caplog):
    """Capture this module's warnings regardless of ambient logging config.

    ``caplog.at_level`` alone is not enough here: something earlier in the run
    disables loggers (the root conftest imports the memory subsystem, and
    in-process Alembic sets ``disable_existing_loggers``), so a warning this
    module emits can be swallowed and the test would pass for the wrong reason.
    Re-enabling the specific logger and forcing propagation makes the assertion
    about the code rather than about test-run order.
    """
    logger = logging.getLogger("app.core.limits_policy")
    previous_disabled, previous_propagate = logger.disabled, logger.propagate
    logger.disabled = False
    logger.propagate = True
    caplog.set_level(logging.WARNING, logger="app.core.limits_policy")
    try:
        yield caplog
    finally:
        logger.disabled, logger.propagate = previous_disabled, previous_propagate


def _messages(captured) -> list[str]:
    return [r.getMessage() for r in captured.records]


def _resolve(name: str, **kw):
    kw.setdefault("default", None)
    kw.setdefault("constant", "TEST_CONSTANT")
    kw.setdefault("module", "tests.core")
    return resolve_int(name, **kw)


# ---------------------------------------------------------------------------
# Absence is typed, and absence is never zero.
# ---------------------------------------------------------------------------


def test_ct_an_unset_limit_is_none_and_never_zero(monkeypatch):
    monkeypatch.delenv("CT_LIMIT_A", raising=False)
    value = _resolve("CT_LIMIT_A")
    assert value is None
    # The whole point. `not None` and `not 0` are both true, so a consumer that
    # wrote `if not limit:` would treat them identically — hence `is None`.
    assert value is not 0  # noqa: F632 — identity is the assertion
    assert value != 0


def test_ct_an_unset_limit_is_never_a_large_sentinel(monkeypatch):
    """The mandate forbids swapping a ceiling for an enormous one."""
    monkeypatch.delenv("CT_LIMIT_B", raising=False)
    value = _resolve("CT_LIMIT_B")
    import sys

    assert value is None
    for sentinel in (sys.maxsize, 10**9, 999999, 2**31 - 1):
        assert value != sentinel


def test_ct_a_declared_but_empty_variable_is_unset_not_zero(monkeypatch):
    """The failure mode compose introduces: `${X:-}` arrives as the empty string.

    Six hand-rolled `_env_int` copies used to swallow this silently. It now
    resolves to the shipped default AND is recorded distinctly, because
    "declared and empty" is the signature of a value dropped during a deploy
    edit while "never declared" is the signature of a variable nobody set.
    """
    monkeypatch.setenv("CT_LIMIT_C", "")
    assert _resolve("CT_LIMIT_C", default=7) == 7
    assert _resolve("CT_LIMIT_C") is None

    recorded = {r.env_name: r for r in effective_limits()}
    assert recorded["CT_LIMIT_C"].source == "declared_but_empty"


def test_ct_whitespace_only_is_also_unset(monkeypatch):
    monkeypatch.setenv("CT_LIMIT_WS", "   \t ")
    assert _resolve("CT_LIMIT_WS", default=5) == 5
    assert _resolve("CT_LIMIT_WS") is None


# ---------------------------------------------------------------------------
# Zero and negatives are refused, loudly. This is the "read as deny" guard.
# ---------------------------------------------------------------------------


def test_ct_zero_is_refused_and_never_becomes_a_ceiling(monkeypatch, limit_logs):
    monkeypatch.setenv("CT_LIMIT_ZERO", "0")
    value = _resolve("CT_LIMIT_ZERO", default=12)
    assert value == 12, "a ceiling of 0 would deny the whole subsystem"
    assert any("non_positive_value_refused" in m for m in _messages(limit_logs))


def test_ct_zero_with_no_shipped_default_stays_unset_not_zero(monkeypatch):
    """The exact coercion the mandate names: `None` must not become `0`."""
    monkeypatch.setenv("CT_LIMIT_ZERO2", "0")
    assert _resolve("CT_LIMIT_ZERO2", default=None) is None


def test_ct_a_negative_value_is_refused(monkeypatch, limit_logs):
    monkeypatch.setenv("CT_LIMIT_NEG", "-5")
    assert _resolve("CT_LIMIT_NEG", default=9) == 9
    assert any("non_positive_value_refused" in m for m in _messages(limit_logs))


def test_ct_an_invalid_value_is_loud_and_never_silent(monkeypatch, limit_logs):
    """Silence was defect #2 of the six copies this module replaced."""
    monkeypatch.setenv("CT_LIMIT_BAD", "twelve")
    assert _resolve("CT_LIMIT_BAD", default=3) == 3
    messages = _messages(limit_logs)
    assert any("invalid_value_ignored" in m for m in messages)
    assert any("CT_LIMIT_BAD" in m for m in messages), "the log must name the variable"


def test_ct_an_invalid_value_does_not_become_zero(monkeypatch):
    monkeypatch.setenv("CT_LIMIT_BAD2", "not-a-number")
    assert _resolve("CT_LIMIT_BAD2", default=None) is None


# ---------------------------------------------------------------------------
# Dynamic configurability, including runtime REMOVAL of a ceiling.
# ---------------------------------------------------------------------------


def test_ct_a_configured_value_is_honoured(monkeypatch):
    monkeypatch.setenv("CT_LIMIT_SET", "4096")
    assert _resolve("CT_LIMIT_SET", default=20) == 4096


@pytest.mark.parametrize("token", sorted(UNBOUNDED_TOKENS))
def test_ct_an_operator_can_remove_a_ceiling_at_runtime(monkeypatch, token):
    monkeypatch.setenv("CT_LIMIT_OFF", token)
    assert _resolve("CT_LIMIT_OFF", default=20, allow_unbounded=True) is None


def test_ct_unbounded_is_case_insensitive(monkeypatch):
    monkeypatch.setenv("CT_LIMIT_OFF2", "  UnBoUnDeD  ")
    assert _resolve("CT_LIMIT_OFF2", default=20, allow_unbounded=True) is None


def test_ct_unbounded_is_refused_loudly_where_consumers_cannot_take_it(monkeypatch, limit_logs):
    """Refusal must be audible. A silently-ignored knob is the original sin."""
    monkeypatch.setenv("CT_LIMIT_NOOFF", "unbounded")
    value = _resolve("CT_LIMIT_NOOFF", default=20, allow_unbounded=False)
    assert value == 20
    messages = _messages(limit_logs)
    assert any("unbounded_refused_not_yet_supported" in m for m in messages)
    recorded = {r.env_name: r for r in effective_limits()}
    assert recorded["CT_LIMIT_NOOFF"].source == "unbounded_refused"
    assert recorded["CT_LIMIT_NOOFF"].removable is False


# ---------------------------------------------------------------------------
# Comparison helpers — a consumer must not be able to reintroduce the defect.
# ---------------------------------------------------------------------------


def test_ct_nothing_can_exceed_an_unset_limit():
    assert exceeds(0, None) is False
    assert exceeds(10**12, None) is False


def test_ct_a_set_limit_still_bites():
    assert exceeds(21, 20) is True
    assert exceeds(20, 20) is False


def test_ct_clamp_of_an_unset_limit_returns_the_request_not_zero():
    assert clamp(5_000, None) == 5_000
    assert clamp(1, None) == 1


def test_ct_clamp_narrows_when_a_limit_is_set():
    assert clamp(5_000, 200) == 200


# ---------------------------------------------------------------------------
# The readback. "Visible" is a requirement, not a nicety.
# ---------------------------------------------------------------------------


def test_ct_every_resolution_is_visible_with_its_source(monkeypatch):
    monkeypatch.setenv("CT_RB_ENV", "77")
    monkeypatch.setenv("CT_RB_EMPTY", "")
    monkeypatch.delenv("CT_RB_ABSENT", raising=False)
    _resolve("CT_RB_ENV", default=1)
    _resolve("CT_RB_EMPTY", default=2)
    _resolve("CT_RB_ABSENT", default=3)

    rows = {r["env_name"]: r for r in effective_limits_payload()}
    assert rows["CT_RB_ENV"]["value"] == 77
    assert rows["CT_RB_ENV"]["source"] == "environment"
    assert rows["CT_RB_EMPTY"]["source"] == "declared_but_empty"
    assert rows["CT_RB_ABSENT"]["source"] == "shipped_default"
    for row in rows.values():
        # Every row must carry enough to explain itself without the source code.
        assert set(row) >= {
            "env_name",
            "constant",
            "module",
            "value",
            "bounded",
            "source",
            "shipped_default",
            "removable",
        }


def test_ct_the_readback_distinguishes_unset_from_zero(monkeypatch):
    monkeypatch.delenv("CT_RB_NONE", raising=False)
    _resolve("CT_RB_NONE", default=None)
    row = {r["env_name"]: r for r in effective_limits_payload()}["CT_RB_NONE"]
    assert row["value"] is None
    assert row["bounded"] is False
    assert row["source"] == "shipped_unset"


# ---------------------------------------------------------------------------
# The required variants must be honestly typed, not suppressed.
# ---------------------------------------------------------------------------


def test_ct_required_resolvers_never_return_none(monkeypatch):
    for raw in ("", "   ", "0", "-1", "junk", "unbounded"):
        monkeypatch.setenv("CT_REQ", raw)
        assert resolve_int_required("CT_REQ", default=11, constant="C", module="m") == 11
        assert resolve_float_required("CT_REQ", default=1.5, constant="C", module="m") == 1.5


# ---------------------------------------------------------------------------
# The compose invariant. This is the test that stops class 2 coming back.
# ---------------------------------------------------------------------------


def _env_names_read_by_code() -> set[str]:
    pattern = re.compile(r'resolve_(?:int|float)(?:_required)?\(\s*\n?\s*"([A-Z0-9_]+)"')
    names: set[str] = set()
    for path in GATEWAY_APP.rglob("*.py"):
        names |= set(pattern.findall(path.read_text()))
    return names


def _env_names_declared_in_production_compose() -> set[str]:
    text = PRODUCTION_COMPOSE.read_text()
    return set(re.findall(r"^\s{6}([A-Z][A-Z0-9_]+):\s*\$\{", text, re.M))


def test_ct_every_cognitive_limit_is_declared_in_production_compose():
    """An undeclared variable never reaches the container.

    ``docker-compose.production.yml`` says so itself, and the gateway service
    uses an explicit ``environment:`` list, so a name absent from it is
    unreachable no matter what the VPS ``.env`` holds. Before Owner mandate §7
    all 31 names in the five limits modules were absent, which made every
    "env-var configurable" docstring in them false as deployed.

    ``docker-compose.slot.yml`` needs no separate assertion: it is an overlay
    that deliberately does not redefine ``environment:``, precisely so a release
    that adds a variable reaches the candidate too.
    """
    missing = sorted(_env_names_read_by_code() - _env_names_declared_in_production_compose())
    assert not missing, (
        "read by app code but declared in no compose file, therefore a compiled "
        f"constant as deployed: {missing}"
    )


def test_ct_the_compose_invariant_is_not_vacuous():
    """A test that cannot fail proves nothing — so prove it is looking at something."""
    read = _env_names_read_by_code()
    assert len(read) >= 31, f"expected the full limits surface, found {len(read)}"
    assert "LOOP_MAX_WALL_CLOCK_SECONDS" in read
    assert "MEMORY_MAX_RECALL_CANDIDATE_POOL" in read
    assert "CHAT_MAX_ACTIVE_CONTEXT_MESSAGES" in read
    declared = _env_names_declared_in_production_compose()
    assert "LOOP_MAX_WALL_CLOCK_SECONDS" in declared
