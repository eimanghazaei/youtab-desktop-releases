"""Contract tests — super-admin engine management (capabilities 1-6).

The registry store and the admission policy file are redirected to throwaway
paths so the tests mutate nothing in the repo. Each test asserts a fail-closed
or no-deletion invariant.
"""

import shutil
from pathlib import Path

import app.core.admission as admission
import pytest
from app.admin import engine_service as svc
from app.admin import engine_store as store


@pytest.fixture()
def isolated(tmp_path, monkeypatch):
    """Redirect both data files to tmp copies; the store seeds itself on first load."""
    monkeypatch.setattr(store, "_STORE", tmp_path / "engine_registry.json")
    adm = tmp_path / "provider_admission.json"
    shutil.copy2(Path(svc._ADMISSION_DATA), adm)
    monkeypatch.setattr(svc, "_ADMISSION_DATA", adm)
    # load_policies()'s default path is frozen at import, so redirect the name
    # engine_service actually calls to read the same tmp policy file that
    # _ensure_failclosed_policy writes to.
    monkeypatch.setattr(svc, "load_policies", lambda: admission.load_policies(adm))
    # Endpoint reachability/SSRF behavior has its own focused suite. These engine
    # capability contracts use deliberately fictitious hostnames, so keep them
    # deterministic and offline while preserving the production validator.
    monkeypatch.setattr(svc, "validate_public_http_url", lambda value: value)
    return tmp_path


# --- Capability 1 --------------------------------------------------------------
def test_ct_toggle_is_reversible_and_audited(isolated):
    svc.set_admin_enabled("eco", False, "t")
    assert svc.set_admin_enabled("eco", True, "t")["admin_enabled"] is True
    eco = next(e for e in svc.list_engines_admin() if e["engine_id"] == "eco")
    assert "admin_toggle" in [a["action"] for a in eco["audit"]]


def test_ct_disabled_engine_hidden_from_user_view(isolated):
    svc.set_admin_enabled("eco", False, "t")
    assert "eco" not in [e["engine_id"] for e in svc.list_engines_for_user()]


def test_ct_user_view_never_leaks_provider_or_model(isolated):
    for e in svc.list_engines_for_user():
        assert "provider_id" not in e and "model_identifier" not in e


# --- Capability 2 (three distinct delete paths) --------------------------------
def test_ct_unbind_retains_tier_constant(isolated):
    r = svc.unbind_engine("coder", "t", confirm=True)
    assert r["action"] == "unbind"
    assert r["tier_constant_retained"] == "YOUTAB_CODER"


def test_ct_unbind_requires_confirm(isolated):
    with pytest.raises(svc.EngineError):
        svc.unbind_engine("coder", "t", confirm=False)


def test_ct_permanent_disable_is_one_way(isolated):
    svc.permanently_disable_engine("fast", "t", confirm=True)
    with pytest.raises(svc.EngineError):
        svc.set_admin_enabled("fast", True, "t")


def test_ct_tier_removal_requires_all_three_gates(isolated):
    with pytest.raises(svc.EngineError):  # wrong phrase
        svc.authorize_tier_constant_removal("YOUTAB_REASONING", "ADR", "nope", True, "t")
    with pytest.raises(svc.EngineError):  # missing ADR ref
        svc.authorize_tier_constant_removal(
            "YOUTAB_REASONING", "", svc.TIER_REMOVAL_CONFIRMATION, True, "t"
        )
    with pytest.raises(svc.EngineError):  # count assertion not acknowledged
        svc.authorize_tier_constant_removal(
            "YOUTAB_REASONING", "ADR", svc.TIER_REMOVAL_CONFIRMATION, False, "t"
        )
    ok = svc.authorize_tier_constant_removal(
        "YOUTAB_REASONING", "ADR", svc.TIER_REMOVAL_CONFIRMATION, True, "t"
    )
    assert ok["authorized"] is True and ok["applied_to_source"] is False


# --- Capability 3 (add through admission) --------------------------------------
def test_ct_add_engine_defaults_code_only_and_disabled(isolated):
    r = svc.add_engine("x", "X v.01", "xvendor", "m", "https://x", {"context_ceiling": 4096}, "t")
    assert r["admitted_for"] == "CODE_ONLY" and r["admin_enabled"] is False


def test_ct_add_engine_requires_capability_declaration(isolated):
    with pytest.raises(svc.EngineError):
        svc.add_engine("y", "Y", "yv", "m", "https://x", {}, "t")


# --- Capability 4 (connector: credential by NAME only) -------------------------
def test_ct_connector_stores_env_var_name_only(isolated):
    r = svc.add_api_connector(
        "c", "C v.01", "cv", "https://c", "m", "C_API_KEY", {"context_ceiling": 4096}, "t"
    )
    assert r["auth_env_var"] == "C_API_KEY" and r["credential_at_rest"] == "sops-age"


def test_ct_connector_refuses_secret_shaped_env_var(isolated):
    with pytest.raises(svc.EngineError):
        svc.add_api_connector(
            "c2", "C2", "cv", "https://c", "m", "sk-test-realsecret", {"context_ceiling": 4096}, "t"
        )


def test_ct_connector_refuses_secret_in_extra_field(isolated):
    with pytest.raises(svc.EngineError):
        svc.add_api_connector(
            "c3",
            "C3",
            "cv",
            "https://c",
            "m",
            "OK_KEY",
            {"context_ceiling": 4096},
            "t",
            api_key="sk-test-leak",
        )


# --- Capability 5 (introduction brand-lint) ------------------------------------
def test_ct_introduction_rejects_brand_leak(isolated):
    with pytest.raises(ValueError):
        svc.set_introduction("eco", "Powered by Claude", "t")


def test_ct_introduction_accepts_clean(isolated):
    assert (
        svc.set_introduction("eco", "I am Eco v.01, on-device.", "t")["introduction"]
        == "I am Eco v.01, on-device."
    )


# --- Capability 6 (Brain identity) ---------------------------------------------
def test_ct_brain_identity_unbound(isolated):
    b = svc.get_brain_identity()
    assert b["brain_name"] == "Simorgh" and b["bound_to_engine"] is None
