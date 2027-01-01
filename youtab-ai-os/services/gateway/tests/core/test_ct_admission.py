"""Contract tests — criteria-based, fail-closed provider admission (ADR-0020 amendment).

Every failure path must DENY. These lock the C1-C5 gates and the registry-data
defaults (Kimi K3 code-only, local serves PII) so a future edit can't loosen them
silently.
"""

from app.core.admission import (
    DataClass,
    ProviderPolicy,
    RequestContext,
    effective_class,
    evaluate_admission,
    load_policies,
)


def _policy(**kw):
    """A fully-compliant PII-ceiling policy; tests override one field to prove
    each individual gate fails closed."""
    base = dict(
        provider_id="p",
        engine="e",
        max_data_class=DataClass.PII,
        eu_transfer_basis=True,
        retention_declared=True,
        training_use_declared_off=True,
        capabilities_declared=True,
        credentials_encrypted_at_rest=True,
        verification="",
    )
    base.update(kw)
    return ProviderPolicy(**base)


def test_ct_effective_class_raised_by_pii_flag():
    assert effective_class(RequestContext(DataClass.CODE_ONLY, contains_pii=True)) == DataClass.PII


def test_ct_effective_class_raised_by_customer_flag():
    got = effective_class(RequestContext(DataClass.CODE_ONLY, contains_customer_data=True))
    assert got == DataClass.CUSTOMER_DATA


def test_ct_code_only_ceiling_denies_pii():
    pol = _policy(max_data_class=DataClass.CODE_ONLY)
    assert (
        evaluate_admission(pol, RequestContext(DataClass.CODE_ONLY, contains_pii=True)).admitted
        is False
    )


def test_ct_code_only_ceiling_admits_code_only():
    pol = _policy(max_data_class=DataClass.CODE_ONLY)
    assert evaluate_admission(pol, RequestContext(DataClass.CODE_ONLY)).admitted is True


def test_ct_missing_capability_declaration_denies_everything():
    pol = _policy(capabilities_declared=False)
    assert evaluate_admission(pol, RequestContext(DataClass.CODE_ONLY)).admitted is False


def test_ct_missing_credential_proof_denies():
    pol = _policy(credentials_encrypted_at_rest=False)
    assert evaluate_admission(pol, RequestContext(DataClass.CODE_ONLY)).admitted is False


def test_ct_above_code_only_requires_transfer_basis():
    pol = _policy(eu_transfer_basis=False)
    assert evaluate_admission(pol, RequestContext(DataClass.CUSTOMER_DATA)).admitted is False


def test_ct_above_code_only_requires_retention_declared():
    pol = _policy(retention_declared=False)
    assert evaluate_admission(pol, RequestContext(DataClass.CUSTOMER_DATA)).admitted is False


def test_ct_above_code_only_requires_training_off():
    pol = _policy(training_use_declared_off=False)
    assert evaluate_admission(pol, RequestContext(DataClass.CUSTOMER_DATA)).admitted is False


def test_ct_fully_compliant_admits_pii():
    assert evaluate_admission(_policy(), RequestContext(DataClass.PII)).admitted is True


def test_ct_registry_kimi_is_code_only_and_denies_pii():
    kimi = load_policies()["kimi-k3"]
    assert kimi.max_data_class == DataClass.CODE_ONLY
    assert (
        evaluate_admission(kimi, RequestContext(DataClass.CODE_ONLY, contains_pii=True)).admitted
        is False
    )


def test_ct_registry_local_engine_serves_pii():
    local = load_policies()["youtab-home"]
    assert evaluate_admission(local, RequestContext(DataClass.PII)).admitted is True
