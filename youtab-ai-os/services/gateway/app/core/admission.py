"""Criteria-based provider admission for the Youtab brain (fail-closed).

Replaces the hardcoded two-name allowlist in ADR-0020 with data-driven admission:
a provider is permitted for a request only when the request's *effective data
class* is within that provider's proven ceiling AND the provider satisfies the
baseline governance criteria. Anything ambiguous DENIES.

This is the enforceable form the ADR-0020 amendment requires ("an explicit
condition in the allowlist logic, not just a comment"): the Kimi-K3 code-only
gate is a branch here, not a note. The per-provider criteria live as registry
DATA in provider_admission.json, so admitting or gating a provider is a data edit.

Additive and NOT wired into the live router — wiring is part of the separate
selection-model design. It exists so the fail-closed guarantee is PROVEN code.
"""
import json
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

_DATA_FILE = Path(__file__).with_name("provider_admission.json")


class DataClass(IntEnum):
    """Sensitivity ladder. Higher = more sensitive. A provider's ceiling is the
    most sensitive class it may handle; a request above it is denied."""
    CODE_ONLY = 0      # source / snippets, no customer data, no personal data
    INTERNAL = 1       # internal non-personal operational data
    CUSTOMER_DATA = 2  # customer / business data (may include personal data)
    PII = 3            # personal data / special categories


@dataclass(frozen=True)
class ProviderPolicy:
    provider_id: str
    engine: str
    max_data_class: DataClass
    eu_transfer_basis: bool
    retention_declared: bool
    training_use_declared_off: bool
    capabilities_declared: bool
    credentials_encrypted_at_rest: bool
    verification: str


@dataclass(frozen=True)
class RequestContext:
    """What the selection model will attach to each request. Flags raise the
    effective class so a mislabeled data_class cannot smuggle PII past the gate."""
    data_class: DataClass = DataClass.CODE_ONLY
    contains_pii: bool = False
    contains_customer_data: bool = False


@dataclass(frozen=True)
class AdmissionResult:
    admitted: bool
    reason: str


def load_policies(path=_DATA_FILE):
    """Load provider policies from registry DATA. A malformed/missing entry is
    a hard error, not a silent skip — we never want to fail *open*."""
    raw = json.loads(Path(path).read_text())
    policies = {}
    for p in raw["providers"]:
        policies[p["provider_id"]] = ProviderPolicy(
            provider_id=p["provider_id"],
            engine=p["engine"],
            max_data_class=DataClass[p["max_data_class"]],
            eu_transfer_basis=bool(p["eu_transfer_basis"]),
            retention_declared=bool(p["retention_declared"]),
            training_use_declared_off=bool(p["training_use_declared_off"]),
            capabilities_declared=bool(p["capabilities_declared"]),
            credentials_encrypted_at_rest=bool(p["credentials_encrypted_at_rest"]),
            verification=p.get("verification", ""),
        )
    return policies


def effective_class(req):
    """The request's true sensitivity: the declared class raised by any flag."""
    cls = req.data_class
    if req.contains_customer_data:
        cls = max(cls, DataClass.CUSTOMER_DATA)
    if req.contains_pii:
        cls = max(cls, DataClass.PII)
    return cls


def evaluate_admission(policy, req):
    """Return whether `policy` may serve `req`. Every failure path DENIES."""
    # Baseline governance gate (ADR-0066 A3/A4 + credential handling): a provider
    # missing capability or credential proof is admissible for nothing.
    if not policy.capabilities_declared:
        return AdmissionResult(False, "capabilities not declared (ADR-0066 A3)")
    if not policy.credentials_encrypted_at_rest:
        return AdmissionResult(False, "credential handling not proven (encrypt-at-rest)")

    eff = effective_class(req)

    # The fail-closed data-class gate. This is the Kimi-K3 condition, enforced for
    # every provider: exceed the ceiling -> DENY. No silent substitution.
    if eff > policy.max_data_class:
        return AdmissionResult(
            False,
            "data class {} exceeds {} ceiling {}".format(
                eff.name, policy.provider_id, policy.max_data_class.name),
        )

    # Anything above CODE_ONLY additionally needs a lawful transfer basis,
    # declared retention, and training-use ruled out — each in writing.
    if eff > DataClass.CODE_ONLY:
        if not policy.eu_transfer_basis:
            return AdmissionResult(False, "no lawful EU-transfer basis for non-code data")
        if not policy.retention_declared:
            return AdmissionResult(False, "retention terms not declared")
        if not policy.training_use_declared_off:
            return AdmissionResult(False, "training-use of inputs not ruled out in writing")

    return AdmissionResult(True, "admitted for {}".format(eff.name))
