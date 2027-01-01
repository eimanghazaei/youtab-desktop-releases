"""Authoritative package entitlements — what an authenticated account may do.

One subsystem, shared. Chat is the first caller; Agents, Files and Voice are the
reason it is a subsystem rather than a branch inside the Chat endpoint. Nothing
here selects an engine, ranks a model, or knows a provider exists: entitlement
answers *whether* a logical profile may be used, and One Brain remains the sole
authority on *which* one is used among those that may.
"""

from .contracts import (
    EntitlementContractError,
    EntitlementDocument,
    RollingRequestLimit,
    canonical_document_bytes,
    document_digest,
    parse_document,
)
from .free_v1 import (
    FREE_ENTITLEMENT_VERSION,
    FREE_PACKAGE_KEY,
    FREE_PACKAGE_PUBLIC_NAME,
    FREE_PRICING_POLICY_VERSION,
    FREE_V1_DIGEST,
    FREE_V1_DOCUMENT,
    PENDING_OWNER_DECISIONS,
)
from .resolver import EffectivePackage, UsageGovernanceUnavailable, resolve_effective_package

__all__ = [
    "FREE_ENTITLEMENT_VERSION",
    "FREE_PACKAGE_KEY",
    "FREE_PACKAGE_PUBLIC_NAME",
    "FREE_PRICING_POLICY_VERSION",
    "FREE_V1_DIGEST",
    "FREE_V1_DOCUMENT",
    "PENDING_OWNER_DECISIONS",
    "EffectivePackage",
    "EntitlementContractError",
    "EntitlementDocument",
    "RollingRequestLimit",
    "UsageGovernanceUnavailable",
    "canonical_document_bytes",
    "document_digest",
    "parse_document",
    "resolve_effective_package",
]
