"""Pure deployment-canary identity constants with no database side effects.

The producer readiness helper deliberately has no PostgreSQL credential.  Keep
its shared identity vocabulary importable without loading ORM models or the
process-role settings gate; database-backed recovery remains in
``deployment_canary``.
"""

CANARY_TENANT_ID = "platform"
CANARY_PRODUCER_ID = "deployment-probe-producer"
CANARY_VERIFIER_ID = "deployment-probe-verifier"
CANARY_BINDING_KEY = "wp13-production-deployment-canary"
CANARY_ARTIFACT_PREFIX = "artifact://wp13-production-canary/"


__all__ = [
    "CANARY_ARTIFACT_PREFIX",
    "CANARY_BINDING_KEY",
    "CANARY_PRODUCER_ID",
    "CANARY_TENANT_ID",
    "CANARY_VERIFIER_ID",
]
