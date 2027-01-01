"""Truthful verification boundary for execution of adopted artifacts.

The current inference adapters report the Engine/model they invoked, but they
do not bind that execution to a Learning Adoption candidate digest or expose an
authenticated provider receipt that this service can resolve. Consequently
there is no supported success path here yet. Keeping that limitation explicit
prevents caller-provided text, outcomes, references, or keys from manufacturing
execution authority while leaving the future typed receipt contract intact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .contracts import BindingKey, ExecutionReceipt
from .service import LearningAuthorityError


@dataclass(frozen=True)
class ExecutionVerification:
    outcome: str
    receipt: ExecutionReceipt | None = None
    reason: str = "provider_artifact_execution_evidence_unavailable"


def verify_execution_receipt(
    binding: BindingKey,
    receipt: ExecutionReceipt | None,
    *,
    session: Any,
) -> ExecutionVerification:
    """Return UNKNOWN until the executing adapter supplies resolvable proof.

    ``binding`` and ``session`` remain part of the boundary because a future
    implementation must resolve both the active adoption event and a durable,
    provider-authenticated receipt in the same verification operation. They
    are deliberately not enough to establish success today: registry/adoption
    state proves what *may* execute, not what the provider actually executed.

    A supplied receipt is rejected rather than trusted. No production adapter
    currently issues one, so accepting such an object would reintroduce the
    self-issued-HMAC fake green this boundary exists to remove.
    """
    del binding, session
    if receipt is not None:
        raise LearningAuthorityError("provider_artifact_execution_proof_unsupported")
    return ExecutionVerification(outcome="unknown")


__all__ = ["ExecutionVerification", "verify_execution_receipt"]
