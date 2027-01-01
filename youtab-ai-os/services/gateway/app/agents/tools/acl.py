"""ADR-0047 — the Tool ACL decision (allow ∧ ¬deny, deny-first).

This is the *pure* twin of the contract-backed structural gate
:func:`app.cognitive.agents.adapter.enforce_tool_acl_async` (adapter.py
line 251), which already implements ``tool in allowed ∧ tool ∉ denied``
against the persisted role contract. The executor uses that adapter for
contract-backed principals; for an *inherited* capability envelope
(ADR-0047 "autonomous recursive Agents with inherited authorized
capability") the ACL is passed in directly and this pure predicate
decides, so the two paths cannot drift.

Rules (ADR-0047 Decision):

* a versioned **deny rule always wins over a grant** — denied is
  checked first;
* **absence of a grant is denial** — a tool that is neither allowed nor
  denied is refused, not permitted;
* a ``None`` ACL is *not* a decision at all: it means unconfigured /
  inherit and is handled one layer up, never coerced to deny-all here.
"""

from __future__ import annotations

from enum import Enum

from app.agents.tools.models import RefusalReason
from app.cognitive.agents.models import ToolACL

__all__ = ["AclDecision", "AclVerdict", "decide"]


class AclVerdict(str, Enum):
    ALLOW = "allow"
    DENY = "deny"


class AclDecision:
    """The verdict plus the precise refusal reason on a deny."""

    __slots__ = ("verdict", "reason")

    def __init__(self, verdict: AclVerdict, reason: RefusalReason | None) -> None:
        self.verdict = verdict
        self.reason = reason

    @property
    def allowed(self) -> bool:
        return self.verdict is AclVerdict.ALLOW

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return f"AclDecision({self.verdict.value}, {self.reason})"


_ALLOW = AclDecision(AclVerdict.ALLOW, None)


def decide(acl: ToolACL, tool_name: str) -> AclDecision:
    """Return the allow ∧ ¬deny verdict for ``tool_name`` under ``acl``.

    Deny is evaluated **before** allow so an explicit deny rule beats a
    grant even when both name the tool. A tool absent from both sets is
    denied (``ACL_ABSENT_GRANT``) — never permitted by default.
    """
    if tool_name in acl.denied_tools:
        # Deny rule wins over any grant.
        return AclDecision(AclVerdict.DENY, RefusalReason.ACL_DENY_RULE)
    if tool_name in acl.allowed_tools:
        return _ALLOW
    # Absence of a grant is denial.
    return AclDecision(AclVerdict.DENY, RefusalReason.ACL_ABSENT_GRANT)
