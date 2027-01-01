"""Phase 5.F.1.4.b — IP allow-list service for super_admin privileged
actions.

This module is the enforcement core. It implements:

* ``is_ip_allowed_for_super_admin`` — the matcher called by privileged
  MFA recovery routes BEFORE step-up MFA.
* ``add_entry`` / ``disable_entry`` / ``list_entries_for_user`` — the
  self-service CRUD for allow-list management.

Enforcement order (§5 #1 of the design doc):

  1. Env flag — if ``ADMIN_IP_ALLOWLIST_ENFORCEMENT_ENABLED`` is false,
     short-circuit to allow + emit ``_enforcement_disabled`` audit.
  2. Localhost bypass — ``127.0.0.0/8`` and ``::1`` always allowed +
     emit ``_localhost_bypass`` audit.
  3. Bootstrap grace — if the actor has zero rows in
     ``super_admin_ip_allowlist``, allow + emit ``_bootstrap_used``
     audit. Once any row exists, grace is OFF permanently for that
     actor (invariant §5 #2).
  4. Lazy sweep — past-expires_at rows get terminalised, with §5 #9
     last-entry sweep protection: if a user has exactly one active
     entry and it would expire, the row's ``expires_at_overdue``
     flag is set instead and the row continues to match.
  5. Match — iterate active rows. First CIDR that contains the
     client IP wins; emit ``_allowed`` audit + update last_used_at.
  6. No match → emit ``_blocked`` audit, return (False, reason).

Trust boundary: the route layer trusts that ``actor_user_id`` is a
verified super_admin. This module does NOT re-check RBAC.

OWASP mapping: A07 (Identification & Authentication) — this module IS
the second-axis defence; A09 (Logging) — every enforcement decision
emits an audit row.
"""
from __future__ import annotations

import ipaddress
import logging
import os
import uuid
from datetime import UTC, datetime
from typing import Any

from app.admin.safety_controls import audit_kinds
from app.auth.audit import record as audit_record
from app.db.admin_ip_allowlist_models import (
    FAMILY_IPV4,
    FAMILY_IPV6,
    STATUS_ACTIVE,
    STATUS_DISABLED,
    STATUS_EXPIRED,
    SuperAdminIpAllowlist,
)
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration / constants
# ---------------------------------------------------------------------------


ENFORCEMENT_ENABLED_ENV: str = "ADMIN_IP_ALLOWLIST_ENFORCEMENT_ENABLED"
"""Env var name. Default: ``false`` for the 5.F.1.4.b initial ship."""

ALLOWLIST_HARD_CAP: int = 20
"""Maximum number of ``status=active`` entries per super_admin.
Adding the 21st returns 409 ``allowlist_cap_exceeded``."""

MIN_PREFIX_V4: int = 8
"""Reject IPv4 CIDRs with prefix shorter than this — i.e., a /7 or
broader is rejected as ``cidr_too_broad``. This blocks the
``0.0.0.0/0`` shortcut that would defeat the purpose."""

MIN_PREFIX_V6: int = 16
"""Reject IPv6 CIDRs with prefix shorter than this — ``::/15`` or
broader is rejected as ``cidr_too_broad``."""

LABEL_MAX_LEN: int = 128


# ---------------------------------------------------------------------------
# Exception types — mapped to RFC 7807 problem detail by the route layer.
# ---------------------------------------------------------------------------


class IpAllowlistError(RuntimeError):
    """Base class for allow-list service errors."""


class IpNotAllowed(IpAllowlistError):
    """Source IP failed the allow-list check. → HTTP 403."""


class LockoutPrevention(IpAllowlistError):
    """Attempt to disable own last active entry without
    ``acknowledge_lockout=True``. → HTTP 409."""


class InvalidCidr(IpAllowlistError):
    """CIDR string failed ``ipaddress.ip_network()`` parse. → HTTP 422."""


class CidrTooBroad(IpAllowlistError):
    """CIDR prefix shorter than the platform floor (/8 v4 or /16 v6).
    → HTTP 422."""


class AllowlistCapExceeded(IpAllowlistError):
    """Adding this entry would exceed the per-user cap of 20 active
    rows. → HTTP 409."""


class EntryNotFound(IpAllowlistError):
    """Entry id does not exist OR is not visible to the actor.
    → HTTP 404."""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _now() -> datetime:
    return datetime.now(UTC)


def _enforcement_enabled() -> bool:
    """Read the env flag. Default ``false`` per operator-locked
    rollout strategy."""
    return os.environ.get(ENFORCEMENT_ENABLED_ENV, "false").strip().lower() in {
        "true", "1", "yes", "on",
    }


def _is_localhost(client_ip: str) -> bool:
    """True iff the client IP is ``127.0.0.0/8`` or ``::1``."""
    try:
        ip = ipaddress.ip_address(client_ip)
    except (ValueError, TypeError):
        return False
    return ip.is_loopback


def _parse_and_validate_cidr(
    cidr_raw: str,
) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, str]:
    """Parse a CIDR string. Returns ``(ip_network, family)``.

    Raises:
        InvalidCidr: input is not a parseable CIDR / IP.
        CidrTooBroad: prefix length is below the platform floor.
    """
    if not cidr_raw or not isinstance(cidr_raw, str):
        raise InvalidCidr("cidr must be a non-empty string")
    cidr = cidr_raw.strip()
    try:
        net = ipaddress.ip_network(cidr, strict=False)
    except (ValueError, TypeError) as exc:
        raise InvalidCidr(f"invalid cidr: {exc}") from exc

    if isinstance(net, ipaddress.IPv4Network):
        if net.prefixlen < MIN_PREFIX_V4:
            raise CidrTooBroad(
                f"ipv4 prefix /{net.prefixlen} is broader than the platform "
                f"floor /{MIN_PREFIX_V4}"
            )
        return (net, FAMILY_IPV4)

    if isinstance(net, ipaddress.IPv6Network):
        if net.prefixlen < MIN_PREFIX_V6:
            raise CidrTooBroad(
                f"ipv6 prefix /{net.prefixlen} is broader than the platform "
                f"floor /{MIN_PREFIX_V6}"
            )
        return (net, FAMILY_IPV6)

    raise InvalidCidr("cidr did not parse as v4 or v6")


def _row_matches_ip(row: SuperAdminIpAllowlist, client_ip: str) -> bool:
    """True iff ``client_ip`` is contained in ``row.cidr``."""
    try:
        ip = ipaddress.ip_address(client_ip)
        net = ipaddress.ip_network(row.cidr, strict=False)
    except (ValueError, TypeError):
        return False
    # ipaddress handles family mismatch by returning False (no raise).
    return ip in net


def _active_entries_for_user(
    db: Session, user_id: str
) -> list[SuperAdminIpAllowlist]:
    """Return all rows for this user with ``status='active'``.

    Does NOT filter by ``expires_at`` — that's done by the lazy sweep.
    """
    return (
        db.query(SuperAdminIpAllowlist)
        .filter(
            SuperAdminIpAllowlist.user_id == user_id,
            SuperAdminIpAllowlist.status == STATUS_ACTIVE,
        )
        .all()
    )


def _user_has_any_entry(db: Session, user_id: str) -> bool:
    """True iff the user has ANY row in the table, regardless of
    status. Used by bootstrap-grace check (invariant §5 #2)."""
    return (
        db.query(SuperAdminIpAllowlist)
        .filter(SuperAdminIpAllowlist.user_id == user_id)
        .first()
        is not None
    )


def _lazy_expire_with_last_entry_protection(
    db: Session, user_id: str
) -> None:
    """Sweep active entries past their ``expires_at``. Implements the
    §5 #9 last-entry sweep protection: if the user has exactly one
    active entry and it would expire, flag its ``expires_at_overdue``
    instead of changing status.
    """
    now = _now()
    active_entries = (
        db.query(SuperAdminIpAllowlist)
        .filter(
            SuperAdminIpAllowlist.user_id == user_id,
            SuperAdminIpAllowlist.status == STATUS_ACTIVE,
        )
        .all()
    )

    if not active_entries:
        return

    overdue = [
        e for e in active_entries
        if e.expires_at is not None and e.expires_at <= now
    ]
    if not overdue:
        return

    # If the user has more than one active entry, expire the overdue
    # ones normally. If they have only one, protect it.
    if len(active_entries) <= 1:
        # The single overdue entry is also the user's last active
        # entry. Apply protection.
        protected = overdue[0]
        if not protected.expires_at_overdue:
            protected.expires_at_overdue = True
            db.commit()
            audit_record(
                db,
                kind=audit_kinds.ADMIN_IP_ALLOWLIST_LAST_ENTRY_EXPIRY_SKIPPED,
                org_id="__system_allowlist__",
                user_id=user_id,
                actor_user_id="__system_lazy_expiry__",
                payload={
                    "entry_id": protected.id,
                    "target_user_id": user_id,
                    "expires_at": (
                        protected.expires_at.isoformat()
                        if protected.expires_at else None
                    ),
                    "cidr": protected.cidr,
                    "reason": "last_active_entry_for_user",
                },
                commit=True,
            )
        return

    # Multiple active entries; safe to expire the overdue ones.
    for entry in overdue:
        entry.status = STATUS_EXPIRED
    db.commit()
    for entry in overdue:
        audit_record(
            db,
            kind=audit_kinds.ADMIN_IP_ALLOWLIST_ENTRY_EXPIRED,
            org_id="__system_allowlist__",
            user_id=user_id,
            actor_user_id="__system_lazy_expiry__",
            payload={
                "entry_id": entry.id,
                "target_user_id": user_id,
                "expires_at": (
                    entry.expires_at.isoformat() if entry.expires_at else None
                ),
                "cidr": entry.cidr,
            },
            commit=True,
        )


# ---------------------------------------------------------------------------
# Public matcher — called by privileged-recovery routes
# ---------------------------------------------------------------------------


def is_ip_allowed_for_super_admin(
    db: Session,
    *,
    actor_user_id: str,
    client_ip: str,
    route_label: str = "",
    ip_address: str | None = None,
    user_agent: str | None = None,
    request_id: str | None = None,
) -> tuple[bool, str]:
    """Enforce the IP allow-list for a super_admin's privileged action.

    Returns ``(allowed, reason)``:
      * ``(True, 'enforcement_disabled')`` — env flag is off.
      * ``(True, 'localhost_bypass')`` — client is loopback.
      * ``(True, 'bootstrap_grace')`` — user has no allow-list rows yet.
      * ``(True, 'matched:<cidr>')`` — at least one entry matched.
      * ``(False, 'not_allowed')`` — no match, user already has entries.

    Emits exactly ONE audit row per call, per the audit-pair invariant
    (§5 #6). The caller is expected to raise ``IpNotAllowed`` if
    ``allowed`` is False.
    """
    common = {
        "ip_address": ip_address or client_ip,
        "user_agent": user_agent,
        "request_id": request_id,
    }

    # 1. Env-flag enforcement toggle (operator-locked rollout strategy).
    if not _enforcement_enabled():
        audit_record(
            db,
            kind=audit_kinds.ADMIN_IP_ALLOWLIST_ENFORCEMENT_DISABLED,
            org_id="__system_allowlist__",
            user_id=actor_user_id,
            actor_user_id=actor_user_id,
            payload={
                "client_ip": client_ip,
                "actor_user_id": actor_user_id,
                "route": route_label,
            },
            commit=True,
            **common,
        )
        return (True, "enforcement_disabled")

    # 2. Localhost bypass (§2.3 Layer 1).
    if _is_localhost(client_ip):
        audit_record(
            db,
            kind=audit_kinds.ADMIN_IP_ALLOWLIST_LOCALHOST_BYPASS,
            org_id="__system_allowlist__",
            user_id=actor_user_id,
            actor_user_id=actor_user_id,
            payload={
                "client_ip": client_ip,
                "actor_user_id": actor_user_id,
                "route": route_label,
            },
            commit=True,
            **common,
        )
        return (True, "localhost_bypass")

    # 3. Lazy expire (with last-entry protection).
    _lazy_expire_with_last_entry_protection(db, actor_user_id)

    # 4. Bootstrap grace — user has zero rows.
    if not _user_has_any_entry(db, actor_user_id):
        audit_record(
            db,
            kind=audit_kinds.ADMIN_IP_ALLOWLIST_BOOTSTRAP_USED,
            org_id="__system_allowlist__",
            user_id=actor_user_id,
            actor_user_id=actor_user_id,
            payload={
                "client_ip": client_ip,
                "actor_user_id": actor_user_id,
                "route": route_label,
            },
            commit=True,
            **common,
        )
        return (True, "bootstrap_grace")

    # 5. Match against active entries.
    entries = _active_entries_for_user(db, actor_user_id)
    for entry in entries:
        if _row_matches_ip(entry, client_ip):
            # Update last_used_at, emit allowed audit.
            entry.last_used_at = _now()
            db.commit()
            audit_record(
                db,
                kind=audit_kinds.ADMIN_IP_ALLOWLIST_ALLOWED,
                org_id="__system_allowlist__",
                user_id=actor_user_id,
                actor_user_id=actor_user_id,
                payload={
                    "client_ip": client_ip,
                    "actor_user_id": actor_user_id,
                    "route": route_label,
                    "matched_cidr": entry.cidr,
                    "entry_id": entry.id,
                },
                commit=True,
                **common,
            )
            return (True, f"matched:{entry.cidr}")

    # 6. No match.
    audit_record(
        db,
        kind=audit_kinds.ADMIN_IP_ALLOWLIST_BLOCKED,
        org_id="__system_allowlist__",
        user_id=actor_user_id,
        actor_user_id=actor_user_id,
        payload={
            "client_ip": client_ip,
            "actor_user_id": actor_user_id,
            "route": route_label,
            "failure_class": "no_matching_entry",
            "active_entry_count": len(entries),
        },
        commit=True,
        **common,
    )
    return (False, "not_allowed")


# ---------------------------------------------------------------------------
# CRUD operations
# ---------------------------------------------------------------------------


def _count_active_for_user(db: Session, user_id: str) -> int:
    return (
        db.query(SuperAdminIpAllowlist)
        .filter(
            SuperAdminIpAllowlist.user_id == user_id,
            SuperAdminIpAllowlist.status == STATUS_ACTIVE,
        )
        .count()
    )


def add_entry(
    db: Session,
    *,
    target_user_id: str,
    actor_user_id: str,
    cidr: str,
    label: str,
    expires_at: datetime | None = None,
    notes: str | None = None,
    ip_address: str | None = None,
    user_agent: str | None = None,
    request_id: str | None = None,
) -> SuperAdminIpAllowlist:
    """Add an active allow-list entry for ``target_user_id``.

    Raises:
        InvalidCidr | CidrTooBroad: CIDR validation failed.
        AllowlistCapExceeded: target user already has 20 active entries.
    """
    net, family = _parse_and_validate_cidr(cidr)

    if _count_active_for_user(db, target_user_id) >= ALLOWLIST_HARD_CAP:
        raise AllowlistCapExceeded(
            f"user already has {ALLOWLIST_HARD_CAP} active entries; "
            f"disable some before adding more"
        )

    if not label or not label.strip():
        raise InvalidCidr("label is required")
    label_clean = label.strip()[:LABEL_MAX_LEN]

    row = SuperAdminIpAllowlist(
        id=str(uuid.uuid4()),
        user_id=target_user_id,
        cidr=str(net),
        cidr_family=family,
        label=label_clean,
        status=STATUS_ACTIVE,
        created_by_user_id=actor_user_id,
        expires_at=expires_at,
        notes=(notes.strip()[:4096] if notes else None),
    )
    db.add(row)
    db.commit()
    db.refresh(row)

    audit_record(
        db,
        kind=audit_kinds.ADMIN_IP_ALLOWLIST_ENTRY_ADDED,
        org_id="__system_allowlist__",
        user_id=target_user_id,
        actor_user_id=actor_user_id,
        payload={
            "entry_id": row.id,
            "target_user_id": target_user_id,
            "created_by_user_id": actor_user_id,
            "cidr": row.cidr,
            "cidr_family": family,
            "label": label_clean,
            "expires_at": (
                expires_at.isoformat() if expires_at else None
            ),
        },
        ip_address=ip_address,
        user_agent=user_agent,
        request_id=request_id,
        commit=True,
    )
    return row


def disable_entry(
    db: Session,
    *,
    entry_id: str,
    actor_user_id: str,
    acknowledge_lockout: bool = False,
    reason: str | None = None,
    ip_address: str | None = None,
    user_agent: str | None = None,
    request_id: str | None = None,
) -> SuperAdminIpAllowlist:
    """Soft-disable an allow-list entry (status → disabled).

    Lockout-prevention invariant (§5 #4): if the entry is the actor's
    OWN last active entry, refuse unless ``acknowledge_lockout=True``.
    This does NOT apply to disabling ANOTHER super_admin's entries —
    that's intentional for incident response.

    Raises:
        EntryNotFound: entry id not found.
        LockoutPrevention: actor would lock themselves out.
    """
    row = (
        db.query(SuperAdminIpAllowlist)
        .filter(SuperAdminIpAllowlist.id == entry_id)
        .first()
    )
    if row is None:
        raise EntryNotFound(f"entry {entry_id!r} not found")
    if row.status == STATUS_DISABLED:
        # Idempotent — already disabled.
        return row

    # Lockout-prevention check.
    if row.user_id == actor_user_id and not acknowledge_lockout:
        # Is this the actor's LAST active entry?
        active_count = _count_active_for_user(db, actor_user_id)
        if active_count <= 1 and row.status == STATUS_ACTIVE:
            raise LockoutPrevention(
                "disabling this entry would leave you with zero active "
                "allow-list entries. Re-submit with acknowledge_lockout=true "
                "if you understand the consequences."
            )

    row.status = STATUS_DISABLED
    row.disabled_at = _now()
    row.disabled_by_user_id = actor_user_id
    row.disabled_reason = (reason.strip()[:4096] if reason else None)
    db.commit()
    db.refresh(row)

    audit_record(
        db,
        kind=audit_kinds.ADMIN_IP_ALLOWLIST_ENTRY_DISABLED,
        org_id="__system_allowlist__",
        user_id=row.user_id,
        actor_user_id=actor_user_id,
        payload={
            "entry_id": row.id,
            "target_user_id": row.user_id,
            "disabled_by_user_id": actor_user_id,
            "disabled_reason": row.disabled_reason,
            "cidr": row.cidr,
            "acknowledge_lockout": acknowledge_lockout,
        },
        ip_address=ip_address,
        user_agent=user_agent,
        request_id=request_id,
        commit=True,
    )
    return row


def list_entries_for_user(
    db: Session,
    *,
    user_id: str,
    include_disabled: bool = False,
) -> list[SuperAdminIpAllowlist]:
    """Return all allow-list entries for a user, newest-first.

    By default returns only ``status in {active, expired}`` (the
    operational set). Pass ``include_disabled=True`` to see the full
    history including soft-deleted rows.
    """
    q = db.query(SuperAdminIpAllowlist).filter(
        SuperAdminIpAllowlist.user_id == user_id
    )
    if not include_disabled:
        q = q.filter(SuperAdminIpAllowlist.status != STATUS_DISABLED)
    return q.order_by(SuperAdminIpAllowlist.created_at.desc()).all()


def entry_to_dict(row: SuperAdminIpAllowlist) -> dict[str, Any]:
    """Shape a row for an API response."""
    return {
        "id": row.id,
        "user_id": row.user_id,
        "cidr": row.cidr,
        "cidr_family": row.cidr_family,
        "label": row.label,
        "status": row.status,
        "created_by_user_id": row.created_by_user_id,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "expires_at": row.expires_at.isoformat() if row.expires_at else None,
        "last_used_at": (
            row.last_used_at.isoformat() if row.last_used_at else None
        ),
        "expires_at_overdue": bool(row.expires_at_overdue),
        "disabled_at": row.disabled_at.isoformat() if row.disabled_at else None,
        "disabled_by_user_id": row.disabled_by_user_id,
        "disabled_reason": row.disabled_reason,
        "notes": row.notes,
    }


__all__ = [
    "ENFORCEMENT_ENABLED_ENV",
    "ALLOWLIST_HARD_CAP",
    "MIN_PREFIX_V4",
    "MIN_PREFIX_V6",
    "IpAllowlistError",
    "IpNotAllowed",
    "LockoutPrevention",
    "InvalidCidr",
    "CidrTooBroad",
    "AllowlistCapExceeded",
    "EntryNotFound",
    "is_ip_allowed_for_super_admin",
    "add_entry",
    "disable_entry",
    "list_entries_for_user",
    "entry_to_dict",
]
