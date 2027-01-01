"""Authoritative, fail-closed kill-switch gate for external effects.

HTTP middleware is an availability shield and may cache.  Effect dispatch is an
authority decision: it must read the singleton in the same database transaction
that claims the effect, and an unreadable or missing state can never mean
"disarmed".
"""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Literal
from weakref import WeakSet

from app.db.kill_switch_models import KILL_SWITCH_ROW_ID, PlatformKillSwitch
from sqlalchemy.orm import Session


class EffectKillSwitchRefused(RuntimeError):  # noqa: N818 - a refusal result, not a fault type
    """Effect execution is not authorized by a readable disarmed switch."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class EffectKillSwitchSnapshot:
    version: int


class CommunicationEffectAuthority:
    """Opaque live capability for one communication-provider mutation."""

    __slots__ = ("snapshot", "__weakref__")

    def __init__(self, snapshot: EffectKillSwitchSnapshot) -> None:
        self.snapshot = snapshot

    @property
    def version(self) -> int:
        return self.snapshot.version


_ACTIVE_COMMUNICATION_AUTHORITIES: WeakSet[CommunicationEffectAuthority] = WeakSet()
_ACTIVE_COMMUNICATION_AUTHORITIES_LOCK = threading.Lock()


def require_communication_effect_authority(
    authority: object,
) -> CommunicationEffectAuthority:
    """Refuse absent, forged, expired or already-released capabilities."""
    if not isinstance(authority, CommunicationEffectAuthority):
        raise EffectKillSwitchRefused("communication_effect_authority_missing")
    with _ACTIVE_COMMUNICATION_AUTHORITIES_LOCK:
        if authority not in _ACTIVE_COMMUNICATION_AUTHORITIES:
            raise EffectKillSwitchRefused("communication_effect_authority_inactive")
    return authority


# A communication provider call can outlive the HTTP middleware check and some
# legacy callers do not receive a request-owned Session.  Keep that compatibility
# path deliberately small: acquiring the semaphore happens before opening a DB
# session, so a provider surge cannot consume the entire application pool while
# waiting for authority.  Caller-owned sessions do not use this fallback.
def _bounded_env(name: str, default: float, minimum: float, maximum: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(value, maximum))


_FALLBACK_LIMIT = int(_bounded_env("COMMUNICATION_EFFECT_FALLBACK_LIMIT", 2, 1, 4))
_FALLBACK_WAIT_SECONDS = _bounded_env("COMMUNICATION_EFFECT_FALLBACK_WAIT_SECONDS", 1, 0.01, 5)
_fallback_capacity = threading.BoundedSemaphore(_FALLBACK_LIMIT)
_bound_session: ContextVar[Session | None] = ContextVar(
    "communication_effect_session", default=None
)


EffectKillSwitchLockMode = Literal["exclusive", "shared"]


def require_effect_execution_enabled(
    db: Session, *, lock_mode: EffectKillSwitchLockMode = "exclusive"
) -> EffectKillSwitchSnapshot:
    """Lock and verify the singleton before an effect is claimed or dispatched.

    Dispatch coordination keeps the historical exclusive default. A bounded
    provider permit may request PostgreSQL ``FOR SHARE`` so concurrent effects
    can proceed while an Owner arm/update waits for every admitted call.
    """

    if lock_mode not in {"exclusive", "shared"}:  # defensive for untyped callers
        raise EffectKillSwitchRefused("kill_switch_lock_mode_invalid")
    try:
        row = (
            db.query(PlatformKillSwitch)
            .filter(PlatformKillSwitch.id == KILL_SWITCH_ROW_ID)
            .with_for_update(read=lock_mode == "shared")
            .one_or_none()
        )
    except Exception as exc:  # the authority store being unknown is a denial
        raise EffectKillSwitchRefused("kill_switch_state_unavailable") from exc
    if row is None:
        raise EffectKillSwitchRefused("kill_switch_state_missing")
    if row.armed:
        raise EffectKillSwitchRefused("kill_switch_active")
    return EffectKillSwitchSnapshot(version=int(row.version))


def require_communication_effect_enabled(db: Session) -> EffectKillSwitchSnapshot:
    """Hold a shared singleton lock while one provider handoff is in flight.

    PostgreSQL ``FOR SHARE`` lets unrelated sends proceed concurrently, while an
    operator's ``FOR UPDATE`` arm waits for every already-authorized handoff and
    prevents any later handoff from entering.  A backend without row-level shared
    locking cannot prove that race property and is refused for real providers.
    """
    try:
        bind = db.get_bind()
        dialect_name = str(bind.dialect.name)
    except Exception as exc:
        raise EffectKillSwitchRefused("kill_switch_state_unavailable") from exc
    if dialect_name != "postgresql":
        raise EffectKillSwitchRefused("kill_switch_locking_unavailable")

    try:
        row = (
            db.query(PlatformKillSwitch)
            .filter(PlatformKillSwitch.id == KILL_SWITCH_ROW_ID)
            .with_for_update(read=True)
            # A request-owned Session may already have loaded this singleton.
            # Force the locked database value over any stale identity-map state;
            # otherwise an earlier ``armed=False`` object could survive a later
            # operator arm and turn this boundary back into fail-open behavior.
            .populate_existing()
            .one_or_none()
        )
    except Exception as exc:
        raise EffectKillSwitchRefused("kill_switch_state_unavailable") from exc
    if row is None:
        raise EffectKillSwitchRefused("kill_switch_state_missing")
    if row.armed:
        raise EffectKillSwitchRefused("kill_switch_active")
    return EffectKillSwitchSnapshot(version=int(row.version))


@contextmanager
def bind_communication_effect_session(db: Session) -> Iterator[None]:
    """Make a caller-owned session available to nested provider adapters."""
    token = _bound_session.set(db)
    try:
        yield
    finally:
        _bound_session.reset(token)


@contextmanager
def communication_effect_permit(
    db: Session | None = None,
) -> Iterator[CommunicationEffectAuthority]:
    """Authorize exactly one real communication-provider handoff.

    The lock remains live for the whole context.  Nested provider adapters reuse
    the caller-owned session bound by a route/service.  Legacy direct callers use
    a bounded, short-wait fallback session rather than failing open or exhausting
    the normal pool under load.
    """
    selected = db or _bound_session.get()
    owned = False
    capacity_acquired = False
    if selected is None:
        capacity_acquired = _fallback_capacity.acquire(timeout=_FALLBACK_WAIT_SECONDS)
        if not capacity_acquired:
            raise EffectKillSwitchRefused("communication_authority_capacity_exhausted")
        try:
            from app.db.database import SessionLocal

            selected = SessionLocal()
            owned = True
        except Exception as exc:
            _fallback_capacity.release()
            raise EffectKillSwitchRefused("kill_switch_state_unavailable") from exc

    authority: CommunicationEffectAuthority | None = None
    try:
        snapshot = require_communication_effect_enabled(selected)
        authority = CommunicationEffectAuthority(snapshot)
        with _ACTIVE_COMMUNICATION_AUTHORITIES_LOCK:
            _ACTIVE_COMMUNICATION_AUTHORITIES.add(authority)
        yield authority
    finally:
        if authority is not None:
            with _ACTIVE_COMMUNICATION_AUTHORITIES_LOCK:
                _ACTIVE_COMMUNICATION_AUTHORITIES.discard(authority)
        # Capacity release is the outermost cleanup guarantee.  A broken DB
        # connection may make rollback and close raise independently; neither
        # is allowed to leak the process-wide fallback token.
        try:
            if owned:
                try:
                    selected.rollback()
                finally:
                    selected.close()
        finally:
            if capacity_acquired:
                _fallback_capacity.release()


__all__ = [
    "CommunicationEffectAuthority",
    "EffectKillSwitchRefused",
    "EffectKillSwitchLockMode",
    "EffectKillSwitchSnapshot",
    "bind_communication_effect_session",
    "communication_effect_permit",
    "require_communication_effect_enabled",
    "require_communication_effect_authority",
    "require_effect_execution_enabled",
]
