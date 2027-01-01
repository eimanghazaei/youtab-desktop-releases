"""Bounded fail-closed permit for legacy payment-provider mutations.

Payment rows and renewal claims are deliberately committed before Mollie is
called so a webhook or operator can reconcile an ambiguous outcome. The permit
uses the caller's session and a PostgreSQL shared row lock: each in-flight
payment consumes one connection, while an Owner arm/update waits for already
admitted calls to finish.
"""

from __future__ import annotations

import logging
import threading
from types import TracebackType
from typing import Literal
from weakref import WeakSet

from app.security.effect_kill_switch import (
    EffectKillSwitchRefused,
    EffectKillSwitchSnapshot,
    require_effect_execution_enabled,
)
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)


class PaymentEffectAuthority:
    """Opaque, live capability minted only after the authoritative DB check."""

    __slots__ = ("snapshot", "__weakref__")

    def __init__(self, snapshot: EffectKillSwitchSnapshot) -> None:
        self.snapshot = snapshot


_ACTIVE_AUTHORITIES: WeakSet[PaymentEffectAuthority] = WeakSet()
_ACTIVE_AUTHORITIES_LOCK = threading.Lock()


def require_payment_effect_authority(authority: object) -> PaymentEffectAuthority:
    """Refuse absent, forged, expired, or already-released capabilities."""

    if not isinstance(authority, PaymentEffectAuthority):
        raise EffectKillSwitchRefused("payment_effect_authority_missing")
    with _ACTIVE_AUTHORITIES_LOCK:
        if authority not in _ACTIVE_AUTHORITIES:
            raise EffectKillSwitchRefused("payment_effect_authority_inactive")
    return authority


class PaymentEffectPermit:
    """Own one shared authority transaction for one provider mutation.

    The caller must have committed durable intent before entering.  Reusing its
    session avoids the two-connection hold-and-wait pattern that can exhaust a
    bounded pool under concurrent payments.  This permit owns the transaction,
    but never the session itself.
    """

    def __init__(self, db: Session) -> None:
        self._db = db
        self._authority: PaymentEffectAuthority | None = None

    def __enter__(self) -> PaymentEffectAuthority:
        try:
            snapshot = require_effect_execution_enabled(self._db, lock_mode="shared")
            authority = PaymentEffectAuthority(snapshot)
            with _ACTIVE_AUTHORITIES_LOCK:
                _ACTIVE_AUTHORITIES.add(authority)
            self._authority = authority
            return authority
        except Exception as exc:
            try:
                self._db.rollback()
            except Exception as cleanup_error:
                raise EffectKillSwitchRefused("kill_switch_state_unavailable") from cleanup_error
            if isinstance(exc, EffectKillSwitchRefused):
                raise
            raise EffectKillSwitchRefused("kill_switch_state_unavailable") from exc

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        del exc_type, traceback
        authority, self._authority = self._authority, None
        if authority is not None:
            with _ACTIVE_AUTHORITIES_LOCK:
                _ACTIVE_AUTHORITIES.discard(authority)
        if exc is not None:
            try:
                self._db.rollback()
            except Exception as cleanup_error:
                raise EffectKillSwitchRefused("kill_switch_state_unavailable") from cleanup_error
            return False
        try:
            # Persist the provider identity (when one exists) and release the
            # shared authority lock atomically on the same connection.
            self._db.commit()
        except Exception as cleanup_error:
            try:
                self._db.rollback()
            except Exception:
                log.exception("payment authority rollback failed after commit failure")
            # The provider may already have accepted the operation. Refuse a
            # success response without labelling durable state known-failed.
            raise EffectKillSwitchRefused("kill_switch_state_unavailable") from cleanup_error
        return False


def payment_effect_permit(db: Session) -> PaymentEffectPermit:
    """Return a permit; entering it performs the authoritative DB read."""

    return PaymentEffectPermit(db)


__all__ = [
    "PaymentEffectAuthority",
    "PaymentEffectPermit",
    "payment_effect_permit",
    "require_payment_effect_authority",
]
