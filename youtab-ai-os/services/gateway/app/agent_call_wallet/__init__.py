"""Agent Call wallet — money in, minutes out.

Public surface:

>>> from app.agent_call_wallet import (
...     NoCredit, ensure_call_affordable, charge_for_call, wallet_view,
... )

The voice subsystem depends on this package, never the reverse.
"""

from __future__ import annotations

from app.agent_call_wallet.debt import (
    list_notices,
    raise_debt_notice,
    send_invoice_for,
)
from app.agent_call_wallet.service import (
    NoCredit,
    WalletError,
    charge_for_call,
    credit_topup,
    ensure_call_affordable,
    get_or_create_wallet,
    list_transactions,
    wallet_view,
)
from app.agent_call_wallet.tariff import (
    active_tariff,
    cents_to_minutes,
    seconds_to_cents,
    set_tariff,
)

__all__ = [
    "NoCredit",
    "WalletError",
    "active_tariff",
    "cents_to_minutes",
    "charge_for_call",
    "credit_topup",
    "ensure_call_affordable",
    "get_or_create_wallet",
    "list_notices",
    "raise_debt_notice",
    "send_invoice_for",
    "list_transactions",
    "seconds_to_cents",
    "set_tariff",
    "wallet_view",
]
