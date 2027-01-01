# Adapted pure R4 numerical/feature module; canonical upload/Brain owns execution and authority.
"""Small shared pieces: the refusal, number formatting and calendar helpers."""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation, localcontext
from typing import Any


class PredictiveRefusal(Exception):
    """An honest refusal. It carries codes and counts only; the caller renders the words."""

    def __init__(self, code: str, reason_code: str, *, params: dict | None = None,
                 counts: dict | None = None):
        super().__init__(f"{code}:{reason_code}")
        self.code = code
        self.reason_code = reason_code
        self.params = {key: _text(value) for key, value in (params or {}).items()}
        self.counts = {key: str(int(value)) for key, value in (counts or {}).items()}

    def as_dict(self) -> dict:
        return {"code": self.code, "reason_code": self.reason_code, "params": self.params,
                "counts": self.counts}


def _text(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return [_text(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, float, Decimal)):
        return dec(value, 4)
    return str(value)


def dec(value: Any, places: int = 2) -> str | None:
    """A number as a Decimal string with a fixed number of places (half-even)."""
    if value is None:
        return None
    try:
        number = value if isinstance(value, Decimal) else Decimal(str(float(value)))
    except (InvalidOperation, ValueError, TypeError):
        return None
    if not number.is_finite():
        return None
    with localcontext() as context:
        context.prec = 40
        out = number.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_EVEN)
    text = format(out, "f")
    return "0" + text[2:] if text.startswith("-0") and Decimal(text) == 0 else text


def prob(value: float | None) -> str | None:
    """Probabilities and confidences: four places, clipped to [0, 1]."""
    if value is None or not math.isfinite(value):
        return None
    return dec(min(max(value, 0.0), 1.0), 4)


def to_decimal(value: Any) -> Decimal | None:
    if value is None:
        return None
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return number if number.is_finite() else None


def to_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def month_index(day: date) -> int:
    return day.year * 12 + day.month - 1


def last_complete_month(as_of: date) -> int:
    """The month index of the last month that has fully happened by `as_of`."""
    return month_index(as_of) - (0 if (as_of + timedelta(days=1)).day == 1 else 1)


def month_start(index: int) -> date:
    return date(index // 12, index % 12 + 1, 1)


def month_label(index: int) -> str:
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def quantile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolated quantile (type 7, the numpy default) of an ascending list."""
    if not sorted_values:
        raise ValueError("empty")
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = q * (len(sorted_values) - 1)
    low = math.floor(position)
    high = min(low + 1, len(sorted_values) - 1)
    weight = position - low
    return sorted_values[low] * (1 - weight) + sorted_values[high] * weight

from enum import Enum

class RefusalCode(str, Enum):
    NO_MATCH="NO_MATCH"
    MISSING_SLOT="MISSING_SLOT"
    VERIFICATION_FAILED="VERIFICATION_FAILED"

class Refusal(Exception):
    """A first-class, typed refusal. Never carries data the principal cannot see."""

    def __init__(self, code: RefusalCode, detail: str, *, hint: str | None = None):
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.hint = hint

    def as_dict(self) -> dict:
        out = {"refusal": self.code.value, "detail": self.detail}
        if self.hint:
            out["hint"] = self.hint
        return out


def artifact_payload(scope, name, digest, payload, mapping_hash=None):
    """Deterministic data only; no store, registry, permission or adoption."""
    return dict(payload,model=name,model_version=f"{name}-data-{digest[:24]}",data_hash=digest,
                scope=scope,mapping_hash=mapping_hash)
