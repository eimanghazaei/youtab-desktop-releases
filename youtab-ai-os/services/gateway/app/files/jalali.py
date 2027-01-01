"""Pure R4 finjalali/normalize calendar primitives; no clock or authority.

Use the common supported interval of both donor algorithms (1178..1633 SH).
Conversion disagreement refuses rather than selecting one answer.
"""
from datetime import date, timedelta
import re

_BREAKS = (-61, 9, 38, 199, 426, 686, 756, 818, 1111, 1181, 1210,
           1635, 2060, 2097, 2192, 2262, 2324, 2394, 2456, 3178)
_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_MONTH_NAMES = dict(zip(
    ("فروردین", "اردیبهشت", "خرداد", "تیر", "مرداد", "شهریور", "مهر", "آبان", "آذر", "دی", "بهمن", "اسفند"),
    range(1, 13), strict=True,
))
_MONTH_NAMES.update(zip(
    ("farvardin", "ordibehesht", "khordad", "tir", "mordad", "shahrivar", "mehr", "aban", "azar", "dey", "bahman", "esfand"),
    range(1, 13), strict=True,
))


def _div(a, b):
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def _mod(a, b):
    return a - _div(a, b) * b


def _cal(jy):
    if not 1178 <= jy <= 1634:
        raise ValueError("unsupported Jalali year")
    gy, leap_j, jp, jump = jy + 621, -14, _BREAKS[0], 0
    for jm in _BREAKS[1:]:
        jump = jm - jp
        if jy < jm:
            break
        leap_j += _div(jump, 33) * 8 + _div(_mod(jump, 33), 4)
        jp = jm
    n = jy - jp
    leap_j += _div(n, 33) * 8 + _div(_mod(n, 33) + 3, 4)
    if _mod(jump, 33) == 4 and jump - n == 4:
        leap_j += 1
    leap_g = _div(gy, 4) - _div((_div(gy, 100) + 1) * 3, 4) - 150
    march = 20 + leap_j - leap_g
    if jump - n < 6:
        n = n - jump + _div(jump + 4, 33) * 33
    leap = _mod(_mod(n + 1, 33) - 1, 4)
    return (4 if leap == -1 else leap), gy, march


def _reference(jy, jm, jd):
    """Independent 33-year/day-cycle algorithm from R4 normalize._j2g."""
    jy += 1595
    days = -355668 + 365 * jy + (jy // 33) * 8 + ((jy % 33) + 3) // 4 + jd
    days += (jm - 1) * 31 if jm < 7 else (jm - 7) * 30 + 186
    gy = 400 * (days // 146097)
    days %= 146097
    if days > 36524:
        days -= 1
        gy += 100 * (days // 36524)
        days %= 36524
        if days >= 365:
            days += 1
    gy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        gy += (days - 1) // 365
        days = (days - 1) % 365
    gd = days + 1
    leap = gy % 4 == 0 and (gy % 100 != 0 or gy % 400 == 0)
    months = (31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    gm = 0
    while gd > months[gm]:
        gd -= months[gm]
        gm += 1
    return date(gy, gm + 1, gd)


def to_gregorian(jy, jm, jd):
    if any(type(x) is not int for x in (jy, jm, jd)) or not 1178 <= jy <= 1633:
        raise ValueError("unsupported Jalali date")
    leap, gy, march = _cal(jy)
    length = 31 if 1 <= jm <= 6 else 30 if 7 <= jm <= 11 else 30 if leap == 0 else 29
    if not 1 <= jm <= 12 or not 1 <= jd <= length:
        raise ValueError("invalid Jalali date")
    result = date(gy, 3, march) + timedelta(days=(jm - 1) * 31 - (jm // 7) * (jm - 7) + jd - 1)
    if result != _reference(jy, jm, jd):
        raise ValueError("independent calendar conversion disagrees")
    return result


def calendar_date(value, calendar):
    """Explicit numeric calendar only; unknown/relative dates need clarification."""
    value = value.translate(_DIGITS)
    match = re.fullmatch(r"([0-9]{4})([-/])([0-9]{1,2})\2([0-9]{1,2})", value)
    if match:
        year, month, day = int(match[1]), int(match[3]), int(match[4])
    else:
        named = re.fullmatch(r"([0-9]{1,2}) ([^0-9/\r\n]{2,20}) ([0-9]{4})", value)
        if named is None or calendar.lower() not in {"jalali", "جلالی"}:
            raise ValueError("date requires explicit year/month/day")
        name = named[2].lower().replace("ي", "ی")
        if name not in _MONTH_NAMES:
            raise ValueError("unknown Jalali month")
        year, month, day = int(named[3]), _MONTH_NAMES[name], int(named[1])
    if calendar.lower() in {"jalali", "جلالی"}:
        return to_gregorian(year, month, day).isoformat()
    if calendar.lower() in {"gregorian", "gregoriaans", "میلادی"}:
        return date(year, month, day).isoformat()
    raise ValueError("unknown calendar")
