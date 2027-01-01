"""Pure financial arithmetic over validated terms."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction


def decimal_invoice_total(data: dict, *, decimal) -> Decimal:
    subtotal = sum((decimal(item["quantity"]) * decimal(item["unit_price"])
                    for item in data["items"]), decimal(0))
    discount = (decimal(data["discount_percent"])
                if subtotal > decimal(data["discount_if_subtotal_gt"]) else decimal(0))
    return subtotal * (100 - discount) / 100 * (100 + decimal(data["vat_percent"])) / 100


def invoice_result(data: dict, *, decimal, decimal_total) -> str:
    quantum = decimal(1).scaleb(-data["minor_units"])
    with localcontext() as context:
        context.prec = 100
        actual = decimal_total(data).quantize(quantum, rounding=ROUND_HALF_UP)
    subtotal = sum((Fraction(item["quantity"]) * Fraction(item["unit_price"])
                    for item in data["items"]), Fraction(0))
    discount = (Fraction(data["discount_percent"]) / 100
                if subtotal > Fraction(data["discount_if_subtotal_gt"]) else Fraction(0))
    expected = subtotal * (1 - discount) * (1 + Fraction(data["vat_percent"]) / 100)
    scale = 10 ** data["minor_units"]
    half_up_minor = (2 * expected.numerator * scale + expected.denominator) // (2 * expected.denominator)
    if Fraction(actual) != Fraction(half_up_minor, scale):
        raise ArithmeticError("independent invoice verification failed")
    return f"{data['currency']} {actual:.{data['minor_units']}f}"


def loan_result(spec: dict[str, str], *, decimal, render) -> dict[str, str] | None:
    """Donor annuity closed form vs independent Decimal payment recurrence.

    General AST exponent/bit limits are unchanged. This bounded domain uses
    donor finsandbox's 20000-bit ceiling, <=600 months and <=3000 response chars.
    No fees, cent-rounding schedule, variable rates or loan lookup are inferred.
    """
    principal = Fraction(spec["principal"])
    rate = Fraction(spec["annual_nominal_percent"]) / 1200
    months, index = int(spec["months"]), int(spec["index"])
    growth = 1 + rate
    if (growth.numerator.bit_length() + growth.denominator.bit_length()) * months > 20000:
        return None
    payment = principal * rate / (1 - growth**-months) if rate else principal / months
    def balance(k):
        return principal * growth**k - payment * (growth**k - 1) / rate if rate else principal - payment*k
    expected = (payment if spec["kind"] == "payment" else balance(index) if spec["kind"] == "balance"
                else balance(index-1)*rate if spec["kind"] == "interest" else payment-balance(index-1)*rate)
    if abs(expected.numerator).bit_length() + expected.denominator.bit_length() > 20000:
        return None
    with localcontext() as context:
        context.prec = 110
        p, r = decimal(spec["principal"]), decimal(spec["annual_nominal_percent"]) / 1200
        pay = p*r/(1-(1+r)**-months) if r else p/months
        current, interest = p, decimal(0)
        for _ in range(index):
            interest = current*r
            current -= pay-interest
        actual = (pay if spec["kind"] == "payment" else current if spec["kind"] == "balance"
                  else interest if spec["kind"] == "interest" else pay-interest)
    if abs(Fraction(actual)-expected) > abs(expected)*Fraction(1,10**60)+Fraction(1,10**70):
        raise ArithmeticError("independent amortisation verification failed")
    value, exact = render(expected)
    if exact and len(exact) > 3000:
        return None
    return {"value": value, **({"exact": exact} if exact else {})}


def ddb_result(spec: dict[str, str], *, decimal, render) -> dict[str, str]:
    """R4 DDB Decimal loop vs independent Fraction closed-form salvage clamp."""
    life, year = int(Fraction(spec["life"])), int(Fraction(spec["year"]))
    cost, salvage = Fraction(spec["cost"]), Fraction(spec["salvage"])
    factor = max(Fraction(0), 1 - Fraction(2, life))
    book = max(salvage, cost * factor**year)
    previous = max(salvage, cost * factor**(year - 1))
    expected = book if spec["kind"] == "book" else previous - book
    with localcontext() as context:
        context.prec = 80
        current, floor = decimal(spec["cost"]), decimal(spec["salvage"])
        charge = decimal(0)
        for _ in range(year):
            charge = min(current * 2 / life, max(decimal(0), current - floor))
            current -= charge
        actual = current if spec["kind"] == "book" else charge
    tolerance = abs(expected) * Fraction(1, 10**60) + Fraction(1, 10**70)
    if abs(Fraction(actual) - expected) > tolerance:
        raise ArithmeticError("independent DDB verification failed")
    value, exact = render(expected)
    return {"value": value, **({"exact": exact} if exact else {})}


def _irr_npv_fraction(flows: list[str], rate: Fraction) -> Fraction:
    """Independent exact Horner evaluation, separate from Decimal powers."""
    value = Fraction(0)
    for flow in reversed(flows):
        value = Fraction(flow) + value / (1 + rate)
    return value


def irr_npv_decimal(flows: list[str], rate: Decimal, *, decimal) -> Decimal:
    return sum((decimal(flow) / (1 + rate) ** i for i, flow in enumerate(flows)), decimal(0))


def irr_result(flows: list[str], *, decimal, npv_decimal, render) -> dict[str, str] | None:
    """Adapt R4 bisection; certify the REPORTED approximation independently.

    Fixed search r in [-0.99, 10], equal periods, bounded 2..9 flows.
    A rate is approximate even if the rounded value happens to be a root.
    Unlike the donor, check the displayed rate, not an unreported midpoint.
    """
    low, high = Fraction(-99, 100), Fraction(10)
    if _irr_npv_fraction(flows, low) < 0 or _irr_npv_fraction(flows, high) > 0:
        return None
    with localcontext() as context:
        context.prec = 110
        lo, hi = decimal("-0.99"), decimal(10)
        for _ in range(256):
            mid = (lo + hi) / 2
            if npv_decimal(flows, mid) > 0:
                lo = mid
            else:
                hi = mid
        percent = (lo + hi) * 50
        for places in range(12, 65, 4):
            quantum = decimal(1).scaleb(-places)
            reported = percent.quantize(quantum, rounding=ROUND_HALF_UP)
            rate = Fraction(reported) / 100
            radius = Fraction(quantum) / 100
            residual = _irr_npv_fraction(flows, rate)
            if (abs(residual) <= Fraction(1, 10**9)
                    and _irr_npv_fraction(flows, rate - radius) >= 0
                    and _irr_npv_fraction(flows, rate + radius) <= 0):
                if abs(residual.numerator).bit_length() + residual.denominator.bit_length() > 4000:
                    raise ArithmeticError("IRR certificate exceeds numeric bound")
                return {
                    "rate_percent": render(Fraction(reported))[0],
                    "lower_percent": render(Fraction(reported - quantum))[0],
                    "upper_percent": render(Fraction(reported + quantum))[0],
                    "npv_at_reported_rate": str(residual),
                    "npv_absolute_limit": "0.000000001",
                    "rate_unit": "percent_per_cash_flow_period",
                    "approximate": "true",
                }
    raise ArithmeticError("independent IRR verification failed")
