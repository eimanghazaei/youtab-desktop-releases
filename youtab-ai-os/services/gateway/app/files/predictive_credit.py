# Adapted pure R4 numerical/feature module; canonical upload/Brain owns execution and authority.
"""C12: a credit limit proposal from late-payment risk, sales volume and exposure.

A recommendation only: nothing here writes a limit, and the result says so (applied: false).
The formula is deterministic and every money or risk parameter in it is tenant policy (from the
tenant policy file or passed explicitly); with one missing the tool refuses POLICY_MISSING, as
there is no default credit policy in code.

    S        = invoiced total over the last `sales_window_months` calendar months / that count
    p_late   = (own_late + 2 * base) / (own_due + 2),  base = (late + 1) / (due + 2) over all
               customers: the late-payment prior_late_rate (B2), over invoices due before as_of
    risk     = max(0, 1 - p_late / max_late_risk)
    raw      = S * months_of_sales_cover * risk
    proposed = min(max_limit, max(min_limit, floor(raw / rounding) * rounding))

so a customer with no late history and steady sales gets close to `months_of_sales_cover`
months of sales; one at `max_late_risk` or worse gets the policy floor `min_limit`.
"""
from __future__ import annotations

import calendar
import hashlib
import json
from datetime import date, timedelta
from decimal import Decimal, localcontext
from fractions import Fraction

from . import predictive_decisions as decide, predictive_features as models
from .predictive_common import PredictiveRefusal, to_decimal

TOOL = "propose_credit_limits"
FORMULA_VERSION = 1
FORMULA = ("proposed = clamp(floor(S * months_of_sales_cover * max(0, 1 - p_late / max_late_risk)"
           " / rounding) * rounding, min_limit, max_limit); S = invoiced total over the last"
           " sales_window_months / sales_window_months; p_late = (own_late + 2 * base) / (own_due + 2),"
           " base = (late + 1) / (due + 2) over all customers' invoices due before as_of")
REQUIRED = {
    "months_of_sales_cover": "positive",
    "max_late_risk": "fraction",
    "min_limit": "non_negative",
    "max_limit": "positive",
    "rounding": "positive",
    "sales_window_months": "integer",
    "min_history_invoices": "integer",
}


def months_back(day: date, months: int) -> date:
    """The same day `months` calendar months earlier (clamped to that month's length)."""
    index = day.year * 12 + day.month - 1 - months
    year, month = divmod(index, 12)
    month += 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def version(policy: dict) -> str:
    body = {"formula": FORMULA_VERSION, "policy": {k: str(v) for k, v in sorted(policy.items())}}
    return "credit-limit-policy-" + hashlib.sha256(
        json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def propose(frame: dict, as_of: date, policy: dict, customer_ids: set | None = None) -> dict:
    if policy["min_limit"] > policy["max_limit"]:
        raise PredictiveRefusal("INVALID_ARGUMENT", "BAD_POLICY_VALUE",
                                params={"field": "min_limit", "kind": "min_limit <= max_limit"})
    ctx = decide.Context(frame, as_of)
    exposure = decide.exposure(ctx)
    invoices = ctx.invoices
    due = [inv for inv in invoices if inv["due"] is not None and inv["due"] < as_of]
    late_all = sum(1 for inv in due if models._late_final(inv))
    base = Fraction(late_all + 1, len(due) + 2)
    window = int(policy["sales_window_months"])
    start = months_back(as_of, window) + timedelta(days=1)
    by_customer: dict[str, list[dict]] = {}
    for inv in invoices:
        if inv["customer"]:
            by_customer.setdefault(inv["customer"], []).append(inv)
    customers = models._customers(frame)
    proposals, skipped = [], []
    for customer in sorted(set(by_customer) | set(customers)):
        if customer_ids is not None and customer not in customer_ids:
            continue
        rows = by_customer.get(customer, [])
        if len(rows) < int(policy["min_history_invoices"]):
            skipped.append({"entity_id": customer, "reason_code": "INSUFFICIENT_HISTORY",
                            "invoices": str(len(rows))})
            continue
        item = exposure.get(customer, {"ar": Decimal(0), "orders": Decimal(0), "currencies": set()})
        currencies = {inv["currency"] for inv in rows} | item["currencies"]
        if len(currencies) > 1:
            skipped.append({"entity_id": customer, "reason_code": "MIXED_CURRENCY"})
            continue
        own_due = [inv for inv in rows if inv["due"] is not None and inv["due"] < as_of]
        own_late = sum(1 for inv in own_due if models._late_final(inv))
        p_late = (own_late + 2 * base) / (len(own_due) + 2)
        sales = sum((inv["total"] for inv in rows if start <= inv["issued"] <= as_of), Decimal(0))
        monthly = Fraction(sales) / window
        risk = max(Fraction(0), 1 - p_late / Fraction(policy["max_late_risk"]))
        raw = monthly * Fraction(policy["months_of_sales_cover"]) * risk
        multiple = raw / Fraction(policy["rounding"])
        rounded = (multiple.numerator // multiple.denominator) * Fraction(policy["rounding"])
        proposed = min(Fraction(policy["max_limit"]), max(Fraction(policy["min_limit"]), rounded))
        bound = ("max_limit" if rounded > policy["max_limit"]
                 else "min_limit" if rounded < policy["min_limit"] else None)
        total_exposure = item["ar"] + item["orders"]
        current = to_decimal(customers.get(customer, {}).get("credit_limit"))
        def display(value):
            value=Fraction(value)
            with localcontext() as context:
                context.prec=60
                return Decimal(value.numerator)/Decimal(value.denominator)
        proposals.append({
            "customer_id": customer, "currency": next(iter(currencies)),
            "proposed_limit": display(proposed), "current_limit": current,
            "change": display(proposed-Fraction(current)) if current is not None else None,
            "monthly_sales": display(monthly), "p_late": display(p_late), "risk_factor": display(risk),
            "raw_limit": display(raw), "bound_applied": bound,
            "exact": {"monthly_sales":str(monthly),"p_late":str(p_late),"risk_factor":str(risk),"raw_limit":str(raw),"proposed_limit":str(proposed)},
            "due_invoices": len(own_due), "late_invoices": own_late,
            "open_ar": item["ar"], "open_orders": item["orders"], "exposure": total_exposure,
            "below_exposure": proposed < total_exposure})
    return {"proposals": proposals, "skipped": skipped, "base_late_rate": str(base),
            "sales_window": {"from": start, "to": as_of, "months": window}}
