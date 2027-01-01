# Adapted pure R4 numerical/feature module; canonical upload/Brain owns execution and authority.
"""DE: the decision engine. Facts and model outputs in, ranked and explained actions out.

The rules are data: one row per rule in RULES, thresholds in POLICY, and the named fact,
impact and confidence functions below. Adding a rule is adding a row, not another `if`.
A model rule fires only when its model beat its baseline; a model that refused or lost to
its baseline leaves its rules out and says so in `domains`.

Ranking: severity (from the rule row), then confidence, then impact, then rule id and target,
so the order is total and the same on every run.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import date, timedelta
from decimal import Decimal
from statistics import median
from typing import Any, Callable

from . import predictive_features as models
from .predictive_common import dec, prob, to_date, to_decimal

DOMAINS = ("invoices", "credit", "customers", "leads", "inventory", "delivery", "efficiency",
           "collections")

POLICY: dict[str, Any] = {
    "money_tolerance": Decimal("0.01"),
    "duplicate_window_days": 7,
    "churn_retain_min_p": 0.5,
    "upsell_max_churn_p": 0.2,
    "lead_min_p": 0.3,
    "late_terms_min_p": 0.5,
    "late_limit_min_p": 0.7,
    # a labelled fraud model (mapped table) gives a probability: block above, review between
    "fraud_block_min_p": 0.9,
    "fraud_review_min_p": 0.5,
    "anomaly_review_max_tail": 0.02,
    "delivery_risk_min_p": 0.5,
    "default_lead_time_days": 30,
    # EF1: a department is flagged when its hours per unit rose this much versus the prior
    # window (raw), or when most held-out units booked more than their spec predicts (mix-adjusted).
    "efficiency_trend_min_pct": Decimal("0.15"),
    "efficiency_min_units": 10,
    "efficiency_min_share": 0.6,
    # C2: who to chase first. Open invoices at least this many days past due (0 = due today or
    # earlier counts) are ranked by money at risk; "invoice" or "customer" (one action each).
    "collect_min_days_overdue": 0,
    "collect_group_by": "invoice",
}

RULES: tuple[dict, ...] = (
    {"id": "INV-TOTAL-MISMATCH", "domain": "invoices", "action": "block_invoice", "severity": 100,
     "fact": "invoice_total_mismatch", "impact": "difference"},
    {"id": "INV-LINES-MISMATCH", "domain": "invoices", "action": "block_invoice", "severity": 100,
     "fact": "invoice_lines_mismatch", "impact": "difference"},
    {"id": "CREDIT-OVER-LIMIT", "domain": "credit", "action": "hold_credit", "severity": 95,
     "fact": "credit_over_limit", "impact": "excess"},
    {"id": "INV-DUPLICATE", "domain": "invoices", "action": "review_invoice", "severity": 90,
     "fact": "invoice_duplicate", "impact": "total"},
    {"id": "AR-OVERDUE", "domain": "credit", "action": "collect_overdue", "severity": 85,
     "fact": "invoice_overdue", "impact": "open_amount"},
    {"id": "STOCK-BELOW-REORDER", "domain": "inventory", "action": "reorder_now", "severity": 80,
     "fact": "stock_below_reorder", "impact": "reorder_qty"},
    {"id": "DELIVERY-PAST-PROMISE", "domain": "delivery", "action": "renegotiate_delivery",
     "severity": 75, "fact": "order_past_promise", "impact": "days_late"},
    {"id": "INV-AMOUNT-ANOMALY", "domain": "invoices", "action": "review_invoice", "severity": 70,
     "model": "fraud", "when": (("tail_probability", "<=", "anomaly_review_max_tail"),),
     "impact": "invoice_total", "confidence": "one_minus_tail"},
    {"id": "FRAUD-BLOCK", "domain": "invoices", "action": "block_transaction", "severity": 98,
     "model": "fraud", "when": (("probability", ">=", "fraud_block_min_p"),),
     "impact": "flagged_amount", "confidence": "probability"},
    {"id": "FRAUD-REVIEW", "domain": "invoices", "action": "review_transaction", "severity": 72,
     "model": "fraud", "when": (("probability", ">=", "fraud_review_min_p"),
                                ("probability", "<", "fraud_block_min_p")),
     "impact": "flagged_amount", "confidence": "probability"},
    {"id": "CREDIT-REDUCE-LIMIT", "domain": "credit", "action": "reduce_credit_limit",
     "severity": 62, "model": "late_payment", "when": (("probability", ">=", "late_limit_min_p"),),
     "impact": "expected_late_amount", "confidence": "probability"},
    {"id": "CUST-RETAIN", "domain": "customers", "action": "retain_customer", "severity": 65,
     "model": "churn", "when": (("probability", ">=", "churn_retain_min_p"),),
     "impact": "revenue_at_risk", "confidence": "probability"},
    {"id": "CREDIT-SHORTEN-TERMS", "domain": "credit", "action": "shorten_terms", "severity": 60,
     "model": "late_payment", "when": (("probability", ">=", "late_terms_min_p"),),
     "impact": "expected_late_amount", "confidence": "probability"},
    {"id": "DELIVERY-AT-RISK", "domain": "delivery", "action": "expedite_order", "severity": 58,
     "model": "delivery_time", "when": (("probability", ">=", "delivery_risk_min_p"),),
     "impact": "expected_days_late", "confidence": "probability"},
    {"id": "STOCK-FORECAST-SHORTFALL", "domain": "inventory", "action": "reorder_by_date",
     "severity": 55, "model": "demand", "when": (("shortfall", ">", None),),
     "impact": "shortfall_qty", "confidence": "shortfall_confidence"},
    {"id": "LEAD-PRIORITISE", "domain": "leads", "action": "prioritise_lead", "severity": 50,
     "model": "lead_score", "when": (("probability", ">=", "lead_min_p"),),
     "impact": "expected_pipeline", "confidence": "probability"},
    {"id": "CUST-UPSELL", "domain": "customers", "action": "upsell_customer", "severity": 40,
     "model": "churn", "when": (("probability", "<=", "upsell_max_churn_p"),
                                ("segment_gap", ">", None)),
     "impact": "segment_gap", "confidence": "one_minus_probability"},
    # Efficiency needs time and output per department; the ERP has neither, so this rule asks
    # for the data instead of inventing a ratio from salaries.
    {"id": "DEPT-EFFICIENCY", "domain": "efficiency", "action": "review_department_efficiency",
     "severity": 30, "requires": ("labour_hours_per_task", "output_per_department")},
    # EF1 once booked hours per unit and department are mapped (labour_hours mapping).
    {"id": "DEPT-OVER-EXPECTED", "domain": "efficiency", "action": "review_department_efficiency",
     "severity": 32, "model": "labour_hours",
     "when": (("share_above_expected", ">=", "efficiency_min_share"), ("excess_hours", ">", None)),
     "impact": "excess_hours", "confidence": "share_above_expected"},
    {"id": "DEPT-HOURS-TREND", "domain": "efficiency", "action": "review_department_efficiency",
     "severity": 31, "fact": "department_hours_trend", "impact": "excess_hours"},
    # C2 collection priority: money at risk = open amount x P(still unpaid at the horizon).
    # Without a served collectability model (refused or not better than its baseline) the same
    # invoices are ranked by the exact rule open amount x days overdue, and the result says so.
    {"id": "COLLECT-PRIORITY", "domain": "collections", "action": "collect_now", "severity": 84,
     "model": "collectability",
     "when": (("days_overdue", ">=", "collect_min_days_overdue"), ("open_amount", ">", None)),
     "impact": "expected_recovery_at_risk", "confidence": "probability", "rank_by": "impact",
     "fallback_fact": "invoice_overdue", "fallback_impact": "overdue_weight"},
)

VIEWS = ("customer", "invoice", "invoice_line", "payment", "payment_allocation", "lead",
         "opportunity", "activity", "ticket", "sales_order", "order_line", "shipment", "product",
         "stock", "purchase_order", "employee")

DONE_ORDER = {"shipped", "invoiced", "delivered", "closed", "cancelled"}


def rules_version() -> str:
    body = json.dumps({"rules": RULES, "policy": {k: str(v) for k, v in POLICY.items()}},
                      sort_keys=True, default=str)
    return "de-rules-" + hashlib.sha256(body.encode()).hexdigest()[:12]


# ── facts: exact checks on the rows, confidence 1 ───────────────────────────────────────────

class Context:
    def __init__(self, frame: dict, as_of: date, labour: dict | None = None):
        self.frame = frame
        self.as_of = as_of
        # labour.capacity() output when a labour_hours mapping is confirmed, else None.
        self.labour = labour
        self.invoices = models._invoices(frame, as_of)
        # one settlement rule with the collectability model (models.Settlement): "paid" with no
        # payment date is taken at its word; a payment dated after as_of means still open.
        settlement = models.Settlement(frame, self.invoices, as_of)
        for inv in self.invoices:
            inv["open"] = settlement.open_at(inv, as_of)
        self.shipped = {row["order_id"] for row in frame.get("shipment", [])
                        if to_date(row.get("shipped_at")) and to_date(row["shipped_at"]) <= as_of}


def _invoice_total_mismatch(ctx: Context) -> list[dict]:
    out = []
    for inv in ctx.invoices:
        if inv["subtotal"] is None or inv["tax"] is None:
            continue
        gap = inv["subtotal"] + inv["tax"] - inv["total"]
        if abs(gap) > POLICY["money_tolerance"]:
            out.append({"kind": "invoice", "id": inv["id"], "difference": abs(gap),
                        "currency": inv["currency"],
                        "explain": [{"code": "TOTAL_NE_SUBTOTAL_PLUS_TAX",
                                     "params": {"subtotal": dec(inv["subtotal"]), "tax": dec(inv["tax"]),
                                                "total": dec(inv["total"])}}]})
    return out


def _invoice_lines_mismatch(ctx: Context) -> list[dict]:
    lines: dict[str, list[dict]] = {}
    for row in ctx.frame.get("invoice_line", []):
        lines.setdefault(row.get("invoice_id"), []).append(row)
    out = []
    for inv in ctx.invoices:
        own = lines.get(inv["id"])
        if not own or inv["subtotal"] is None:
            continue
        line_sum = sum((to_decimal(row.get("line_total")) or Decimal(0)) for row in own)
        bad_lines = [row["id"] for row in own
                     if row.get("qty") is not None and to_decimal(row.get("unit_price")) is not None
                     and to_decimal(row.get("line_total")) is not None
                     and abs(Decimal(row["qty"]) * to_decimal(row["unit_price"])
                             - to_decimal(row["line_total"])) > POLICY["money_tolerance"]]
        gap = abs(line_sum - inv["subtotal"])
        if gap > POLICY["money_tolerance"] or bad_lines:
            out.append({"kind": "invoice", "id": inv["id"], "difference": gap,
                        "currency": inv["currency"],
                        "explain": [{"code": "LINES_NE_SUBTOTAL",
                                     "params": {"lines_total": dec(line_sum),
                                                "subtotal": dec(inv["subtotal"]),
                                                "bad_lines": sorted(bad_lines)}}]})
    return out


def duplicates(docs: list[dict], window: int, party_key: str, number_scope: str = "global",
               normalise_number: bool = False) -> list[dict]:
    """Documents (ordered by issue date, then id) that repeat an earlier one: the same number
    (in the whole set, or per party for numbers the party assigns, like supplier bill numbers),
    or the same party, total and currency within `window` days. Each repeat names the earliest
    earlier match. One rule for invoices (B: INV-DUPLICATE) and supplier bills (C17)."""
    out, seen_numbers = [], {}
    for position, doc in enumerate(docs):
        twin = next((other for other in docs[:position]
                     if other[party_key] == doc[party_key] and other["total"] == doc["total"]
                     and other["currency"] == doc["currency"]
                     and 0 <= (doc["issued"] - other["issued"]).days <= window), None)
        number = doc["number"]
        if number and normalise_number:
            number = "".join(ch for ch in str(number).upper() if ch.isalnum()).lstrip("0") or "0"
        key = None
        if number:
            key = number if number_scope == "global" else (doc[party_key], number)
        number_twin = seen_numbers.get(key) if key is not None else None
        if key is not None:
            seen_numbers.setdefault(key, doc["id"])
        if twin or number_twin:
            out.append({"doc": doc, "number_twin": number_twin, "twin": twin})
    return out


def _invoice_duplicate(ctx: Context) -> list[dict]:
    window = POLICY["duplicate_window_days"]
    return [{"kind": "invoice", "id": hit["doc"]["id"], "total": hit["doc"]["total"],
             "currency": hit["doc"]["currency"],
             "explain": [{"code": "SAME_NUMBER" if hit["number_twin"] else "SAME_AMOUNT_SAME_CUSTOMER",
                          "params": {"other_invoice": hit["number_twin"] or hit["twin"]["id"],
                                     "window_days": str(window)}}]}
            for hit in duplicates(ctx.invoices, window, "customer")]


def _invoice_overdue(ctx: Context) -> list[dict]:
    out = []
    for inv in ctx.invoices:
        if inv["open"] > 0 and inv["due"] is not None and inv["due"] < ctx.as_of:
            days = (ctx.as_of - inv["due"]).days
            out.append({"kind": "invoice", "id": inv["id"], "open_amount": inv["open"],
                        "currency": inv["currency"], "customer_id": inv["customer"],
                        "days_overdue": days, "overdue_weight": inv["open"] * days,
                        "explain": [{"code": "PAST_DUE",
                                     "params": {"due_at": inv["due"].isoformat(),
                                                "days_overdue": str((ctx.as_of - inv["due"]).days),
                                                "open_amount": dec(inv["open"])}}]})
    return out


def exposure(ctx: Context) -> dict[str, dict]:
    """Open AR plus open (not invoiced) sales orders per customer, with their currencies: the
    credit exposure CREDIT-OVER-LIMIT and the C12 credit limit proposal both use."""
    exposure: dict[str, dict] = {}
    for inv in ctx.invoices:
        if inv["open"] > 0:
            item = exposure.setdefault(inv["customer"], {"ar": Decimal(0), "orders": Decimal(0),
                                                         "currencies": set()})
            item["ar"] += inv["open"]
            item["currencies"].add(inv["currency"])
    invoiced_orders = {"invoiced", "cancelled", "closed"}
    for row in ctx.frame.get("sales_order", []):
        ordered = to_date(row.get("ordered_at"))
        if ordered and ordered <= ctx.as_of and row.get("status") not in invoiced_orders:
            item = exposure.setdefault(row.get("customer_id"), {"ar": Decimal(0),
                                                                "orders": Decimal(0),
                                                                "currencies": set()})
            item["orders"] += to_decimal(row.get("total")) or Decimal(0)
            item["currencies"].add(row.get("currency"))
    return exposure


def _credit_over_limit(ctx: Context) -> list[dict]:
    exposure_ = exposure(ctx)
    out = []
    for customer in ctx.frame.get("customer", []):
        item = exposure_.get(customer["id"])
        limit = to_decimal(customer.get("credit_limit"))
        if not item or limit is None or len(item["currencies"]) != 1:
            continue                       # mixed currencies cannot be compared to one limit
        total = item["ar"] + item["orders"]
        if total > limit:
            out.append({"kind": "customer", "id": customer["id"], "excess": total - limit,
                        "currency": next(iter(item["currencies"])),
                        "explain": [{"code": "EXPOSURE_OVER_LIMIT",
                                     "params": {"open_ar": dec(item["ar"]),
                                                "open_orders": dec(item["orders"]),
                                                "credit_limit": dec(limit)}}]})
    return out


def _stock_below_reorder(ctx: Context) -> list[dict]:
    out = []
    for row in ctx.frame.get("stock", []):
        available = int(row.get("qty_on_hand") or 0) - int(row.get("qty_reserved") or 0)
        point = int(row.get("reorder_point") or 0)
        if point > 0 and available < point:
            out.append({"kind": "stock", "id": row["id"], "reorder_qty": Decimal(point - available),
                        "explain": [{"code": "AVAILABLE_BELOW_REORDER_POINT",
                                     "params": {"product_id": row.get("product_id"),
                                                "warehouse": row.get("warehouse"),
                                                "available": str(available),
                                                "reorder_point": str(point)}}]})
    return out


def _order_past_promise(ctx: Context) -> list[dict]:
    out = []
    for row in ctx.frame.get("sales_order", []):
        promised = to_date(row.get("promised_at"))
        ordered = to_date(row.get("ordered_at"))
        if (promised and ordered and ordered <= ctx.as_of and promised < ctx.as_of
                and row["id"] not in ctx.shipped and row.get("status") not in DONE_ORDER):
            late = (ctx.as_of - promised).days
            out.append({"kind": "sales_order", "id": row["id"], "days_late": Decimal(late),
                        "explain": [{"code": "UNSHIPPED_PAST_PROMISE",
                                     "params": {"promised_at": promised.isoformat(),
                                                "days_late": str(late)}}]})
    return out


def _department_hours_trend(ctx: Context) -> list[dict]:
    out = []
    if not ctx.labour:
        return out
    minimum = POLICY["efficiency_min_units"]
    for dept, stats in sorted(ctx.labour["departments"].items()):
        recent, prior = stats["recent"], stats["prior"]
        # both windows need enough units that actually booked here: a department that books on
        # a handful of units swings on one job and says nothing about efficiency
        if recent["booking_units"] < minimum or prior["booking_units"] < minimum \
                or not prior["per_unit"]:
            continue
        change = Decimal(str(recent["per_unit"])) / Decimal(str(prior["per_unit"])) - 1
        if change < POLICY["efficiency_trend_min_pct"]:
            continue
        excess = (Decimal(str(recent["per_unit"])) - Decimal(str(prior["per_unit"]))) * recent["units"]
        out.append({"kind": "department", "id": dept, "excess_hours": excess,
                    "explain": [{"code": "HOURS_PER_UNIT_UP",
                                 "params": {"recent_hours_per_unit": dec(recent["per_unit"]),
                                            "prior_hours_per_unit": dec(prior["per_unit"]),
                                            "change_pct": dec(change * 100, 2),
                                            "recent_units": str(recent["units"]),
                                            "prior_units": str(prior["units"]),
                                            "recent_from": ctx.labour["recent_from"],
                                            "recent_to": ctx.labour["recent_to"]}}]})
    return out


FACTS: dict[str, Callable[[Context], list[dict]]] = {
    "department_hours_trend": _department_hours_trend,
    "invoice_total_mismatch": _invoice_total_mismatch,
    "invoice_lines_mismatch": _invoice_lines_mismatch,
    "invoice_duplicate": _invoice_duplicate,
    "invoice_overdue": _invoice_overdue,
    "credit_over_limit": _credit_over_limit,
    "stock_below_reorder": _stock_below_reorder,
    "order_past_promise": _order_past_promise,
}

#: impact name -> (field on the candidate, unit). "currency" means the candidate's currency.
IMPACTS: dict[str, tuple[str, str]] = {
    "difference": ("difference", "currency"), "excess": ("excess", "currency"),
    "total": ("total", "currency"), "open_amount": ("open_amount", "currency"),
    "reorder_qty": ("reorder_qty", "units"), "days_late": ("days_late", "days"),
    "invoice_total": ("total", "currency"), "revenue_at_risk": ("revenue_at_risk", "currency"),
    "expected_late_amount": ("expected_late_amount", "currency"),
    "expected_days_late": ("expected_days_late", "days"),
    "shortfall_qty": ("shortfall", "units"), "expected_pipeline": ("expected_pipeline", "money"),
    "segment_gap": ("segment_gap", "currency"),
    "excess_hours": ("excess_hours", "hours"),
    "flagged_amount": ("flagged_amount", "currency"),
    "expected_recovery_at_risk": ("expected_recovery_at_risk", "currency"),
    "overdue_weight": ("overdue_weight", "currency_days"),
}

CONFIDENCE: dict[str, Callable[[dict], float]] = {
    "probability": lambda c: c["probability"],
    "one_minus_probability": lambda c: 1.0 - c["probability"],
    "one_minus_tail": lambda c: 1.0 - c["tail_probability"],
    "shortfall_confidence": lambda c: c["shortfall_confidence"],
    "share_above_expected": lambda c: c["share_above_expected"],
}

OPERATORS = {">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b,
             "<": lambda a, b: a < b}


# ── model outputs as candidates ─────────────────────────────────────────────────────────────

def _f(value: Any) -> float:
    return float(value) if value is not None else math.nan


#: what a labelled-table row is, for the expected-count impact of a mapped model
TABULAR_KIND = {"churn": ("customer", "customers"), "lead_score": ("lead", "leads"),
                "late_payment": ("account", "accounts"), "fraud": ("transaction", "transactions")}


def _tabular_candidates(name: str, result: dict) -> list[dict]:
    """A mapped table has no money column the rules can trust, so the impact is the expected
    number of events (sum of probabilities): one row at p = 0.8 is 0.8 expected churners."""
    if name not in TABULAR_KIND:
        return []
    kind, unit = TABULAR_KIND[name]
    out = []
    for pred in result.get("predictions", []):
        if pred.get("probability") is None:
            continue
        p = _f(pred["probability"])
        out.append({"kind": kind, "id": pred["entity_id"], "probability": p,
                    "tail_probability": None, "segment_gap": None,
                    "_impact": (Decimal(str(p)), f"expected_{unit}"),
                    "explain": pred["explanation"]})
    return out


def model_candidates(name: str, result: dict, ctx: Context) -> list[dict]:
    """Turn one predict() result into rule candidates with the fields the rules read."""
    out = []
    preds = result.get("predictions", [])
    if (result.get("source") or {}).get("mode") == "tabular":
        return _tabular_candidates(name, result)
    if name == "churn":
        by_segment: dict[str, list[Decimal]] = {}
        for pred in preds:
            ctxv = pred.get("context", {})
            by_segment.setdefault(ctxv.get("segment"), []).append(Decimal(ctxv.get("revenue_365", "0")))
        for pred in preds:
            ctxv = pred["context"]
            revenue = Decimal(ctxv["revenue_365"])
            p = _f(pred["probability"])
            gap = max(Decimal(median(by_segment[ctxv["segment"]])) - revenue, Decimal(0))
            out.append({"kind": "customer", "id": pred["entity_id"], "probability": p,
                        "revenue_at_risk": revenue * Decimal(str(p)),
                        "segment_gap": gap, "currency": ctxv.get("currency"),
                        "explain": pred["explanation"]})
    elif name == "lead_score":
        for pred in preds:
            p = _f(pred["probability"])
            amount = Decimal(pred["context"]["open_opportunity"])
            out.append({"kind": "lead", "id": pred["entity_id"], "probability": p,
                        "expected_pipeline": amount * Decimal(str(p)), "explain": pred["explanation"]})
    elif name == "late_payment":
        for pred in preds:
            p = _f(pred["probability"])
            total = Decimal(pred["context"]["total"])
            out.append({"kind": "invoice", "id": pred["entity_id"], "probability": p,
                        "expected_late_amount": total * Decimal(str(p)),
                        "currency": pred["context"]["currency"], "explain": pred["explanation"]})
    elif name == "fraud":
        for pred in preds:
            out.append({"kind": "invoice", "id": pred["entity_id"], "probability": None,
                        "tail_probability": _f(pred["tail_probability"]),
                        "total": Decimal(pred["context"]["total"]),
                        "currency": pred["context"]["currency"], "explain": pred["explanation"]})
    elif name == "delivery_time":
        for pred in preds:
            if pred.get("probability") is None:
                continue
            out.append({"kind": "sales_order", "id": pred["entity_id"],
                        "probability": _f(pred["probability"]),
                        "expected_days_late": max(Decimal(pred["context"]["expected_days_late"]),
                                                  Decimal(0)),
                        "explain": pred["explanation"]})
    elif name == "demand":
        stock = {key: value for key, value in models.inventory(ctx.frame).items()}
        totals: dict[str, dict] = {}
        for pred in preds:
            item = totals.setdefault(pred["entity_id"], {"p10": Decimal(0), "p50": Decimal(0),
                                                         "months": []})
            item["p10"] += Decimal(pred["interval"]["p10"]) if pred.get("interval") else Decimal(pred["value"])
            item["p50"] += Decimal(pred["interval"]["p50"]) if pred.get("interval") else Decimal(pred["value"])
            item["months"].append((pred.get("period"), item["p50"]))
        for product, item in sorted(totals.items()):
            have = stock.get(product)
            if not have:
                continue
            room = Decimal(have["on_hand"] - have["reserved"] - have["reorder_point"])
            shortfall = item["p50"] - room
            # timing: the first forecast month whose cumulative P50 eats the room above the
            # reorder point, minus the supplier lead time, is the latest day to order
            short_month = next((period for period, cumulative in item["months"]
                                if period and cumulative > room), None)
            order_by = None
            if short_month:
                first_day = date(int(short_month[:4]), int(short_month[5:7]), 1)
                order_by = max(first_day - timedelta(days=lead_days(ctx.frame)), ctx.as_of)
            out.append({"kind": "product", "id": product, "shortfall": max(shortfall, Decimal(0)),
                        # P10 demand already breaks the reorder point -> at least 90 % sure.
                        "shortfall_confidence": 0.9 if item["p10"] > room else 0.5,
                        "explain": [{"code": "FORECAST_OVER_LEAD_TIME",
                                     "params": {"demand_p50": dec(item["p50"]),
                                                "demand_p10": dec(item["p10"]),
                                                "available_above_reorder_point": dec(room),
                                                "short_from_month": short_month,
                                                "order_by": order_by.isoformat() if order_by else None,
                                                "reorder_qty": dec(max(shortfall, Decimal(0)))}}]})
    elif name == "collectability":
        for pred in preds:
            ctxv = pred["context"]
            p = _f(pred["probability"])
            amount = Decimal(ctxv["open_amount"])
            out.append({"kind": "invoice", "id": pred["entity_id"], "probability": p,
                        "open_amount": amount, "days_overdue": int(ctxv["days_overdue"]),
                        "customer_id": ctxv["customer_id"], "currency": ctxv["currency"],
                        "expected_recovery_at_risk": amount * Decimal(pred["probability"]),
                        "explain": [{"code": "MONEY_AT_RISK",
                                     "params": {"open_amount": dec(amount),
                                                "p_uncollected": pred["probability"],
                                                "days_overdue": ctxv["days_overdue"],
                                                "ageing_bucket": ctxv["ageing_bucket"],
                                                "horizon_days": result.get("horizon")}}]
                        + pred["explanation"]})
    elif name == "labour_hours":
        for dept, held in sorted((result.get("held_out") or {}).items()):
            if dept == "TOTAL" or held.get("n", "0") == "0" or not held.get("beats_baseline"):
                continue
            out.append({"kind": "department", "id": dept,
                        "share_above_expected": _f(held["share_above_expected"]),
                        "excess_hours": Decimal(held["excess_hours"]),
                        "explain": [{"code": "HOURS_ABOVE_SPEC_EXPECTATION",
                                     "params": {k: held[k] for k in ("n", "actual_hours",
                                                                     "expected_hours", "from", "to")}}]})
    return out


def lead_days(frame: dict) -> int:
    days = [(to_date(row["promised_at"]) - to_date(row["ordered_at"])).days
            for row in frame.get("purchase_order", [])
            if to_date(row.get("promised_at")) and to_date(row.get("ordered_at"))]
    return int(median(days)) if days else POLICY["default_lead_time_days"]


def lead_time_months(frame: dict) -> int:
    days = [(to_date(row["promised_at"]) - to_date(row["ordered_at"])).days
            for row in frame.get("purchase_order", [])
            if to_date(row.get("promised_at")) and to_date(row.get("ordered_at"))]
    typical = median(days) if days else POLICY["default_lead_time_days"]
    return max(1, min(12, math.ceil(typical / 30)))


def _group_by_customer(candidates: list[dict], field: str, confidence_of) -> list[dict]:
    """One collection action per customer: summed impact, the invoices in the explanation."""
    groups: dict[tuple, list[dict]] = {}
    for c in candidates:
        groups.setdefault((str(c.get("customer_id")), c.get("currency")), []).append(c)
    out = []
    for (customer, currency), items in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        total = sum((Decimal(str(c[field])) for c in items), Decimal(0))
        weight = sum((Decimal(str(c["open_amount"])) for c in items), Decimal(0))
        conf = (float(sum(Decimal(str(confidence_of(c))) * Decimal(str(c["open_amount"]))
                          for c in items) / weight) if weight > 0 else 1.0)
        out.append({"kind": "customer", "id": customer, "currency": currency, field: total,
                    "days_overdue": max(c.get("days_overdue", 0) for c in items),
                    "_confidence": conf,
                    "explain": [{"code": "CUSTOMER_INVOICES",
                                 "params": {"invoices": sorted(str(c["id"]) for c in items),
                                            "open_amount": dec(weight)}}]})
    return out


#: B3: what a reorder recommendation needs and the ERP may not have.
STOCK_NEED = "stock_on_hand per product per month"


def evaluate(ctx: Context, domains: tuple[str, ...], model_results: dict[str, dict]) -> tuple[list[dict], dict]:
    actions, report = [], {name: {"status": "ok", "skipped_rules": []} for name in domains}
    no_stock = "inventory" in domains and not ctx.frame.get("stock")
    if no_stock:
        # B3: without stock on hand there is no honest reorder quantity; refuse and name the data
        report["inventory"].update(status="refused", reason_code="DATA_MISSING",
                                   params={"needs": [STOCK_NEED], "need": STOCK_NEED},
                                   counts={"stock_rows": "0"})
    for rule in RULES:
        if rule["domain"] not in domains:
            continue
        if no_stock and rule["domain"] == "inventory":
            continue                         # no reorder rule runs without stock data
        note = report[rule["domain"]]
        if "requires" in rule:
            if rule["domain"] == "efficiency" and ctx.labour:
                continue                     # the mapped hours supply what this rule asked for
            note.update(status="refused", reason_code="DATA_MISSING",
                        params={"needs": list(rule["requires"])},
                        counts={"employees": str(len(ctx.frame.get("employee", []))),
                                "departments": str(len({row.get("department") for row in
                                                        ctx.frame.get("employee", [])}))})
            continue
        if "fact" in rule:
            candidates, source = FACTS[rule["fact"]](ctx), {"kind": "rule", "id": rule["id"],
                                                             "version": rules_version()}
            confidence_of = lambda c: 1.0
        else:
            result = model_results.get(rule["model"]) or {}
            reason = None
            if result.get("status") != "ok":
                reason = {"rule": rule["id"], "reason_code": "MODEL_REFUSED",
                          "model_reason_code": (result.get("refusal") or {}).get("reason_code")}
            elif result.get("fallback_used"):
                reason = {"rule": rule["id"], "reason_code": "MODEL_NOT_BETTER_THAN_BASELINE"}
            if reason is not None and "fallback_fact" not in rule:
                note["skipped_rules"].append(reason)
                continue
            if reason is not None:
                # the exact rule ranks the same targets; the report says the model was not used
                note.update(fallback_used=True, fallback={"code": "COLLECT_RANK_RULE_ONLY",
                                                          "params": reason})
                candidates = FACTS[rule["fallback_fact"]](ctx)
                key = POLICY["collect_min_days_overdue"]
                candidates = [c for c in candidates if c["days_overdue"] >= key]
                for c in candidates:
                    c["explain"] = c["explain"] + [{"code": "COLLECT_RANK_RULE_ONLY",
                                                    "params": {"rank_by": rule["fallback_impact"]}}]
                source = {"kind": "rule", "id": rule["id"], "version": rules_version(),
                          "fallback_for_model": rule["model"]}
                confidence_of = lambda c: 1.0
                impact_name = rule["fallback_impact"]
            else:
                candidates = model_candidates(rule["model"], result, ctx)
                source = {"kind": "model", "id": rule["model"],
                          "version": result.get("model_version"), "rule": rule["id"]}
                confidence_of = CONFIDENCE[rule["confidence"]]
                for field, op, key in rule["when"]:
                    threshold = POLICY[key] if key else 0
                    candidates = [c for c in candidates if not math.isnan(_f(c[field]))
                                  and OPERATORS[op](_f(c[field]), threshold)]
                impact_name = rule["impact"]
        if "fact" in rule:
            impact_name = rule["impact"]
        field, unit = IMPACTS[impact_name]
        if rule.get("rank_by") and POLICY.get("collect_group_by") == "customer":
            candidates = _group_by_customer(candidates, field, confidence_of)
            confidence_of = lambda c: c["_confidence"]
        for candidate in candidates:
            if "_impact" in candidate:
                value, unit_here = candidate["_impact"]
            else:
                value, unit_here = candidate[field], (candidate.get("currency") or unit
                                                      if unit == "currency" else
                                                      f"{candidate.get('currency')}_x_days"
                                                      if unit == "currency_days" else unit)
            action = {"action": rule["action"], "domain": rule["domain"],
                      "target": {"kind": candidate["kind"], "id": candidate["id"]},
                      "expected_impact": {"value": dec(value, 2) if "_impact" not in candidate
                                          else dec(value, 4), "unit": unit_here},
                      "confidence": prob(confidence_of(candidate)),
                      "source": source, "severity": str(rule["severity"]),
                      "explanation": candidate["explain"]}
            if rule.get("rank_by"):
                # money at risk orders this rule's actions, not confidence (ties: later debt, id)
                action["_rank"] = (Decimal(str(value)), candidate.get("days_overdue", 0))
            actions.append(action)
    actions.sort(key=lambda a: (-int(a["severity"]),
                                0.0 if "_rank" in a else -float(a["confidence"]),
                                -(a["_rank"][0] if "_rank" in a else Decimal(a["expected_impact"]["value"])),
                                -(a["_rank"][1] if "_rank" in a else 0),
                                a["source"].get("rule", a["source"]["id"]), a["target"]["id"]))
    for action in actions:
        action.pop("_rank", None)
    return actions, report
