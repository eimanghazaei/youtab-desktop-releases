# Adapted pure R4 numerical/feature module; canonical upload/Brain owns execution and authority.
"""How each model turns ERP rows into labelled examples and live rows, as of a date.

Nothing after `as_of` is visible: a payment dated later counts as unpaid, a shipment dated
later has not happened. Each example is built only from what was known at its own time key,
so the time-ordered split in learn.py is a real out-of-time test, not a leak.
"""
from __future__ import annotations

import bisect
import math
from datetime import date, timedelta
from decimal import Context, Decimal, localcontext
from statistics import median
from typing import Any

from .predictive_common import last_complete_month, month_index, month_label, month_start, to_date, to_decimal

CHURN_WINDOW_DAYS = 90      # "churned" = no invoice in the next 90 days
LOOKBACK_DAYS = 180
ACTIVE_DAYS = 365           # a customer with no invoice for a year is already gone, not churning
PURCHASE_WINDOW_DAYS = 90
#: C8: purchase windows a caller may ask for (days after the last contact); 90 is the default
#: and the original window, so a 90-day model keeps its earlier version.
PURCHASE_WINDOWS = (30, 60, 90)
#: windows only honest when the data says WHEN a lead converted (a start and a conversion
#: timestamp); without that signal the label of a short window would really be a longer or an
#: undefined one, so 30 and 60 refuse NO_TIME_TO_CONVERSION and 90 keeps its earlier behaviour
TTC_WINDOWS = (30, 60)
WINDOWS_WITHOUT_TTC = (90,)
DEMAND_LAGS = 6
OPEN_STAGES_EXCLUDED = {"won", "lost", "closed", "closed_won", "closed_lost"}

#: What each model reads, its task, unit and minimum counts. capabilities() publishes it.
SPECS: dict[str, dict[str, Any]] = {
    "churn": {"task": "classification", "entity": "customer", "unit": "probability",
              "views": ("customer", "invoice", "ticket"),
              "minimums": {"labelled": 200, "train_positive": 20, "train_negative": 20,
                           "calibration_positive": 5, "calibration_negative": 5,
                           "test_positive": 5, "test_negative": 5},
              "horizon": {"unit": "days", "fixed": CHURN_WINDOW_DAYS}},
    "lead_score": {"task": "classification", "entity": "lead", "unit": "probability",
                   "views": ("lead", "customer", "invoice", "sales_order", "opportunity",
                             "activity"),
                   "minimums": {"labelled": 150, "train_positive": 15, "train_negative": 15,
                                "calibration_positive": 5, "calibration_negative": 5,
                                "test_positive": 5, "test_negative": 5},
                   "horizon": {"unit": "days", "default": PURCHASE_WINDOW_DAYS,
                               "allowed": list(PURCHASE_WINDOWS),
                               "requires": {str(w): "time_to_conversion" for w in TTC_WINDOWS},
                               "allowed_without_ttc": list(WINDOWS_WITHOUT_TTC)}},
    "demand": {"task": "regression", "entity": "product", "unit": "units_per_month",
               "views": ("sales_order", "order_line", "product", "stock"),
               "minimums": {"months": 18, "labelled": 60, "calibration": 10, "test": 10},
               "horizon": {"unit": "months", "default": 1, "max": 12}},
    "fraud": {"task": "anomaly", "entity": "invoice", "unit": "robust_z",
              "views": ("invoice",),
              "minimums": {"invoices": 100, "scored": 50}},
    "late_payment": {"task": "classification", "entity": "invoice", "unit": "probability",
                     "views": ("invoice", "customer"),
                     "minimums": {"labelled": 150, "train_positive": 15, "train_negative": 15,
                                  "calibration_positive": 5, "calibration_negative": 5,
                                  "test_positive": 5, "test_negative": 5}},
    "delivery_time": {"task": "regression", "entity": "sales_order", "unit": "days",
                      "views": ("sales_order", "order_line", "shipment", "customer"),
                      "minimums": {"labelled": 100, "calibration": 15, "test": 15}},
}


def _seen(value: Any, as_of: date) -> date | None:
    day = to_date(value)
    return day if day is not None and day <= as_of else None


def _invoices(frame: dict, as_of: date) -> list[dict]:
    out = []
    for row in frame.get("invoice", []):
        issued = _seen(row.get("issued_at"), as_of)
        total = to_decimal(row.get("total"))
        if issued is None or total is None:
            continue
        out.append({"id": row["id"], "customer": row.get("customer_id"), "issued": issued,
                    "due": to_date(row.get("due_at")), "paid": _seen(row.get("paid_at"), as_of),
                    "total": total, "subtotal": to_decimal(row.get("subtotal")),
                    "tax": to_decimal(row.get("tax")), "currency": row.get("currency"),
                    "number": row.get("number")})
    return sorted(out, key=lambda inv: (inv["issued"], inv["id"]))


def _mono(rows: list[dict]) -> bool:
    return len({row.get("currency") for row in rows}) <= 1


def _customers(frame: dict) -> dict[str, dict]:
    return {row["id"]: row for row in frame.get("customer", [])}


def _segment(customer: dict | None) -> str:
    return str((customer or {}).get("segment") or "unknown")


def _log(value: Any) -> float:
    # These floats enter the training-row identity. System libm log1p can
    # differ by one ULP on Windows and Linux. Round once to binary64 after
    # Decimal's correctly rounded natural log, independent of caller context.
    amount = Decimal(str(value))
    if amount <= 0:
        return 0.0
    if amount < Decimal("1e-35"):
        return float(amount)
    with localcontext(Context(prec=64)):
        return float((Decimal(1) + amount).ln())


def _result(labelled, live, features, counts, dropped=()) -> dict:
    return {"labelled": labelled, "live": live, "features": features, "counts": counts,
            "dropped": list(dropped)}


# ── B1 churn ────────────────────────────────────────────────────────────────────────────────

def churn(frame: dict, as_of: date) -> dict:
    invoices = _invoices(frame, as_of)
    customers = _customers(frame)
    by_customer: dict[str, list[dict]] = {}
    for inv in invoices:
        by_customer.setdefault(inv["customer"], []).append(inv)
    tickets: dict[str, list[date]] = {}
    for row in frame.get("ticket", []):
        opened = _seen(row.get("opened_at"), as_of)
        if opened:
            tickets.setdefault(row.get("customer_id"), []).append(opened)
    mono = _mono(invoices)
    features = ["recency_days", "invoices_180", "tenure_days", "tickets_180", "segment"]
    dropped = []
    if mono:
        features.insert(2, "revenue_180_log")
    else:
        dropped.append({"feature": "revenue_180_log", "reason_code": "MIXED_CURRENCY"})

    def snapshot(customer_id: str, at: date) -> dict | None:
        history = [inv for inv in by_customer.get(customer_id, []) if inv["issued"] <= at]
        if not history or (at - history[-1]["issued"]).days > ACTIVE_DAYS:
            return None
        created = to_date(customers.get(customer_id, {}).get("created_at")) or history[0]["issued"]
        recent = [inv for inv in history if (at - inv["issued"]).days < LOOKBACK_DAYS]
        row = {"recency_days": (at - history[-1]["issued"]).days,
               "invoices_180": len(recent),
               "tenure_days": max((at - created).days, 0),
               "tickets_180": sum(1 for day in tickets.get(customer_id, [])
                                  if 0 <= (at - day).days < LOOKBACK_DAYS),
               "segment": _segment(customers.get(customer_id))}
        if mono:
            row["revenue_180_log"] = _log(sum(inv["total"] for inv in recent))
        return row

    labelled = []
    if invoices:
        first = month_index(invoices[0]["issued"]) + 6
        last = month_index(as_of - timedelta(days=CHURN_WINDOW_DAYS))
        for index in range(first, last + 1):
            at = date(index // 12, index % 12 + 1, 1)
            horizon = at + timedelta(days=CHURN_WINDOW_DAYS)
            for customer_id in sorted(by_customer):
                row = snapshot(customer_id, at)
                if row is None:
                    continue
                bought = any(at < inv["issued"] <= horizon for inv in by_customer[customer_id])
                labelled.append(dict(row, _t=at, _id=f"{customer_id}@{at}", _entity=customer_id,
                                     y=0.0 if bought else 1.0))
    live = []
    for customer_id in sorted(by_customer):
        row = snapshot(customer_id, as_of)
        if row is not None:
            live.append(dict(row, _id=customer_id, _entity=customer_id,
                             _revenue_365=str(sum(inv["total"] for inv in by_customer[customer_id]
                                                  if (as_of - inv["issued"]).days < ACTIVE_DAYS)),
                             _currency=by_customer[customer_id][-1]["currency"]))
    counts = {"customers": len(customers), "invoices": len(invoices),
              "labelled": len(labelled), "live": len(live)}
    return _result(labelled, live, features, counts, dropped)


# ── B2 lead scoring / purchase probability ──────────────────────────────────────────────────

def lead_score(frame: dict, as_of: date, horizon: int | None = None) -> dict:
    window = int(horizon or PURCHASE_WINDOW_DAYS)
    customers = _customers(frame)
    invoices = _invoices(frame, as_of)
    buys: dict[str, list[date]] = {}
    for inv in invoices:
        buys.setdefault(inv["customer"], []).append(inv["issued"])
    for row in frame.get("sales_order", []):
        ordered = _seen(row.get("ordered_at"), as_of)
        if ordered and row.get("status") != "cancelled":
            buys.setdefault(row.get("customer_id"), []).append(ordered)
    opportunities: dict[str, list[dict]] = {}
    for row in frame.get("opportunity", []):
        opportunities.setdefault(row.get("customer_id"), []).append(row)
    activities: dict[str, list[date]] = {}
    for row in frame.get("activity", []):
        completed = _seen(row.get("completed_at"), as_of)
        if completed and row.get("done"):
            activities.setdefault(row.get("customer_id"), []).append(completed)
    features = ["source", "qualified", "prior_purchases_365", "open_opportunity_log",
                "activities_90", "customer_age_days"]
    labelled, live, unobservable = [], [], 0
    for lead in sorted(frame.get("lead", []), key=lambda row: row["id"]):
        at = _seen(lead.get("last_contacted_at"), as_of)
        customer_id = lead.get("customer_id")
        if at is None:
            continue
        if not customer_id:
            unobservable += 1               # a purchase can only be seen through a customer
            continue
        created = to_date(customers.get(customer_id, {}).get("created_at"))
        open_amount = sum((to_decimal(opp.get("amount")) or 0)
                          for opp in opportunities.get(customer_id, [])
                          if str(opp.get("stage") or "").lower() not in OPEN_STAGES_EXCLUDED
                          and (to_date(opp.get("expected_close_at")) or at) >= at
                          and _seen(opp.get("observed_at"), at) is not None)
        row = {"source": str(lead.get("source") or "unknown"),
               "qualified": 1.0 if lead.get("qualified") else 0.0,
               "prior_purchases_365": sum(1 for day in buys.get(customer_id, [])
                                          if 0 <= (at - day).days < 365 and day <= at),
               "open_opportunity_log": _log(open_amount),
               "activities_90": sum(1 for day in activities.get(customer_id, [])
                                    if 0 <= (at - day).days < 90),
               "customer_age_days": max((at - created).days, 0) if created else 0}
        horizon_end = at + timedelta(days=window)
        if horizon_end <= as_of:
            bought = any(at < day <= horizon_end for day in buys.get(customer_id, []))
            labelled.append(dict(row, _t=at, _id=lead["id"], _entity=lead["id"],
                                 y=1.0 if bought else 0.0))
        else:
            live.append(dict(row, _id=lead["id"], _entity=lead["id"],
                             _open_opportunity=str(open_amount)))
    counts = {"leads": len(frame.get("lead", [])), "labelled": len(labelled), "live": len(live),
              "unobservable": unobservable}
    # time-to-conversion signal: a contacted lead whose customer has a dated purchase (start =
    # last_contacted_at, conversion = invoice issued_at / sales_order ordered_at)
    ttc = any(buys.get(lead.get("customer_id")) for lead in frame.get("lead", [])
              if lead.get("customer_id") and _seen(lead.get("last_contacted_at"), as_of))
    return dict(_result(labelled, live, features, counts), horizon=window, time_to_conversion=ttc)


# ── B3 demand ───────────────────────────────────────────────────────────────────────────────

#: the gradient-boosted candidate's inputs (the linear one keeps lag1-3 + mean6)
DEMAND_GBM_FEATURES = ["lag1", "lag2", "lag3", "mean6", "lag12", "d1", "d7", "d14", "d28",
                       "rate7", "rate28", "mean_all", "month", "days", "weekend_days"]
TAIL_DAYS = 28


def demand_series(frame: dict, as_of: date, daily: dict | None = None
                  ) -> tuple[dict[str, dict[int, float]], int, int]:
    """Monthly quantity per product, zero-filled, up to the last complete month. With `daily`,
    also fills {product: {day ordinal: qty}} for the day-level lags."""
    orders = {}
    for row in frame.get("sales_order", []):
        ordered = _seen(row.get("ordered_at"), as_of)
        if ordered and row.get("status") != "cancelled":
            orders[row["id"]] = ordered
    last_complete = last_complete_month(as_of)
    raw: dict[str, dict[int, float]] = {}
    for line in frame.get("order_line", []):
        ordered = orders.get(line.get("order_id"))
        qty = line.get("qty")
        if ordered is None or qty is None or month_index(ordered) > last_complete:
            continue
        months = raw.setdefault(line.get("product_id"), {})
        months[month_index(ordered)] = months.get(month_index(ordered), 0.0) + float(qty)
        if daily is not None:
            days = daily.setdefault(line.get("product_id"), {})
            days[ordered.toordinal()] = days.get(ordered.toordinal(), 0.0) + float(qty)
    series = {}
    first_any = None
    for product, months in raw.items():
        start = min(months)
        first_any = start if first_any is None else min(first_any, start)
        series[product] = {index: months.get(index, 0.0) for index in range(start, last_complete + 1)}
    span = 0 if first_any is None else last_complete - first_any + 1
    return series, last_complete, span


def lag_row(history: list[float]) -> dict:
    """Features from the six months before the target month (most recent last)."""
    return {"lag1": history[-1], "lag2": history[-2], "lag3": history[-3],
            "mean6": sum(history[-DEMAND_LAGS:]) / DEMAND_LAGS}


def _month_days(index: int) -> tuple[int, int]:
    first = month_start(index)
    days = (month_start(index + 1) - first).days
    weekend = sum(1 for k in range(days) if (first + timedelta(days=k)).weekday() >= 5)
    return days, weekend


def demand_features(history: list[float], tail: list[float], index: int) -> dict:
    """Inputs for target month `index`: monthly lags, the last 1/7/14/28 days before the month
    starts (tail, oldest first), a same-month-last-year lag and the month's calendar. Nothing
    from the target month itself."""
    days, weekend = _month_days(index)
    d = {k: sum(tail[-k:]) for k in (1, 7, 14, 28)}
    return dict(lag_row(history), lag12=history[-12] if len(history) >= 12 else None,
                d1=d[1], d7=d[7], d14=d[14], d28=d[28],
                rate7=d[7] / 7 * days, rate28=d[28] / 28 * days,   # 1 and 4 whole weeks
                mean_all=sum(history) / len(history), month=index % 12 + 1, days=days,
                weekend_days=weekend)


def _tail(days: dict[int, float], origin: date) -> list[float]:
    start = origin.toordinal() - TAIL_DAYS
    return [days.get(start + k, 0.0) for k in range(TAIL_DAYS)]


def demand(frame: dict, as_of: date) -> dict:
    daily: dict[str, dict[int, float]] = {}
    series, last_complete, span = demand_series(frame, as_of, daily)
    labelled = []
    for product in sorted(series):
        months = series[product]
        indices = sorted(months)
        values = [months[index] for index in indices]
        days = daily.get(product, {})
        for position in range(DEMAND_LAGS, len(indices)):
            index = indices[position]
            labelled.append(dict(demand_features(values[:position], _tail(days, month_start(index)),
                                                 index),
                                 _t=index, _id=f"{product}@{month_label(index)}",
                                 _entity=product, y=months[index]))
    live = []
    for product in sorted(series):
        values = [series[product][index] for index in sorted(series[product])]
        if len(values) >= DEMAND_LAGS:
            live.append({"_id": product, "_entity": product, "_history": values,
                         "_tail": _tail(daily.get(product, {}), month_start(last_complete + 1)),
                         "_next_month": last_complete + 1})
    counts = {"products": len(series), "months": span, "labelled": len(labelled),
              "live": len(live)}
    return _result(labelled, live, ["lag1", "lag2", "lag3", "mean6"], counts)


def inventory(frame: dict) -> dict[str, dict]:
    """On hand, reserved and reorder point per product, summed over warehouses."""
    out: dict[str, dict] = {}
    for row in frame.get("stock", []):
        item = out.setdefault(row.get("product_id"), {"on_hand": 0, "reserved": 0,
                                                       "reorder_point": 0})
        item["on_hand"] += int(row.get("qty_on_hand") or 0)
        item["reserved"] += int(row.get("qty_reserved") or 0)
        item["reorder_point"] += int(row.get("reorder_point") or 0)
    return out


# ── B4 fraud / suspicious invoices ──────────────────────────────────────────────────────────

def robust_z(value: float, reference: list[float]) -> float | None:
    """|x - median| / (1.4826 * MAD): a z-score that a few outliers cannot drag."""
    if len(reference) < 3:
        return None
    centre = median(reference)
    spread = 1.4826 * median(abs(item - centre) for item in reference)
    if spread == 0:
        # Half the history is the same amount; fall back to the mean deviation so one odd
        # amount is still measurable instead of infinitely surprising.
        spread = 1.2533 * sum(abs(item - centre) for item in reference) / len(reference)
    if spread == 0:
        return 0.0 if value == centre else None
    return abs(value - centre) / spread


def fraud(frame: dict, as_of: date, min_customer_history: int = 5,
          min_global_history: int = 30) -> dict:
    """Robust z of log(total) against the same customer's earlier invoices, else everyone's."""
    invoices = [inv for inv in _invoices(frame, as_of) if inv["total"] > 0]
    scored, everyone, own = [], [], {}
    position = 0
    while position < len(invoices):
        day = invoices[position]["issued"]
        batch = [inv for inv in invoices[position:] if inv["issued"] == day]
        for inv in batch:               # same-day invoices never judge each other
            mine = own.get(inv["customer"], [])
            if len(mine) >= min_customer_history:
                reference, kind = mine, "customer"
            elif len(everyone) >= min_global_history:
                reference, kind = everyone, "global"
            else:
                continue
            z = robust_z(math.log(float(inv["total"])), reference)
            if z is None:
                continue
            scored.append({"_id": inv["id"], "_entity": inv["id"], "_t": inv["issued"], "z": z,
                           "reference": kind, "reference_median": math.exp(median(reference)),
                           "total": inv["total"], "currency": inv["currency"]})
        for inv in batch:
            value = math.log(float(inv["total"]))
            everyone.append(value)
            own.setdefault(inv["customer"], []).append(value)
        position += len(batch)
    counts = {"invoices": len(invoices), "scored": len(scored)}
    return _result(scored, scored, ["log_total"], counts)


# ── B5 late payment ─────────────────────────────────────────────────────────────────────────

def _late_final(inv: dict) -> bool:
    """Late or not, once the due date has passed. It never changes after that day: unpaid at
    the due date is late whenever it is paid, and paid by the due date is on time."""
    return inv["paid"] is None or inv["paid"] > inv["due"]


class _DueHistory:
    """How many invoices had passed their due date before a day, and how many of them late."""

    def __init__(self, invoices: list[dict]):
        ordered = sorted(invoices, key=lambda inv: inv["due"])
        self.days = [inv["due"] for inv in ordered]
        self.late = [0]
        for inv in ordered:
            self.late.append(self.late[-1] + (1 if _late_final(inv) else 0))

    def before(self, day: date) -> tuple[int, int]:
        count = bisect.bisect_left(self.days, day)
        return count, self.late[count]


def late_payment(frame: dict, as_of: date) -> dict:
    invoices = [inv for inv in _invoices(frame, as_of) if inv["due"] is not None]
    customers = _customers(frame)
    mono = _mono(invoices)
    features = ["terms_days", "prior_due_invoices", "prior_late_rate", "segment"]
    dropped = []
    if mono:
        features = ["amount_log", "open_ar_ratio"] + features
    else:
        dropped = [{"feature": name, "reason_code": "MIXED_CURRENCY"}
                   for name in ("amount_log", "open_ar_ratio")]
    everyone = _DueHistory(invoices)
    by_customer: dict[str, list[dict]] = {}
    for inv in invoices:
        by_customer.setdefault(inv["customer"], []).append(inv)
    per_customer = {key: _DueHistory(rows) for key, rows in by_customer.items()}

    def features_at(inv: dict) -> dict:
        at = inv["issued"]
        seen, late = everyone.before(at)
        base = (late + 1) / (seen + 2)                 # Laplace prior over everyone
        own_seen, own_late = per_customer[inv["customer"]].before(at)
        row = {"terms_days": (inv["due"] - at).days, "prior_due_invoices": own_seen,
               "prior_late_rate": (own_late + 2 * base) / (own_seen + 2),
               "segment": _segment(customers.get(inv["customer"]))}
        if mono:
            limit = to_decimal(customers.get(inv["customer"], {}).get("credit_limit")) or 0
            open_ar = sum(other["total"] for other in by_customer[inv["customer"]]
                          if other["issued"] < at and (other["paid"] is None or other["paid"] > at))
            row["amount_log"] = _log(inv["total"])
            row["open_ar_ratio"] = float(open_ar / limit) if limit > 0 else 0.0
        return row

    labelled, live = [], []
    for inv in invoices:
        if inv["due"] < as_of:
            labelled.append(dict(features_at(inv), _t=inv["issued"], _id=inv["id"],
                                 _entity=inv["id"], y=1.0 if _late_final(inv) else 0.0))
        elif inv["paid"] is None:
            live.append(dict(features_at(inv), _id=inv["id"], _entity=inv["id"],
                             _total=str(inv["total"]), _currency=inv["currency"],
                             _customer=inv["customer"]))
    counts = {"invoices": len(invoices), "labelled": len(labelled), "live": len(live)}
    return _result(labelled, live, features, counts, dropped)


def _backlog_counter(orders: list[dict], shipped: dict[str, date]):
    """backlog(at) = orders placed before `at` and not shipped by `at`.

    Same number as the plain double loop, in O(n log n): orders placed before `at`, minus those
    of them already shipped on or before `at`. The second part needs both conditions, so the
    shipped orders are swept in ship-date order into a Fenwick tree keyed by order date.
    """
    placed = sorted(order["ordered"] for order in orders)
    days = sorted(set(placed))
    position = {day: index + 1 for index, day in enumerate(days)}
    tree = [0] * (len(days) + 1)
    done = sorted((shipped[o["id"]], o["ordered"]) for o in orders if o["id"] in shipped)
    cursor = [0]

    def add(index: int) -> None:
        while index <= len(days):
            tree[index] += 1
            index += index & -index

    def prefix(index: int) -> int:
        total = 0
        while index > 0:
            total += tree[index]
            index -= index & -index
        return total

    def backlog(at: date) -> int:
        # Queries arrive in non-decreasing `at` (orders are scored in time order); a smaller
        # `at` falls back to the exact slow count so the answer never depends on call order.
        while cursor[0] < len(done) and done[cursor[0]][0] <= at:
            add(position[done[cursor[0]][1]])
            cursor[0] += 1
        before = bisect.bisect_left(days, at)          # order days strictly before `at`
        return bisect.bisect_left(placed, at) - prefix(before)

    last = [None]

    def guarded(at: date) -> int:
        if last[0] is not None and at < last[0]:
            return _slow(at)
        last[0] = at
        return backlog(at)

    def _slow(at: date) -> int:
        return sum(1 for other in orders if other["ordered"] < at
                   and (other["id"] not in shipped or shipped[other["id"]] > at))

    return guarded


# ── B6 delivery time ────────────────────────────────────────────────────────────────────────

def delivery_time(frame: dict, as_of: date) -> dict:
    customers = _customers(frame)
    orders = []
    for row in frame.get("sales_order", []):
        ordered = _seen(row.get("ordered_at"), as_of)
        if ordered and row.get("status") != "cancelled":
            orders.append({"id": row["id"], "ordered": ordered,
                           "promised": to_date(row.get("promised_at")),
                           "total": to_decimal(row.get("total")) or 0,
                           "currency": row.get("currency"),
                           "customer": row.get("customer_id")})
    shipped: dict[str, date] = {}
    for row in frame.get("shipment", []):
        day = _seen(row.get("shipped_at"), as_of)
        if day and (row["order_id"] not in shipped or day < shipped[row["order_id"]]):
            shipped[row["order_id"]] = day
    lines: dict[str, list[dict]] = {}
    for row in frame.get("order_line", []):
        lines.setdefault(row.get("order_id"), []).append(row)
    mono = _mono(orders)
    features = ["lines", "qty_total", "backlog", "promised_days", "segment"]
    dropped = []
    if mono:
        features.insert(2, "amount_log")
    else:
        dropped.append({"feature": "amount_log", "reason_code": "MIXED_CURRENCY"})

    backlog_at = _backlog_counter(orders, shipped)

    def features_at(order: dict) -> dict | None:
        if order["promised"] is None:
            return None
        at = order["ordered"]
        own = lines.get(order["id"], [])
        row = {"lines": len(own), "qty_total": sum(int(line.get("qty") or 0) for line in own),
               "backlog": backlog_at(at),
               "promised_days": (order["promised"] - at).days,
               "segment": _segment(customers.get(order["customer"]))}
        if mono:
            row["amount_log"] = _log(order["total"])
        return row

    labelled, live, no_promise = [], [], 0
    for order in sorted(orders, key=lambda item: (item["ordered"], item["id"])):
        row = features_at(order)
        if row is None:
            no_promise += 1
            continue
        if order["id"] in shipped:
            labelled.append(dict(row, _t=order["ordered"], _id=order["id"], _entity=order["id"],
                                 y=float((shipped[order["id"]] - order["ordered"]).days)))
        else:
            live.append(dict(row, _id=order["id"], _entity=order["id"],
                             _ordered=order["ordered"].isoformat(),
                             _promised=order["promised"].isoformat()))
    counts = {"orders": len(orders), "shipped": len(shipped), "labelled": len(labelled),
              "live": len(live), "no_promised_date": no_promise}
    return _result(labelled, live, features, counts, dropped)


# labour_hours reads a confirmed units mapping (booked hours per department), never the views.
SPECS["labour_hours"] = {"task": "regression", "entity": "unit", "unit": "hours", "views": (),
                         "minimums": {"labelled": 60, "calibration": 12, "test": 12},
                         "mapping_required": True}

# ── C1 collectability: P(an open invoice, overdue or not, is still unpaid H days later) ────

class Settlement:
    """When an invoice was settled, from its paid date and its dated payment allocations.

    One rule for the decision engine (open amount on as_of) and for the collectability labels
    (open amount on any earlier day). Nothing after as_of is visible: a payment received later
    counts as not received. An invoice marked paid with no date is settled on as_of, but its
    settlement day is unknown, so an earlier day's open amount is unknown (None)."""

    def __init__(self, frame: dict, invoices: list[dict], as_of: date):
        self.as_of = as_of
        received = {row["id"]: to_date(row.get("received_at")) for row in frame.get("payment", [])}
        self.events: dict[str, list[tuple[date, Decimal]]] = {}
        for row in frame.get("payment_allocation", []):
            day = received.get(row.get("payment_id"))
            if day is not None and day <= as_of:
                self.events.setdefault(row["invoice_id"], []).append(
                    (day, to_decimal(row.get("amount")) or Decimal(0)))
        for events in self.events.values():
            events.sort(key=lambda event: event[0])
        raw = {row["id"]: row for row in frame.get("invoice", [])}
        self.undated = {inv["id"] for inv in invoices
                        if inv["paid"] is None and raw[inv["id"]].get("status") == "paid"
                        and raw[inv["id"]].get("paid_at") is None}

    def open_at(self, inv: dict, day: date) -> Decimal | None:
        if inv["paid"] is not None and inv["paid"] <= day:
            return Decimal(0)
        if inv["id"] in self.undated:
            return Decimal(0) if day >= self.as_of else None
        allocated = sum((amount for when, amount in self.events.get(inv["id"], ()) if when <= day),
                        Decimal(0))
        return max(inv["total"] - allocated, Decimal(0))

    def paid_days(self, inv: dict) -> list[date]:
        days = [when for when, _ in self.events.get(inv["id"], ())]
        return days + ([inv["paid"]] if inv["paid"] is not None else [])


COLLECT_TOLERANCE = Decimal("0.01")
AGEING = ((0, "current"), (30, "1-30"), (60, "31-60"), (90, "61-90"))


def ageing_bucket(days_overdue: int) -> str:
    """Due ON the day counts as current (not yet overdue)."""
    for limit, name in AGEING:
        if days_overdue <= limit:
            return name
    return "90+"


def collectability(frame: dict, as_of: date, horizon: int | None = None) -> dict:
    horizon = int(horizon or SPECS["collectability"]["horizon"]["default"])
    invoices = [inv for inv in _invoices(frame, as_of) if inv["due"] is not None]
    customers = _customers(frame)
    mono = _mono(invoices)
    settle = Settlement(frame, invoices, as_of)
    features = ["days_overdue", "ageing_bucket", "open_share", "terms_days", "prior_due_invoices",
                "prior_late_rate", "customer_paid_90d", "segment"]
    dropped = []
    limits_known=all((value:=to_decimal(customers.get(inv["customer"],{}).get("credit_limit"))) is not None and value>0 for inv in invoices)
    if mono:
        features = ["amount_log"] + (["open_ar_ratio"] if limits_known else []) + features
        if not limits_known:dropped.append({"feature":"open_ar_ratio","reason_code":"MISSING_CONFIRMED_CREDIT_LIMIT"})
    else:
        dropped = [{"feature": name, "reason_code": "MIXED_CURRENCY"}
                   for name in ("amount_log", "open_ar_ratio")]
    everyone = _DueHistory(invoices)
    by_customer: dict[str, list[dict]] = {}
    for inv in invoices:
        by_customer.setdefault(inv["customer"], []).append(inv)
    per_customer = {key: _DueHistory(rows) for key, rows in by_customer.items()}
    paid_days = {key: sorted(day for inv in rows for day in settle.paid_days(inv))
                 for key, rows in by_customer.items()}

    def features_at(inv: dict, at: date, open_amount: Decimal) -> dict:
        seen, late = everyone.before(at)
        base = (late + 1) / (seen + 2)
        own_seen, own_late = per_customer[inv["customer"]].before(at)
        overdue = max((at - inv["due"]).days, 0)
        days = paid_days[inv["customer"]]
        recent = bisect.bisect_right(days, at) - bisect.bisect_right(days, at - timedelta(days=90))
        row = {"days_overdue": overdue, "ageing_bucket": ageing_bucket(overdue),
               "open_share": float(open_amount / inv["total"]) if inv["total"] > 0 else 1.0,
               "terms_days": (inv["due"] - inv["issued"]).days, "prior_due_invoices": own_seen,
               "prior_late_rate": (own_late + 2 * base) / (own_seen + 2),
               "customer_paid_90d": 1 if recent > 0 else 0,
               "segment": _segment(customers.get(inv["customer"]))}
        if mono:
            row["amount_log"] = _log(open_amount)
            if limits_known:
                limit=to_decimal(customers[inv["customer"]]["credit_limit"])
                open_ar=sum((settle.open_at(other,at) or Decimal(0) for other in by_customer[inv["customer"]] if other["issued"]<=at),Decimal(0))
                row["open_ar_ratio"]=float(open_ar/limit)
        return row

    labelled, live, unknown = [], [], 0
    snapshots = []
    if invoices:
        first = month_index(invoices[0]["issued"]) + 1
        index = first
        while month_start(index) + timedelta(days=horizon) <= as_of:
            snapshots.append(month_start(index))
            index += 1
    for at in snapshots:
        later = at + timedelta(days=horizon)
        for inv in invoices:
            if inv["issued"] > at:
                break                                   # sorted by issue day
            open_now = settle.open_at(inv, at)
            if open_now is None:
                unknown += 1
                continue
            if open_now <= COLLECT_TOLERANCE:
                continue
            open_later = settle.open_at(inv, later)
            if open_later is None:
                unknown += 1
                continue
            labelled.append(dict(features_at(inv, at, open_now), _t=at,
                                 _id=f"{inv['id']}@{at.isoformat()}", _entity=inv["id"],
                                 y=1.0 if open_later > COLLECT_TOLERANCE else 0.0))
    for inv in invoices:
        open_now = settle.open_at(inv, as_of)
        if open_now is None or open_now <= COLLECT_TOLERANCE:
            continue
        row = features_at(inv, as_of, open_now)
        live.append(dict(row, _id=inv["id"], _entity=inv["id"], _open=str(open_now),
                         _currency=inv["currency"], _customer=inv["customer"],
                         _number=inv["number"], _due=inv["due"].isoformat()))
    counts = {"invoices": len(invoices), "labelled": len(labelled), "live": len(live),
              "snapshots": len(snapshots), "settle_date_unknown": unknown}
    return dict(_result(labelled, live, features, counts, dropped), horizon=horizon)


def collect_rollup(predictions: list[dict]) -> dict:
    """Per customer: open amount and expected uncollected (= sum of open x p), exact to the cent."""
    groups: dict[str, list[dict]] = {}
    for pred in predictions:
        groups.setdefault(str(pred["context"]["customer_id"]), []).append(pred)
    out, skipped = [], []
    for customer, preds in sorted(groups.items()):
        currencies = sorted({str(p["context"]["currency"]) for p in preds})
        if len(currencies) > 1:
            skipped.append({"customer_id": customer, "reason_code": "MIXED_CURRENCY",
                            "currencies": currencies})
            continue
        opened = sum((Decimal(p["context"]["open_amount"]) for p in preds), Decimal(0))
        expected = sum((Decimal(p["context"]["open_amount"]) * Decimal(p["probability"])
                        for p in preds), Decimal(0))
        out.append({"customer_id": customer, "open_amount": str(opened.quantize(Decimal("0.01"))),
                    "expected_uncollected": str(expected.quantize(Decimal("0.01"))),
                    "currency": currencies[0], "unit": currencies[0], "invoices": str(len(preds))})
    out.sort(key=lambda r: (-Decimal(r["expected_uncollected"]), r["customer_id"]))
    return {"by_customer": out, "skipped": skipped}


SPECS["collectability"] = {"task": "classification", "entity": "invoice", "unit": "probability",
                           "views": ("invoice", "customer", "payment", "payment_allocation"),
                           "minimums": {"labelled": 150, "train_positive": 15,
                                        "train_negative": 15, "calibration_positive": 5,
                                        "calibration_negative": 5, "test_positive": 5,
                                        "test_negative": 5},
                           "horizon": {"unit": "days", "default": 90, "allowed": [30, 90, 180]}}

# ── C9 days_to_pay: days from issue to payment, capped ──────────────────────────────────────

PAY_CAP_DAYS = 120
PAY_PRIOR_WEIGHT = 2          # pseudo-invoices pulling a short history to the overall mean


def _pay_outcomes(frame: dict, invoices: list[dict]) -> dict[str, tuple[date, float] | None]:
    """Per invoice: (the day its capped outcome became known, the capped days to pay).

    The target is T = min(days from issue to paid_at, PAY_CAP_DAYS). It is known on the paid
    day when that comes first, else on issue + cap (unpaid by then means T = cap, whenever it
    is paid). An invoice marked paid with no paid_at has an unknown T: None, left out."""
    raw = {row["id"]: row for row in frame.get("invoice", [])}
    out = {}
    for inv in invoices:
        cap_day = inv["issued"] + timedelta(days=PAY_CAP_DAYS)
        if inv["paid"] is not None and inv["paid"] < cap_day:
            out[inv["id"]] = (inv["paid"], float(max((inv["paid"] - inv["issued"]).days, 0)))
        elif inv["paid"] is None and raw[inv["id"]].get("status") == "paid" \
                and raw[inv["id"]].get("paid_at") is None:
            out[inv["id"]] = None
        else:
            out[inv["id"]] = (cap_day, float(PAY_CAP_DAYS))
    return out


def days_to_pay(frame: dict, as_of: date) -> dict:
    """C9. Labels only from invoices issued at least PAY_CAP_DAYS before as_of: each of those
    has its capped outcome observed in full (paid by the cap, or known to be >= cap), so there
    is no censoring left in the training target and no bias from dropping unpaid invoices.
    What this costs, stated in the contract: the newest PAY_CAP_DAYS of invoices do not train
    (behaviour changes reach the model up to PAY_CAP_DAYS late), and the model says nothing
    beyond the cap (a value of PAY_CAP_DAYS means "PAY_CAP_DAYS or more").

    Features use only outcomes known before the issue day: the customer's earlier invoices
    whose capped outcome was known by then, their mean (shrunk to the overall mean of all
    known outcomes then) and their at-cap share."""
    invoices = [inv for inv in _invoices(frame, as_of) if inv["due"] is not None and inv["total"] > 0]
    customers = _customers(frame)
    mono = _mono(invoices)
    outcomes = _pay_outcomes(frame, invoices)
    # own_weight = n / (n + 2) says how much of prior_mean_days is the customer's own record;
    # mean_x_weight lets a linear fit trust a long record more than a short one (without it the
    # early, history-less rows flatten the slope and the model loses to its own baseline)
    features = ["terms_days", "own_weight", "prior_mean_days", "mean_x_weight",
                "prior_capped_share", "segment"]
    dropped = []
    if mono:
        features = ["amount_log"] + features
    else:
        dropped = [{"feature": "amount_log", "reason_code": "MIXED_CURRENCY"}]
    events = sorted((known, inv["customer"], value) for inv in invoices
                    for known, value in [outcomes[inv["id"]] or (None, None)]
                    if known is not None and known <= as_of)
    cursor = 0
    every = {"n": 0, "sum": 0.0, "capped": 0}
    own: dict[str, dict] = {}

    def advance(day: date) -> None:                 # outcomes known strictly before `day`
        nonlocal cursor
        while cursor < len(events) and events[cursor][0] < day:
            _known, customer, value = events[cursor]
            for item in (every, own.setdefault(customer, {"n": 0, "sum": 0.0, "capped": 0})):
                item["n"] += 1
                item["sum"] += value
                item["capped"] += 1 if value >= PAY_CAP_DAYS else 0
            cursor += 1

    def features_at(inv: dict) -> dict:
        base_mean = (every["sum"] / every["n"]) if every["n"] else float(PAY_CAP_DAYS) / 2
        base_capped = (every["capped"] + 1) / (every["n"] + 2)
        mine = own.get(inv["customer"], {"n": 0, "sum": 0.0, "capped": 0})
        weight = mine["n"] / (mine["n"] + PAY_PRIOR_WEIGHT)
        prior_mean = (mine["sum"] + PAY_PRIOR_WEIGHT * base_mean) / (mine["n"] + PAY_PRIOR_WEIGHT)
        row = {"terms_days": (inv["due"] - inv["issued"]).days,
               "own_weight": weight, "prior_mean_days": prior_mean,
               "mean_x_weight": prior_mean * weight,
               "prior_capped_share": (mine["capped"] + PAY_PRIOR_WEIGHT * base_capped)
               / (mine["n"] + PAY_PRIOR_WEIGHT),
               "segment": _segment(customers.get(inv["customer"]))}
        if mono:
            row["amount_log"] = _log(inv["total"])
        return row

    labelled, live, live_past_cap, unknown = [], [], [], 0
    horizon_start = as_of - timedelta(days=PAY_CAP_DAYS)
    for inv in invoices:                            # issue-date order (_invoices sorts)
        advance(inv["issued"])
        outcome = outcomes[inv["id"]]
        if outcome is None:
            unknown += 1
            continue
        if inv["issued"] <= horizon_start:
            labelled.append(dict(features_at(inv), _t=inv["issued"], _id=inv["id"],
                                 _entity=inv["id"], y=outcome[1]))
        elif inv["paid"] is None:
            age = (as_of - inv["issued"]).days
            live.append(dict(features_at(inv), _id=inv["id"], _entity=inv["id"], _age=age,
                             _issued=inv["issued"].isoformat(), _due=inv["due"].isoformat(),
                             _total=str(inv["total"]), _currency=inv["currency"],
                             _customer=inv["customer"]))
    open_old = sum(1 for inv in invoices if inv["issued"] <= horizon_start and inv["paid"] is None
                   and outcomes[inv["id"]] is not None)
    counts = {"invoices": len(invoices), "labelled": len(labelled), "live": len(live),
              "labelled_at_cap": sum(1 for row in labelled if row["y"] >= PAY_CAP_DAYS),
              "open_past_cap": open_old, "paid_without_date_excluded": unknown,
              "recent_not_trained": sum(1 for inv in invoices if inv["issued"] > horizon_start)}
    return _result(labelled, live, features, counts, dropped)


SPECS["days_to_pay"] = {"task": "regression", "entity": "invoice", "unit": "days",
                        "views": ("invoice", "customer"),
                        "minimums": {"labelled": 150, "calibration": 20, "test": 20},
                        "target": {"capped_at_days": PAY_CAP_DAYS,
                                   "censoring": "complete_follow_up_to_cap"}}

BUILDERS = {"churn": churn, "lead_score": lead_score, "demand": demand, "fraud": fraud,
            "late_payment": late_payment, "delivery_time": delivery_time,
            "collectability": collectability, "days_to_pay": days_to_pay}
#: builders that take the horizon (days) as a third argument
HORIZON_BUILDERS = ("collectability", "lead_score")
#: a horizon equal to this value is left out of the model version (the model it names existed
#: before the horizon could be chosen, so its version stays the same)
VERSION_NEUTRAL_HORIZON = {"lead_score": PURCHASE_WINDOW_DAYS}
#: models whose entity is an invoice with a business number (predict entity_key="number")
INVOICE_NUMBER_MODELS = ("late_payment", "collectability", "fraud", "days_to_pay")
