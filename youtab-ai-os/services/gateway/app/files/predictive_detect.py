# Adapted pure R4 numerical/feature module; canonical upload/Brain owns execution and authority.
"""Anomaly detection without labels: purchase spikes (C15), duplicate supplier bills (C17),
near-limit and round-number bunching (C16). Deterministic: same rows, same answer.

Every statistic here is stated with its n; a flag is a reason to look, never a verdict.
"""
from __future__ import annotations

import calendar
import hashlib
import json
import math
from datetime import date, timedelta
from decimal import Decimal
from statistics import median

from . import predictive_decisions as decide, predictive_features as models
from .predictive_common import PredictiveRefusal, month_index, month_start, to_date, to_decimal

METHOD_VERSION = 1

# ── shared: an exact binomial upper tail ────────────────────────────────────────────────────

def binomial_upper(n: int, k: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p), exact (log-space sums, no approximation)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lp, lq = math.log(p), math.log1p(-p)
    base = math.lgamma(n + 1)

    def log_pmf(i: int) -> float:
        return base - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq

    mode = math.floor((n + 1) * p)
    if k > mode:                      # terms fall from k upward: sum the upper tail directly
        top = log_pmf(k)
        total, i = 0.0, k
        while i <= n:
            term = math.exp(log_pmf(i) - top)
            total += term
            if term < 1e-17 * total:
                break
            i += 1
        return min(1.0, math.exp(top) * total)
    # k at or below the mode: 1 - P(X <= k - 1), the lower terms fall from k - 1 downward
    top = log_pmf(k - 1)
    total, i = 0.0, k - 1
    while i >= 0:
        term = math.exp(log_pmf(i) - top)
        total += term
        if term < 1e-17 * total:
            break
        i -= 1
    return max(0.0, 1.0 - math.exp(top) * total)


def _version(kind: str, params: dict) -> str:
    return f"{kind}-v{METHOD_VERSION}-" + hashlib.sha256(json.dumps(
        {k: str(v) for k, v in sorted(params.items())}, sort_keys=True).encode("utf-8")).hexdigest()[:16]


# ── C15 purchase spikes ─────────────────────────────────────────────────────────────────────

SPIKE_MIN_Z = Decimal("3.5")          # robust z on log(1 + spend), the B4 threshold scale
SPIKE_MIN_HISTORY_MONTHS = 6          # complete months since the customer's first purchase
SPIKE_MIN_PURCHASE_MONTHS = 3         # of which at least this many with a purchase


def _days_in(index: int) -> int:
    start = month_start(index)
    return calendar.monthrange(start.year, start.month)[1]


def purchase_spikes(frame: dict, as_of: date, min_z: Decimal = SPIKE_MIN_Z,
                    min_history_months: int = SPIKE_MIN_HISTORY_MONTHS,
                    customer_ids: set | None = None) -> dict:
    """This month so far against the same elapsed share of each earlier month of the same
    customer. Proration by elapsed days, like for like: with d of D days gone, month m is read
    over its first round(d/D x D_m) days (from the invoice dates, not a straight-line guess),
    so a customer who always buys on the 1st is not a spike on the 2nd. robust_z (B4) on
    log(1 + spend) against those prorated months; a spike is above their median."""
    current = month_index(as_of)
    elapsed, length = as_of.day, _days_in(current)
    share = elapsed / length
    by_customer: dict[str, list[dict]] = {}
    for inv in models._invoices(frame, as_of):
        if inv["total"] > 0 and inv["customer"]:
            by_customer.setdefault(inv["customer"], []).append(inv)
    scored, skipped = [], []
    for customer in sorted(by_customer):
        if customer_ids is not None and customer not in customer_ids:
            continue
        rows = by_customer[customer]
        currencies = {inv["currency"] for inv in rows}
        if len(currencies) > 1:
            skipped.append({"entity_id": customer, "reason_code": "MIXED_CURRENCY"})
            continue
        first = month_index(rows[0]["issued"])
        months = list(range(first, current))
        reference, active = [], 0
        for m in months:
            window = max(1, round(share * _days_in(m)))
            start = month_start(m)
            stop = start + timedelta(days=window - 1)
            spend = sum((inv["total"] for inv in rows if start <= inv["issued"] <= stop), Decimal(0))
            whole = sum((inv["total"] for inv in rows if month_index(inv["issued"]) == m), Decimal(0))
            active += 1 if whole > 0 else 0
            reference.append(spend)
        if len(months) < min_history_months or active < SPIKE_MIN_PURCHASE_MONTHS:
            skipped.append({"entity_id": customer, "reason_code": "INSUFFICIENT_HISTORY",
                            "history_months": str(len(months)), "purchase_months": str(active)})
            continue
        so_far = sum((inv["total"] for inv in rows if month_index(inv["issued"]) == current), Decimal(0))
        logs = [math.log1p(float(v)) for v in reference]
        value = math.log1p(float(so_far))
        z = models.robust_z(value, logs)
        if z is None:
            skipped.append({"entity_id": customer, "reason_code": "NO_SPREAD"})
            continue
        centre = Decimal(str(median(sorted(float(v) for v in reference))))
        above = value > median(logs)
        scored.append({"customer_id": customer, "currency": next(iter(currencies)),
                       "month_so_far": so_far, "reference_median": centre, "z": z if above else -z,
                       "flagged": above and Decimal(str(z)) >= min_z,
                       "history_months": len(months), "purchase_months": active,
                       "projected_month": so_far * length / elapsed})
    return {"scored": scored, "skipped": skipped, "elapsed_days": elapsed, "days_in_month": length,
            "month": f"{as_of.year:04d}-{as_of.month:02d}",
            "version": _version("purchase-spike", {"min_z": min_z, "min_history_months": min_history_months,
                                                   "min_purchase_months": SPIKE_MIN_PURCHASE_MONTHS})}


# ── C17 duplicate supplier bills ────────────────────────────────────────────────────────────

BILL_VOID = {"void", "voided", "cancelled", "canceled", "draft", "rejected"}


def bills(frame: dict, as_of: date) -> tuple[list[dict], int]:
    out, void = [], 0
    for row in frame.get("bill", []):
        issued = to_date(row.get("issued_at"))
        total = to_decimal(row.get("total"))
        if issued is None or issued > as_of or total is None:
            continue
        if str(row.get("status") or "").strip().lower() in BILL_VOID:
            void += 1
            continue
        out.append({"id": str(row["id"]), "supplier": row.get("supplier_id"), "issued": issued,
                    "total": total, "currency": row.get("currency"),
                    "number": row.get("number")})
    return sorted(out, key=lambda b: (b["issued"], b["id"])), void


def duplicate_bills(frame: dict, as_of: date, window: int) -> dict:
    """decide.duplicates on supplier bills: the same supplier's number (normalised: case,
    spaces, dashes and leading zeros ignored, since a re-keyed bill rarely matches exactly) or the
    same supplier, total (and currency, when the view has one) within `window` days."""
    docs, void = bills(frame, as_of)
    hits = decide.duplicates(docs, window, "supplier", number_scope="party", normalise_number=True)
    found = []
    for hit in hits:
        doc, other_id = hit["doc"], hit["number_twin"] or hit["twin"]["id"]
        found.append({"bill_id": doc["id"], "duplicate_of": other_id, "supplier_id": doc["supplier"],
                      "number": doc["number"], "total": doc["total"], "issued_at": doc["issued"],
                      "reason_code": "SAME_SUPPLIER_NUMBER" if hit["number_twin"]
                      else "SAME_AMOUNT_SAME_SUPPLIER"})
    return {"duplicates": found, "counts": {"bills": len(docs), "excluded_void_or_draft": void,
                                            "duplicates": len(found)},
            "version": _version("duplicate-bills", {"window_days": window, "number": "per_supplier_normalised"})}


# ── C16 near-limit and round-number bunching ────────────────────────────────────────────────

NEAR_BAND = Decimal("0.05")     # the top band: within 5 % below the limit
MIN_TEST_N = 50
ALPHA = Decimal("0.01")
ROUND_UNITS = (100, 1000)


def near_limit_test(amounts: list[float], limit: float, band: float = float(NEAR_BAND)) -> dict:
    """Are amounts just below the approval limit over-represented? In x = ln(amount / limit)
    take three equal bands of width h = -ln(1 - band): below [-2h, -h), top [-h, 0) (the
    `band` share under the limit) and above [0, h). Under H0 the density of x is smooth across
    the limit; when it is linear over the three bands the top band holds exactly a third of
    their expected total, so given their count n the top count k is Binomial(n, 1/3). Nothing
    is estimated, so the test keeps its level (a fitted expected share would not: its own
    sampling error inflates false alarms). Curvature over 3h moves the third slightly;
    the synthetic calibration in the evidence reports the realised level. One-sided exact
    binomial upper tail."""
    h = -math.log(1 - band)
    counts = [0, 0, 0]
    for a in amounts:
        if a <= 0:
            continue
        x = math.log(a / limit)
        if -2 * h <= x < h:
            counts[min(2, int(math.floor(x / h)) + 2)] += 1
    below, k, above = counts
    n = below + k + above
    if n < MIN_TEST_N:
        return {"status": "insufficient", "n": n, "k": k, "min_n": MIN_TEST_N,
                "band_counts": {"below": below, "top": k, "above": above}}
    p0 = 1 / 3
    return {"status": "ok", "n": n, "k": k, "expected_share": p0, "expected_k": n * p0,
            "observed_share": k / n, "p_value": binomial_upper(n, k, p0), "band": band,
            "band_counts": {"below": below, "top": k, "above": above},
            "method": "binomial_top_band_vs_neighbours"}


def round_number_test(amounts: list[Decimal], unit: int) -> dict:
    """Are whole amounts that are multiples of `unit` over-represented? Among whole-unit amounts
    of at least 10 x unit the last digits are close to uniform under H0, so the expected share of
    multiples of `unit` is 1/unit. One-sided exact binomial test of their count k among those n.
    Prices set in round numbers by policy also trigger it: it says round amounts are common, not
    why."""
    pool = [a for a in amounts if a >= 10 * unit and a == a.to_integral_value()]
    n = len(pool)
    k = sum(1 for a in pool if a % unit == 0)
    if n < MIN_TEST_N:
        return {"status": "insufficient", "n": n, "k": k, "min_n": MIN_TEST_N, "unit": unit}
    p0 = 1 / unit
    return {"status": "ok", "unit": unit, "n": n, "k": k, "expected_share": p0, "expected_k": n * p0,
            "observed_share": k / n, "p_value": binomial_upper(n, k, p0),
            "method": "binomial_vs_uniform_last_digits"}


def amount_docs(frame: dict, as_of: date, source: str, since: date | None) -> list[dict]:
    if source == "bill":
        docs, _ = bills(frame, as_of)
        party = "supplier"
    else:
        docs = models._invoices(frame, as_of)
        party = "customer"
    return [{"id": d["id"], "party": d[party], "total": d["total"], "issued": d["issued"]}
            for d in docs if d["total"] > 0 and (since is None or d["issued"] >= since)]


def amount_patterns(docs: list[dict], limit: Decimal, alpha: Decimal = ALPHA) -> dict:
    amounts = [d["total"] for d in docs]
    near = near_limit_test([float(a) for a in amounts], float(limit))
    rounds = [round_number_test(amounts, unit) for unit in ROUND_UNITS]
    lower = limit * (1 - NEAR_BAND)
    in_band = sorted((d for d in docs if lower <= d["total"] < limit),
                     key=lambda d: (-d["total"], str(d["id"])))
    for test in [near] + rounds:
        test["flagged"] = test["status"] == "ok" and Decimal(str(test["p_value"])) < alpha
    return {"near_limit": near, "round_numbers": rounds, "in_band": in_band,
            "version": _version("amount-patterns", {"band": NEAR_BAND, "test": "three_band",
                                                    "alpha": alpha, "units": ROUND_UNITS,
                                                    "min_n": MIN_TEST_N})}
