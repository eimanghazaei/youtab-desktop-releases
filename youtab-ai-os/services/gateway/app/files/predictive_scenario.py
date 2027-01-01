# Adapted pure R4 numerical/feature module; canonical upload/Brain owns execution and authority.
"""FC2: a macro scenario (inflation, recession) over the ledger's revenue and cost history.

Method, in order:
1. Monthly revenue (income accounts, credit - debit) and cost (expense accounts, debit -
   credit) from the journal, zero-filled, up to the last complete month.
2. A log-linear trend for each, fitted with regression.fit (so the coefficients are certified).
   A 3-month backtest compares the trend with the naive "last value"; if the trend loses on
   both series, the naive level is used instead and the result says fallback_used.
3. The variable share of cost comes from regressing cost on revenue (slope = variable cost per
   unit of revenue). If that slope is not significant or not plausible, an explicit assumed
   share is used and listed in `assumptions`.
4. Scenario multipliers per month k: excess monthly inflation m = ((1+i)/(1+i0))^(1/12) - 1;
   revenue price factor (1+m)^(beta*k); recession volume factor 1 - s*shape(k), with a U shape
   (down over 3 months, flat to month 9, back by month 18); cost = fixed part * (1+m)^k +
   variable part * (1+m)^k * volume. With a confirmed macro mapping (macro.py) the severities,
   the shape, the baseline inflation and a volume effect of excess inflation come from data.
5. P10/P50/P90 from a paired residual bootstrap (revenue and cost residuals of the same month
   are drawn together, so their correlation survives). The no-scenario path uses the same
   draws, so the scenario delta is not bootstrap noise.
"""
from __future__ import annotations
from .predictive_common import artifact_payload

import math
import random
from datetime import date
from decimal import Decimal, InvalidOperation

from . import predictive_regression as regression
from .predictive_common import Refusal
from . import predictive_learning as learn
from . import predictive_macro as macro_fit
from .predictive_common import PredictiveRefusal, dec, last_complete_month, month_index, month_label, month_start, prob, quantile, to_date, to_decimal

SEVERITY = {"none": 0.0, "mild": 0.03, "moderate": 0.07, "severe": 0.15}
DEFAULTS = {"price_passthrough": "0.6", "baseline_inflation_pct": "0",
            "variable_cost_share": "0.5", "paths": 2000}
MINIMUMS = {"months": 12}
BACKTEST_MONTHS = 3
STALE_MONTHS = 2
MAX_HORIZON = 24


def shape(k: int) -> float:
    if k <= 3:
        return k / 3
    if k <= 9:
        return 1.0
    if k <= 18:
        return (18 - k) / 9
    return 0.0


def monthly(frame: dict, as_of: date) -> tuple[list[int], list[float], list[float]]:
    categories = {row["id"]: str(row.get("category") or "") for row in frame.get("account", [])}
    last = last_complete_month(as_of)
    revenue: dict[int, float] = {}
    cost: dict[int, float] = {}
    for row in frame.get("journal_entry", []):
        posted = to_date(row.get("posted_at"))
        if posted is None or posted > as_of or month_index(posted) > last:
            continue
        debit = float(to_decimal(row.get("debit")) or 0)
        credit = float(to_decimal(row.get("credit")) or 0)
        kind = categories.get(row.get("account_id"))
        index = month_index(posted)
        if kind == "income":
            revenue[index] = revenue.get(index, 0.0) + credit - debit
        elif kind == "expense":
            cost[index] = cost.get(index, 0.0) + debit - credit
    seen = set(revenue) | set(cost)
    if not seen:
        return [], [], []
    months = list(range(min(seen), last + 1))
    return months, [revenue.get(m, 0.0) for m in months], [cost.get(m, 0.0) for m in months]


def _trend(values: list[float]) -> dict:
    """Log-linear when every month is positive, linear in levels otherwise."""
    logged = all(value > 0 for value in values)
    rows = [{"t": float(index), "y": math.log(value) if logged else value}
            for index, value in enumerate(values)]
    hyper = regression.normalise_hyper({"test_split": 0, "sample": 50})
    try:
        model, _verification = regression.fit("linear", rows, ["t"], "y", hyper=hyper,
                                              total=len(rows))
    except Refusal as refusal:
        raise PredictiveRefusal("MODEL_FIT_REFUSED", "REGRESSION_REFUSED",
                                params={"regression_code": refusal.code.value},
                                counts={"months": len(values)}) from refusal
    residuals = [row["y"] - model.score([row["t"]]) for row in rows]
    return {"log": logged, "intercept": model.intercept, "slope": model.coefficients[0],
            "residuals": residuals}


def _point(trend: dict, t: float) -> float:
    value = trend["intercept"] + trend["slope"] * t
    return math.exp(value) if trend["log"] else value


def _naive(values: list[float]) -> dict:
    """The fallback: the last-12-month level, residuals around it."""
    window = values[-12:]
    logged = all(value > 0 for value in window)
    series = [math.log(value) for value in window] if logged else window
    level = sum(series) / len(series)
    return {"log": logged, "intercept": level, "slope": 0.0,
            "residuals": [value - level for value in series]}


def _backtest(values: list[float]) -> tuple[float | None, float | None]:
    """MAPE of the trend and of the last value over the final 3 months, fitted without them."""
    head, tail = values[:-BACKTEST_MONTHS], values[-BACKTEST_MONTHS:]
    trend = _trend(head)
    guesses = [_point(trend, len(head) + step) for step in range(BACKTEST_MONTHS)]
    naive = [head[-1]] * BACKTEST_MONTHS
    model_mape, _ = learn.mape(tail, guesses)
    naive_mape, _ = learn.mape(tail, naive)
    return model_mape, naive_mape


def _variable_share(revenue: list[float], cost: list[float]) -> tuple[float, dict]:
    rows = [{"revenue": r, "y": c} for r, c in zip(revenue, cost)]
    hyper = regression.normalise_hyper({"test_split": 0, "sample": 50})
    try:
        model, _ = regression.fit("linear", rows, ["revenue"], "y", hyper=hyper, total=len(rows))
        slope = model.coefficients[0]
        error = (model.standard_errors or [0.0])[0]
        significant = error > 0 and abs(slope / error) >= 2.0
    except Refusal:
        slope, significant = float("nan"), False
    mean_cost = sum(cost) / len(cost)
    if significant and 0.0 <= slope <= 1.5 and mean_cost > 0:
        share = min(max(slope * (sum(revenue) / len(revenue)) / mean_cost, 0.0), 1.0)
        return share, {"code": "VARIABLE_COST_SHARE_ESTIMATED",
                       "params": {"slope": dec(slope, 4), "share": dec(share, 4)}}
    share = float(DEFAULTS["variable_cost_share"])
    return share, {"code": "VARIABLE_COST_SHARE_ASSUMED",
                   "params": {"share": dec(share, 4), "reason_code": "SLOPE_NOT_SIGNIFICANT"}}


def parse_inputs(inflation_pct, recession, horizon_months, baseline_inflation_pct,
                 price_passthrough) -> dict:
    def number(value, name, low, high):
        try:
            parsed = Decimal(str(value))
        except (InvalidOperation, ValueError):
            raise PredictiveRefusal("INVALID_ARGUMENT", "NOT_A_DECIMAL", params={"field": name})
        if not parsed.is_finite() or parsed < low or parsed > high:
            raise PredictiveRefusal("INVALID_ARGUMENT", "OUT_OF_RANGE",
                                    params={"field": name, "min": str(low), "max": str(high)})
        return parsed

    if inflation_pct is None:
        raise PredictiveRefusal("INVALID_ARGUMENT", "MISSING", params={"field": "inflation_pct"})
    inflation = number(inflation_pct, "inflation_pct", Decimal(-20), Decimal(300))
    base = number(baseline_inflation_pct if baseline_inflation_pct is not None
                  else DEFAULTS["baseline_inflation_pct"], "baseline_inflation_pct",
                  Decimal(-20), Decimal(300))
    beta = number(price_passthrough if price_passthrough is not None
                  else DEFAULTS["price_passthrough"], "price_passthrough", Decimal(0), Decimal("1.5"))
    if recession is True:
        severity = "moderate"
    elif recession in (False, None):
        severity = "none"
    elif isinstance(recession, str) and recession.lower() in SEVERITY:
        severity = recession.lower()
    else:
        raise PredictiveRefusal("INVALID_ARGUMENT", "UNKNOWN_SEVERITY",
                                params={"field": "recession", "allowed": sorted(SEVERITY)})
    try:
        horizon = int(horizon_months)
    except (TypeError, ValueError):
        raise PredictiveRefusal("INVALID_ARGUMENT", "NOT_AN_INTEGER",
                                params={"field": "horizon_months"})
    if not 1 <= horizon <= MAX_HORIZON or str(horizon) != str(horizon_months).strip():
        raise PredictiveRefusal("INVALID_ARGUMENT", "OUT_OF_RANGE",
                                params={"field": "horizon_months", "min": "1",
                                        "max": str(MAX_HORIZON)})
    return {"inflation": inflation, "baseline_inflation": base, "beta": beta,
            "severity": severity, "horizon": horizon,
            "baseline_given": baseline_inflation_pct is not None}


def history_years(frame: dict, as_of: date) -> list[int]:
    """Calendar years the ledger history covers (the macro baseline is taken over these)."""
    months, _, _ = monthly(frame, as_of)
    return sorted({month_start(m).year for m in months})


def project(frame: dict, as_of: date, inputs: dict, scope: str, macro: dict | None = None,
            paths_out: dict | None = None) -> dict:
    months, revenue, cost = monthly(frame, as_of)
    counts = {"months": len(months), "journal_entries": len(frame.get("journal_entry", [])),
              "revenue_months_nonzero": sum(1 for value in revenue if value != 0),
              "cost_months_nonzero": sum(1 for value in cost if value != 0)}
    learn.require(counts, MINIMUMS)
    learn.require(counts, {"revenue_months_nonzero": MINIMUMS["months"],
                           "cost_months_nonzero": MINIMUMS["months"]})
    # Trailing empty months are a ledger that stopped being posted, not a business at zero.
    posted = [m for m, r, c in zip(months, revenue, cost) if r != 0 or c != 0]
    gap = months[-1] - posted[-1]
    if gap > STALE_MONTHS:
        raise PredictiveRefusal("INSUFFICIENT_DATA", "STALE_LEDGER",
                                params={"last_posted_month": month_label(posted[-1]),
                                        "max_gap_months": str(STALE_MONTHS)},
                                counts=dict(counts, months_since_last_posting=gap))

    digest = learn.data_hash("scenario", ["t"], [{"m": m, "r": r, "c": c}
                                                  for m, r, c in zip(months, revenue, cost)])
    artifact = None
    if artifact is None:
        rev_model, rev_naive = _backtest(revenue)
        cost_model, cost_naive = _backtest(cost)
        trend_wins = ((rev_model is not None and rev_naive is not None and rev_model < rev_naive)
                      or (cost_model is not None and cost_naive is not None
                          and cost_model < cost_naive))
        rev_fit = _trend(revenue) if trend_wins else _naive(revenue)
        cost_fit = _trend(cost) if trend_wins else _naive(cost)
        share, share_note = _variable_share(revenue, cost)
        metrics = [
            {"name": "backtest_mape_revenue", "value": dec(rev_model, 4), "baseline": dec(rev_naive, 4)},
            {"name": "backtest_mape_cost", "value": dec(cost_model, 4), "baseline": dec(cost_naive, 4)},
        ]
        artifact = artifact_payload(scope, 'scenario', digest, {'task': 'scenario', 'revenue': rev_fit, 'cost': cost_fit, 'variable_share': share, 'share_note': share_note, 'metrics': metrics, 'beats_baseline': trend_wins, 'counts': counts, 'history_months': len(months)})

    rev_fit, cost_fit = artifact["revenue"], artifact["cost"]
    share = artifact["variable_share"]
    horizon = inputs["horizon"]
    rec = (macro or {}).get("recession") or {"calibrated": False}
    inf = (macro or {}).get("inflation") or {"calibrated": False}
    baseline = inputs["baseline_inflation"]
    baseline_from_macro = not inputs.get("baseline_given", True) and "baseline" in inf
    if baseline_from_macro:
        # the ledger trend already holds the inflation of its own years; only the excess is new
        baseline = Decimal(str(round(inf["baseline"]["value"], 6)))
    excess = (float((1 + inputs["inflation"] / 100) / (1 + baseline / 100)) ** (1 / 12) - 1)
    full_monthly = float(1 + inputs["inflation"] / 100) ** (1 / 12) - 1
    beta = float(inputs["beta"])
    if rec["calibrated"]:
        severity = rec["severity"][inputs["severity"]]
        span = rec["shape"]
        bend = lambda k: macro_fit.shape(k, span["down"], span["flat_to"], span["back_by"])  # noqa: E731
    else:
        severity = SEVERITY[inputs["severity"]]
        bend = shape
    # real growth lost per point of excess inflation (0 unless the country fit is significant)
    growth_hit = max(-0.5, inf.get("slope", 0.0) * float(inputs["inflation"] - baseline) / 100) \
        if inf["calibrated"] else 0.0
    paired = list(zip(rev_fit["residuals"], cost_fit["residuals"]))
    rng = random.Random(int(digest[:12], 16))
    paths = int(DEFAULTS["paths"])

    scen = {"r": [[0.0] * paths for _ in range(horizon)], "c": [[0.0] * paths for _ in range(horizon)]}
    base_profit = [[0.0] * paths for _ in range(horizon)]
    point = []
    for k in range(1, horizon + 1):
        r0 = _point(rev_fit, len(months) - 1 + k)
        c0 = _point(cost_fit, len(months) - 1 + k)
        volume = (1 - severity * bend(k)) * (1 + growth_hit) ** (k / 12)
        price = (1 + excess) ** (beta * k)
        inflate = (1 + excess) ** k
        r_mult = price * volume
        c_mult = inflate * ((1 - share) + share * volume)
        point.append((r0, c0, r_mult, c_mult))

    for path in range(paths):
        for k in range(horizon):
            e_r, e_c = paired[rng.randrange(len(paired))]
            r0, c0, r_mult, c_mult = point[k]
            r = r0 * math.exp(e_r) if rev_fit["log"] else r0 + e_r
            c = c0 * math.exp(e_c) if cost_fit["log"] else c0 + e_c
            scen["r"][k][path] = r * r_mult
            scen["c"][k][path] = c * c_mult
            base_profit[k][path] = r - c

    if paths_out is not None:
        # C4 forecast_series reads the simulated paths themselves (sums over months need them)
        paths_out.update(revenue=scen["r"], cost=scen["c"], months=months, revenue_history=revenue,
                         cost_history=cost, digest=digest)
    unit = "ledger_currency"
    projection = []
    cumulative = [0.0] * paths
    cumulative_real = [0.0] * paths
    cumulative_base = [0.0] * paths
    first = months[-1] + 1
    for k in range(horizon):
        profit = [scen["r"][k][p] - scen["c"][k][p] for p in range(paths)]
        for p in range(paths):
            cumulative[p] += profit[p]
            cumulative_real[p] += profit[p] / (1 + full_monthly) ** (k + 1)
            cumulative_base[p] += base_profit[k][p]
        ordered = sorted(profit)
        projection.append({
            "month": month_label(first + k),
            "p10": dec(quantile(ordered, 0.1), 2), "p50": dec(quantile(ordered, 0.5), 2),
            "p90": dec(quantile(ordered, 0.9), 2), "unit": unit,
            "revenue": _band(scen["r"][k]), "cost": _band(scen["c"][k]),
            "probability_loss": prob(sum(1 for value in profit if value < 0) / paths)})
    delta = sorted(a - b for a, b in zip(cumulative, cumulative_base))
    summary = {
        "cumulative_profit": _band(cumulative), "cumulative_profit_real": _band(cumulative_real),
        "cumulative_profit_no_scenario": _band(cumulative_base),
        "scenario_delta": {"p10": dec(quantile(delta, 0.1), 2), "p50": dec(quantile(delta, 0.5), 2),
                           "p90": dec(quantile(delta, 0.9), 2), "unit": unit},
        "probability_cumulative_loss": prob(sum(1 for value in cumulative if value < 0) / paths),
        "outcome_code": "PROFIT" if quantile(sorted(cumulative), 0.5) >= 0 else "LOSS",
        "unit": unit}
    if rec["calibrated"]:
        span = rec["shape"]
        recession_note = {"code": "RECESSION_SHAPE_FROM_HISTORY",
                          "params": {"severity": inputs["severity"],
                                     "volume_drop_at_trough": dec(severity, 4),
                                     "trough_months": f"{span['down']}-{span['flat_to']}",
                                     "recovered_by": str(span["back_by"]),
                                     "episodes": rec["counts"]["episodes"]}}
    else:
        recession_note = {"code": "RECESSION_U_SHAPE",
                          "params": {"severity": inputs["severity"],
                                     "volume_drop_at_trough": dec(severity, 4),
                                     "trough_months": "3-9", "recovered_by": "18"}}
    assumptions = [
        {"code": "INFLATION_EXCESS_OVER_HISTORY",
         "params": {"inflation_pct": dec(inputs["inflation"], 4),
                    "baseline_inflation_pct": dec(baseline, 4),
                    "excess_monthly": dec(excess, 6)}},
        {"code": "PRICE_PASSTHROUGH", "params": {"beta": dec(beta, 4)}},
        recession_note,
        artifact["share_note"],
        {"code": "PAIRED_RESIDUAL_BOOTSTRAP", "params": {"paths": str(paths),
                                                         "residual_months": str(len(paired))}},
        {"code": "REAL_TERMS_DEFLATOR", "params": {"monthly": dec(full_monthly, 6)}},
    ]
    if baseline_from_macro:
        assumptions.append({"code": "BASELINE_INFLATION_FROM_MACRO",
                            "params": {"country": inf["country"],
                                       "years": inf["baseline"]["years"],
                                       "source": inf["baseline"]["source"]}})
    if inf["calibrated"]:
        assumptions.append({"code": "INFLATION_VOLUME_EFFECT",
                            "params": {"country": inf["country"],
                                       "growth_per_inflation_point": dec(inf["slope"], 4),
                                       "significant": inf["significant"],
                                       "annual_volume_change": dec(growth_hit, 6)}})
    if rec["calibrated"]:
        assumptions.append({"code": "REVENUE_MOVES_WITH_REAL_OUTPUT",
                            "params": {"elasticity": "1", "reason_code": "LEDGER_HAS_NO_RECESSION"}})
    if not artifact["beats_baseline"]:
        assumptions.append({"code": "NAIVE_LEVEL_USED", "params": {"reason_code":
                                                                   "TREND_LOST_BACKTEST"}})
    return {"projection": projection, "profit_loss_summary": summary, "assumptions": assumptions,
            "metrics": artifact["metrics"], "artifact": artifact,
            "counts": {key: str(value) for key, value in artifact["counts"].items()},
            "history": {"from": month_label(months[0]), "to": month_label(months[-1]),
                        "revenue_total": dec(sum(revenue), 2), "cost_total": dec(sum(cost), 2),
                        "unit": unit}}


def _band(values: list[float]) -> dict:
    ordered = sorted(values)
    return {"p10": dec(quantile(ordered, 0.1), 2), "p50": dec(quantile(ordered, 0.5), 2),
            "p90": dec(quantile(ordered, 0.9), 2), "unit": "ledger_currency"}


# ── C4: the seasonal-naive baseline for forecast_series ─────────────────────────────────────

#: seasonal-naive needs a year of reference months plus at least this many months to judge
SEASONAL_MIN_BACKTEST = 3
SEASONAL_MAX_BACKTEST = 6


def seasonal_paths(revenue: list[float], cost: list[float], horizon: int, digest: str,
                   paths: int | None = None) -> dict:
    """Month k ahead = the same calendar month of the last 12 observed months. Its spread is a
    paired bootstrap of its own past errors (y_t - y_t-12, revenue and cost of the same month
    together), centred on their median so the P50 stays the seasonal-naive value."""
    n = len(revenue)
    errors = [(revenue[t] - revenue[t - 12], cost[t] - cost[t - 12]) for t in range(12, n)]
    mid_r = quantile(sorted(e for e, _ in errors), 0.5)
    mid_c = quantile(sorted(e for _, e in errors), 0.5)
    errors = [(e_r - mid_r, e_c - mid_c) for e_r, e_c in errors]
    count = int(paths or DEFAULTS["paths"])
    rng = random.Random(int(digest[12:24], 16))
    out = {"revenue": [[0.0] * count for _ in range(horizon)], "cost": [[0.0] * count for _ in range(horizon)]}
    for path in range(count):
        for k in range(horizon):
            ref = n - 12 + (k % 12)
            e_r, e_c = errors[rng.randrange(len(errors))]
            out["revenue"][k][path] = revenue[ref] + e_r
            out["cost"][k][path] = cost[ref] + e_c
    return out

