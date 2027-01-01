# Adapted pure R4 numerical/feature module; canonical upload/Brain owns execution and authority.
"""FC2 macro calibration: the recession and inflation sensitivities forecast_scenario applies.

Without a confirmed "macro" mapping FC2 keeps its fixed defaults (severity 3/7/15 %, U shape
3/9/18 months, baseline inflation 0). With one, the numbers come from data instead:

- monthly source (time, recession flag, real output), e.g. FRED USREC + GDPC1: every recession
  episode gives a peak-to-trough drop in real output, the months down to the trough, the
  episode length and the months back to the old peak. mild / moderate / severe are the 25th
  percentile, the median and the worst drop on record; the shape is the median of each span.
- annual source (country, indicator, year, value), e.g. World Bank WDI: for the requested
  country, real growth (NY.GDP.MKTP.KD.ZG) regressed on CPI inflation (FP.CPI.TOTL.ZG) with
  regression.fit. A significant slope (|t| >= 2) becomes a volume effect of excess inflation;
  otherwise it is 0 and says so. The country's inflation over the ledger's own years is the
  baseline the ledger trend already contains (used only when the caller gives none).

Economy-wide output is not one firm's sales: revenue volume is taken to move 1:1 with it,
because a ledger of a few years holds no recession to estimate that elasticity from. The
result lists this as an assumption.
"""
from __future__ import annotations
from .predictive_common import artifact_payload

from datetime import date

from . import predictive_regression as regression
from .predictive_common import Refusal
from . import predictive_learning as learn
from .predictive_common import dec, month_index, quantile, to_date, to_decimal

INFLATION = "FP.CPI.TOTL.ZG"
GROWTH = "NY.GDP.MKTP.KD.ZG"
MIN_EPISODES = 5
MIN_YEARS = 15
PEAK_LOOKBACK = 6        # NBER dates the peak; quarterly output can sit a few months before it
TROUGH_LOOKAHEAD = 3
BASELINE_YEARS = 5


def _number(value) -> float | None:
    parsed = to_decimal(value)
    return float(parsed) if parsed is not None and parsed.is_finite() else None


def _monthly(rows: list[dict]) -> tuple[dict[int, bool], dict[int, float]]:
    flags, output = {}, {}
    for row in rows:
        day = to_date(row.get("time"))
        if day is None:
            continue
        index = month_index(day)
        flag = _number(row.get("recession"))
        if flag is not None:
            flags[index] = flag >= 0.5
        level = _number(row.get("real_output"))
        if level is not None and level > 0:
            output[index] = level
    return flags, output


def episodes(flags: dict[int, bool], output: dict[int, float]) -> list[dict]:
    """One record per run of recession months that real output covers on both sides."""
    months = sorted(flags)
    runs, start = [], None
    for m in months:
        if flags[m] and start is None:
            start = m
        if start is not None and (not flags[m] or m == months[-1]):
            runs.append((start, m - 1 if not flags[m] else m))
            start = None
    out = []
    for first, last in runs:
        before = [m for m in output if first - PEAK_LOOKBACK <= m <= first]
        during = [m for m in output if first <= m <= last + TROUGH_LOOKAHEAD]
        if not before or not during:
            continue
        peak_month = max(before, key=lambda m: (output[m], m))
        trough_month = min(during, key=lambda m: (output[m], m))
        peak, trough = output[peak_month], output[trough_month]
        record = {"start": first, "end": last, "drop": max(0.0, 1 - trough / peak),
                  "down": max(1, trough_month - (first - 1)), "length": last - first + 1}
        back = [m for m in sorted(output) if m > trough_month and output[m] >= peak]
        if back:
            record["back"] = back[0] - (first - 1)
        out.append(record)
    return out


def _recession(rows: list[dict]) -> dict:
    flags, output = _monthly(rows)
    found = episodes(flags, output)
    counts = {"months": str(len(flags)), "output_points": str(len(output)),
              "episodes": str(len(found))}
    if len(found) < MIN_EPISODES:
        return {"calibrated": False, "reason_code": "TOO_FEW_RECESSIONS", "counts": counts,
                "minimum": str(MIN_EPISODES)}
    drops = sorted(e["drop"] for e in found)
    down = round(quantile(sorted(e["down"] for e in found), 0.5))
    length = max(down, round(quantile(sorted(e["length"] for e in found), 0.5)))
    backs = sorted(e["back"] for e in found if "back" in e)
    back = max(length + 1, round(quantile(backs, 0.5))) if backs else length + 1
    return {"calibrated": True, "counts": counts,
            "severity": {"none": 0.0, "mild": quantile(drops, 0.25),
                         "moderate": quantile(drops, 0.5), "severe": drops[-1]},
            "shape": {"down": int(down), "flat_to": int(length), "back_by": int(back)},
            "first": min(e["start"] for e in found), "last": max(e["end"] for e in found)}


def _annual(rows: list[dict], country: str | None, history_years: list[int]) -> dict:
    if not country:
        return {"calibrated": False, "reason_code": "NO_COUNTRY_GIVEN"}
    want = country.strip().upper()
    series: dict[str, dict[int, float]] = {INFLATION: {}, GROWTH: {}}
    countries = set()
    for row in rows:
        code = str(row.get("country") or "").strip().upper()
        countries.add(code)
        indicator = str(row.get("indicator") or "").strip()
        year, value = _number(row.get("year")), _number(row.get("value"))
        if code == want and indicator in series and year is not None and value is not None:
            series[indicator][int(year)] = value
    if want not in countries:
        return {"calibrated": False, "reason_code": "COUNTRY_NOT_FOUND", "country": want}
    inflation, growth = series[INFLATION], series[GROWTH]
    years = sorted(set(inflation) & set(growth))
    out = {"country": want, "counts": {"years": str(len(years))}}
    if inflation:
        covered = [y for y in history_years if y in inflation]
        basis = covered or sorted(inflation)[-BASELINE_YEARS:]
        out["baseline"] = {"value": sum(inflation[y] for y in basis) / len(basis),
                           "years": [str(y) for y in basis],
                           "source": "LEDGER_YEARS" if covered else "LATEST_YEARS"}
    if len(years) < MIN_YEARS:
        return dict(out, calibrated=False, reason_code="TOO_FEW_YEARS", minimum=str(MIN_YEARS))
    fit_rows = [{"inflation": inflation[y], "y": growth[y]} for y in years]
    hyper = regression.normalise_hyper({"test_split": 0, "sample": 50})
    try:
        model, _ = regression.fit("linear", fit_rows, ["inflation"], "y", hyper=hyper,
                                  total=len(fit_rows))
    except Refusal as refusal:
        return dict(out, calibrated=False, reason_code="REGRESSION_REFUSED",
                    regression_code=refusal.code.value)
    slope = model.coefficients[0]
    error = (model.standard_errors or [0.0])[0]
    t = slope / error if error > 0 else 0.0
    significant = abs(t) >= 2.0
    return dict(out, calibrated=True, slope=slope if significant else 0.0, raw_slope=slope,
                t=t, significant=significant, years_from=str(years[0]), years_to=str(years[-1]))


def calibrate(frame: dict, country: str | None, history_years: list[int], scope: str,
              mapping_hash: str) -> dict:
    """Fit once per (tenant, mapping, data, country); later calls reuse the stored artifact."""
    monthly = frame.get("monthly", [])
    annual = frame.get("annual", [])
    digest = learn.data_hash("macro", ["recession", "inflation"], monthly + annual,
                             {"country": (country or "").upper(), "years": history_years})
    artifact = None
    if artifact is None:
        artifact = artifact_payload(scope, 'macro', digest, {'task': 'macro', 'recession': _recession(monthly), 'inflation': _annual(annual, country, history_years)}, mapping_hash=mapping_hash)
    return artifact


def shape(k: int, down: int, flat_to: int, back_by: int) -> float:
    """Share of the trough drop in month k: down linearly, flat, then back linearly."""
    if k <= down:
        return k / down
    if k <= flat_to:
        return 1.0
    if k < back_by:
        return (back_by - k) / (back_by - flat_to)
    return 0.0


def describe(artifact: dict) -> dict:
    """The codes-only block forecast_scenario returns under `macro`."""
    rec, inf = artifact["recession"], artifact["inflation"]
    out = {"model_version": artifact["model_version"], "trained_at": artifact["trained_at"],
           "recession": {"calibrated": rec["calibrated"], "counts": rec["counts"]},
           "inflation": {"calibrated": inf["calibrated"]}}
    if rec["calibrated"]:
        out["recession"]["volume_drop"] = {k: dec(v, 4) for k, v in rec["severity"].items()}
        out["recession"]["shape_months"] = {k: str(v) for k, v in rec["shape"].items()}
    else:
        out["recession"]["reason_code"] = rec["reason_code"]
    for key in ("country", "counts", "years_from", "years_to", "reason_code"):
        if key in inf:
            out["inflation"][key] = inf[key]
    if inf["calibrated"]:
        out["inflation"].update({"growth_per_inflation_point": dec(inf["slope"], 4),
                                 "estimated_slope": dec(inf["raw_slope"], 4),
                                 "t_value": dec(inf["t"], 2), "significant": inf["significant"]})
    if "baseline" in inf:
        out["inflation"]["baseline_inflation_pct"] = dec(inf["baseline"]["value"], 4)
        out["inflation"]["baseline_years"] = inf["baseline"]["years"]
        out["inflation"]["baseline_source"] = inf["baseline"]["source"]
    return out
